#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
homeassistant.py — Control inteligente de dispositivos via Home Assistant REST API para Nina.
v4: fixes de conexión y polling activo.

Fixes:
  - Fix 3: retry con backoff exponencial en conexión inicial
  - Fix 4: reconexión automática si HA se cae durante el uso
  - Fix 5: polling activo de estados cada 5 min independiente de actividad

Configuración en ~/.env_nina:
    HA_TOKEN=tu_token_aqui
    HA_URL=http://192.168.20.21:8123
    HA_MONITOR_INTERVAL=10
    HA_ANOMALY_TOLERANCE=45
    HA_MIN_DIAS=3
    HA_POLLING_INTERVAL=300     ← nuevo (segundos, default 300 = 5 min)
"""

import os
import re
import math
import sqlite3
import threading
import unicodedata
import time
import requests
from datetime import datetime, timedelta
from typing import Optional

import ml_rutinas as ML

# ─── Configuración ────────────────────────────────────────────────────────────

def _leer_env() -> dict:
    path = os.path.expanduser("~/.env_nina")
    env  = {}
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env

_ENV = _leer_env()

def _detectar_url_ha() -> str:
    url = _ENV.get("HA_URL", "").rstrip("/")
    return url if url else "http://localhost:8123"

HA_URL              = _detectar_url_ha()
HA_TOKEN            = _ENV.get("HA_TOKEN", "")
HA_MONITOR_INTERVAL = int(_ENV.get("HA_MONITOR_INTERVAL", "10"))
HA_ANOMALY_TOL      = int(_ENV.get("HA_ANOMALY_TOLERANCE", "45"))
HA_MIN_DIAS         = int(_ENV.get("HA_MIN_DIAS", "3"))
HA_POLLING_INTERVAL = int(_ENV.get("HA_POLLING_INTERVAL", "300"))  # Fix 5

_HEADERS = {
    "Authorization": f"Bearer {HA_TOKEN}",
    "Content-Type":  "application/json",
}
TIMEOUT = 5
DB_PATH = "/home/juan/nina_memoria.db"

# ─── Estado de conexión ───────────────────────────────────────────────────────
# Fix 3 y Fix 4 usan estas variables para saber si HA está disponible
# y evitar llamadas inútiles cuando está caído.

_ha_conectado      = False   # True cuando la conexión está verificada
_ha_conectado_lock = threading.Lock()
_aviso_anomalia_fn    = None
_escuchar_anomalia_fn = None

# ─── Normalización ────────────────────────────────────────────────────────────

_FONETICO = {
    "pese":    "pc",
    "pe":      "pc",
    "waifai":  "wifi",
    "guaifi":  "wifi",
    "wafi":    "wifi",
    "tebe":    "tv",
    "doble u": "wifi",
}

def _norm(texto: str) -> str:
    nfkd = unicodedata.normalize("NFD", texto.lower())
    s = "".join(c for c in nfkd if unicodedata.category(c) != "Mn")
    for ch in "¿?¡!.,;:\"'()[]{}–—-":
        s = s.replace(ch, " ")
    s = " ".join(s.split())
    palabras = [_FONETICO.get(p, p) for p in s.split()]
    return " ".join(palabras)

# ─── BD ───────────────────────────────────────────────────────────────────────

def init_ha_db():
    """Inicializa tablas HA (legacy) + tablas ML. Llamar al inicio del sistema."""
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS device_usage (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id   TEXT NOT NULL,
            name        TEXT,
            state       TEXT NOT NULL,
            ts          TEXT NOT NULL,
            hour_of_day INTEGER NOT NULL,
            weekday     INTEGER NOT NULL
        )
    """)
    con.execute("CREATE INDEX IF NOT EXISTS idx_du_entity ON device_usage(entity_id)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_du_hour   ON device_usage(entity_id, hour_of_day)")
    con.commit()
    con.close()
    ML.init_ml_db()
    # Fix 1: cerrar sesiones huérfanas de ejecuciones anteriores
    ML.cerrar_sesiones_huerfanas()


def _registrar_evento_legacy(entity_id: str, name: str, state: str):
    ahora = datetime.now()
    try:
        con = sqlite3.connect(DB_PATH)
        con.execute(
            "INSERT INTO device_usage (entity_id, name, state, ts, hour_of_day, weekday) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (entity_id, name, state, ahora.isoformat(), ahora.hour, ahora.weekday())
        )
        con.commit()
        con.close()
    except Exception as e:
        print(f"[HA] Error legacy: {e}")

# ─── Cache de entidades ───────────────────────────────────────────────────────

_cache_entidades: list[dict] = []
_cache_ts: float             = 0.0
_cache_lock                  = threading.Lock()
_CACHE_TTL                   = 300.0
_estados_previos: dict[str, str] = {}


def _get(endpoint: str) -> Optional[dict | list]:
    try:
        r = requests.get(f"{HA_URL}/api/{endpoint}",
                         headers=_HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[HA] GET /{endpoint} error: {e}")
        return None


def _post(endpoint: str, payload: dict) -> Optional[dict]:
    try:
        r = requests.post(f"{HA_URL}/api/{endpoint}",
                          headers=_HEADERS, json=payload, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[HA] POST /{endpoint} error: {e}")
        return None


def _nombre(entidad: dict) -> str:
    return entidad.get("attributes", {}).get("friendly_name", entidad["entity_id"])


def _cargar_entidades(forzar: bool = False) -> list[dict]:
    global _cache_entidades, _cache_ts, _estados_previos
    with _cache_lock:
        if not forzar and time.time() - _cache_ts < _CACHE_TTL and _cache_entidades:
            return _cache_entidades

        data = _get("states")
        if not data:
            # Si falla la carga, marcar HA como desconectado para que
            # el watchdog (Fix 4) intente reconectar
            with _ha_conectado_lock:
                global _ha_conectado
                _ha_conectado = False
            return _cache_entidades

        nuevas = [
            e for e in data
            if e["entity_id"].startswith(("light.", "switch.", "scene.", "input_boolean."))
        ]

        for e in nuevas:
            eid   = e["entity_id"]
            state = e.get("state", "")
            prev  = _estados_previos.get(eid)

            if state != prev:
                if state in ("on", "off"):
                    _registrar_evento_legacy(eid, _nombre(e), state)

                if state == "on" and prev != "on":
                    ML.registrar_encendido(eid, _nombre(e))
                elif state == "off" and prev == "on":
                    ML.registrar_apagado(eid)

                _estados_previos[eid] = state

        _cache_entidades = nuevas
        _cache_ts        = time.time()
        return _cache_entidades


# ─── Búsqueda de entidades ────────────────────────────────────────────────────

_PALABRAS_IGNORAR = {
    "switch", "light", "relay", "plug", "socket", "the",
    "el", "la", "de", "un", "una", "1", "2", "3", "4", "5",
}


def _buscar_entidades(texto_norm: str,
                      dominios: tuple = ("light.", "switch.")) -> list[dict]:
    entidades         = _cargar_entidades()
    palabras_busqueda = set(texto_norm.split()) - _PALABRAS_IGNORAR
    todas_palabras    = set(texto_norm.split())
    scored            = []

    for e in entidades:
        if not any(e["entity_id"].startswith(d) for d in dominios):
            continue
        attrs        = e.get("attributes", {})
        friendly     = _norm(attrs.get("friendly_name", ""))
        area         = _norm(attrs.get("area_id", attrs.get("area", "")))
        entity_norm  = _norm(e["entity_id"].replace("_", " ").split(".")[-1])
        candidato    = f"{friendly} {area} {entity_norm}"
        palabras_dev = set(candidato.split()) - _PALABRAS_IGNORAR

        score_sig = len(palabras_busqueda & palabras_dev)
        score_gen = len(todas_palabras & set(candidato.split())) * 0.3
        score     = score_sig + score_gen

        if score > 0:
            scored.append((score, e))

    if not scored:
        return []

    scored.sort(key=lambda x: x[0], reverse=True)
    umbral = scored[0][0] * 0.7
    return [e for score, e in scored if score >= umbral]


def _todas_las_entidades(dominios: tuple = ("light.", "switch.")) -> list[dict]:
    return [e for e in _cargar_entidades()
            if any(e["entity_id"].startswith(d) for d in dominios)]


# ─── Acciones ─────────────────────────────────────────────────────────────────

def _llamar_servicio(dominio: str, servicio: str,
                     entity_id: str, extras: dict = {}) -> bool:
    payload   = {"entity_id": entity_id, **extras}
    resultado = _post(f"services/{dominio}/{servicio}", payload)
    _cargar_entidades(forzar=True)
    return resultado is not None


def _respuesta(accion: str, ok: list, fail: list) -> str:
    partes = []
    if ok:
        partes.append(f"{', '.join(ok)} {accion}")
    if fail:
        partes.append(f"no pude con {', '.join(fail)}")
    return ". ".join(partes) + ", señor." if partes else "Sin cambios, señor."


# ─── API pública ──────────────────────────────────────────────────────────────

def encender(texto_norm: str) -> str:
    devs = _buscar_entidades(texto_norm)
    if not devs:
        return "No encontré ese dispositivo, señor."
    ok, fail = [], []
    for e in devs:
        dominio = e["entity_id"].split(".")[0]
        exito   = _llamar_servicio(dominio, "turn_on", e["entity_id"])
        (ok if exito else fail).append(_nombre(e))
    return _respuesta("encendido", ok, fail)


def apagar(texto_norm: str) -> str:
    devs = _buscar_entidades(texto_norm)
    if not devs:
        return "No encontré ese dispositivo, señor."
    ok, fail = [], []
    for e in devs:
        dominio = e["entity_id"].split(".")[0]
        exito   = _llamar_servicio(dominio, "turn_off", e["entity_id"])
        (ok if exito else fail).append(_nombre(e))
    return _respuesta("apagado", ok, fail)


def apagar_todo(solo_luces: bool = False) -> str:
    dominios = ("light.",) if solo_luces else ("light.", "switch.")
    devs = _todas_las_entidades(dominios)
    if not devs:
        return "No hay dispositivos registrados, señor."
    ok, fail = [], []
    for e in devs:
        dominio = e["entity_id"].split(".")[0]
        exito   = _llamar_servicio(dominio, "turn_off", e["entity_id"])
        (ok if exito else fail).append(_nombre(e))
    return _respuesta("apagado", ok, fail)


def estado(texto_norm: str) -> str:
    devs = _buscar_entidades(texto_norm)
    if not devs:
        return "No encontré ese dispositivo, señor."
    partes = []
    for e in devs:
        nombre   = _nombre(e)
        est      = "encendido" if e["state"] == "on" else "apagado"
        attrs    = e.get("attributes", {})
        detalles = []

        if e["entity_id"].startswith("light.") and e["state"] == "on":
            brillo = attrs.get("brightness")
            if brillo is not None:
                detalles.append(f"brillo al {round(brillo / 255 * 100)} por ciento")

            color_temp = attrs.get("color_temp")
            if color_temp is not None:
                detalles.append(
                    "luz fría" if color_temp < 250 else
                    "luz cálida" if color_temp > 370 else "luz neutra"
                )

            hs = attrs.get("hs_color")
            if hs:
                h = hs[0]
                nc = (
                    "roja"    if h < 20 or h > 340 else
                    "naranja" if h < 45  else
                    "amarilla"if h < 75  else
                    "verde"   if h < 160 else
                    "celeste" if h < 200 else
                    "azul"    if h < 260 else
                    "morada"  if h < 310 else "rosa"
                )
                detalles.append(f"color {nc}")

        potencia = attrs.get("current_power_w") or attrs.get("watt")
        if potencia is not None:
            detalles.append(f"{round(potencia)} vatios")

        extra = (", " + ", ".join(detalles)) if detalles else ""
        partes.append(f"{nombre} está {est}{extra}")

    return ". ".join(partes) + "."


def listar_dispositivos() -> str:
    devs = _todas_las_entidades()
    if not devs:
        return "No hay dispositivos en Home Assistant, señor."
    encendidos = [_nombre(e) for e in devs if e["state"] == "on"]
    apagados   = [_nombre(e) for e in devs if e["state"] == "off"]
    partes = []
    if encendidos:
        partes.append("Encendidos: " + ", ".join(encendidos))
    if apagados:
        partes.append("Apagados: " + ", ".join(apagados))
    return ". ".join(partes) + "." if partes else "Sin dispositivos, señor."


def cambiar_brillo(texto_norm: str, valor: int) -> str:
    devs = _buscar_entidades(texto_norm, dominios=("light.",))
    if not devs:
        return "No encontré una luz con ese nombre, señor."
    brightness = max(1, min(255, round(valor * 255 / 100)))
    ok, fail = [], []
    for e in devs:
        exito = _llamar_servicio("light", "turn_on", e["entity_id"],
                                 {"brightness": brightness})
        (ok if exito else fail).append(_nombre(e))
    return _respuesta(f"al {valor} por ciento", ok, fail)


def cambiar_color(texto_norm: str, color: str) -> str:
    colores_hs = {
        "rojo":     (0,   100),
        "verde":    (120, 100),
        "azul":     (240, 100),
        "amarillo": (60,  100),
        "naranja":  (30,  100),
        "morado":   (270, 100),
        "blanco":   None,
        "calido":   None,
    }
    devs = _buscar_entidades(texto_norm, dominios=("light.",))
    if not devs:
        return "No encontré una luz con ese nombre, señor."
    ok, fail = [], []
    hs = colores_hs.get(color)
    for e in devs:
        extras = {"hs_color": list(hs)} if hs else \
                 {"color_temp": 370 if color == "calido" else 250}
        exito = _llamar_servicio("light", "turn_on", e["entity_id"], extras)
        (ok if exito else fail).append(_nombre(e))
    return _respuesta(f"en {color}", ok, fail)


def activar_escena(texto_norm: str) -> str:
    escenas = _buscar_entidades(texto_norm, dominios=("scene.",))
    if not escenas:
        return "No encontré esa escena, señor."
    ok, fail = [], []
    for e in escenas:
        exito = _llamar_servicio("scene", "turn_on", e["entity_id"])
        (ok if exito else fail).append(_nombre(e))
    return _respuesta("activada", ok, fail)


# ─── Rutinas ─────────────────────────────────────────────────────────────────

def resumen_rutina() -> str:
    devs = _todas_las_entidades()
    if not devs:
        return "No hay dispositivos registrados, señor."

    descripciones = []
    for e in devs:
        eid  = e["entity_id"]
        name = _nombre(e)
        device_id = ML._obtener_o_crear_device_id(eid, name)
        desc = ML.resumen_rutina_ml(device_id)
        if "no tengo suficiente" not in desc.lower():
            descripciones.append(desc)
        else:
            desc_stat = _resumen_estadistico(eid, name)
            if desc_stat:
                descripciones.append(desc_stat)

    if not descripciones:
        return "Aún no tengo suficiente histórico para analizar rutinas, señor."
    return "Su rutina habitual: " + " ".join(descripciones)


def _resumen_estadistico(entity_id: str, name: str) -> str:
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT hour_of_day FROM device_usage "
        "WHERE entity_id=? AND state='on' ORDER BY ts DESC LIMIT 100",
        (entity_id,)
    ).fetchall()
    con.close()

    if len(rows) < 5:
        return ""

    angles   = [h[0] * 2 * math.pi / 24 for h in rows]
    sin_mean = sum(math.sin(a) for a in angles) / len(angles)
    cos_mean = sum(math.cos(a) for a in angles) / len(angles)
    mean_h   = math.atan2(sin_mean, cos_mean) % (2 * math.pi) * 24 / (2 * math.pi)
    R        = math.sqrt(sin_mean**2 + cos_mean**2)
    std_h    = math.sqrt(-2 * math.log(R + 1e-9)) * 24 / (2 * math.pi)

    if std_h > 4:
        return ""

    h = int(mean_h)
    m = int((mean_h % 1) * 60)
    return f"{name}: normalmente encendido hacia las {h:02d}:{m:02d}."


# ─── Fix 3: verificar_conexion con retry + backoff exponencial ───────────────

def verificar_conexion(max_intentos: int = 6, espera_base: float = 5.0) -> bool:
    """
    Intenta conectar a HA con backoff exponencial.
    Esperas: 5s, 10s, 20s, 40s, 80s, 160s (máx ~5 min en total).
    Devuelve True en cuanto conecta, False si agota los intentos.
    """
    global _ha_conectado
    for intento in range(1, max_intentos + 1):
        data = _get("config")
        if data is not None and "location_name" in data:
            with _ha_conectado_lock:
                _ha_conectado = True
            print(f"[HA] Conectado en {HA_URL} (intento {intento})")
            return True
        espera = espera_base * (2 ** (intento - 1))
        print(f"[HA] Intento {intento}/{max_intentos} fallido. "
              f"Reintentando en {espera:.0f}s...")
        time.sleep(espera)
    print(f"[HA] No se pudo conectar tras {max_intentos} intentos.")
    with _ha_conectado_lock:
        _ha_conectado = False
    return False


# ─── Fix 4: watchdog de reconexión automática ────────────────────────────────

def _watchdog_reconexion():
    """
    Hilo daemon que verifica cada 60 segundos si HA sigue respondiendo.
    Si detecta caída, intenta reconectar con backoff.
    Si reconecta, reactiva el monitor y el polling.
    """
    global _ha_conectado
    time.sleep(120)   # esperar 2 min antes del primer check para no interferir con el arranque
    while True:
        time.sleep(60)
        with _ha_conectado_lock:
            estaba_conectado = _ha_conectado

        data = _get("config")
        ahora_conectado = data is not None and "location_name" in data

        if estaba_conectado and not ahora_conectado:
            print("[HA Watchdog] Conexión perdida. Intentando reconectar...")
            with _ha_conectado_lock:
                _ha_conectado = False
            # Reintentar con backoff (hasta ~5 min)
            reconectado = verificar_conexion(max_intentos=5, espera_base=10.0)
            if reconectado:
                print("[HA Watchdog] Reconexión exitosa.")
                # Forzar recarga del cache para detectar cambios de estado
                # que ocurrieron mientras HA estuvo caído
                _cargar_entidades(forzar=True)
            else:
                print("[HA Watchdog] No se pudo reconectar. Reintentando en 60s.")

        elif not estaba_conectado and ahora_conectado:
            # Reconexión detectada por el watchdog (HA volvió solo)
            print("[HA Watchdog] HA disponible de nuevo.")
            with _ha_conectado_lock:
                _ha_conectado = True
            _cargar_entidades(forzar=True)


# ─── Fix 5: polling activo independiente de actividad del usuario ────────────

def _polling_estados():
    """
    Hilo daemon que refresca los estados de HA cada HA_POLLING_INTERVAL segundos
    (default 5 min) sin depender de que el usuario interactúe con Nina.

    Esto garantiza que encendidos/apagados de dispositivos se registren aunque
    nadie le hable a Nina durante ese tiempo.
    """
    # Esperar a que el arranque termine antes del primer poll
    time.sleep(30)
    while True:
        time.sleep(HA_POLLING_INTERVAL)
        with _ha_conectado_lock:
            conectado = _ha_conectado
        if not conectado:
            continue   # no intentar si sabemos que HA está caído
        try:
            _cargar_entidades(forzar=True)
            print(f"[HA Polling] Estados actualizados "
                  f"({time.strftime('%H:%M:%S')})")
        except Exception as e:
            print(f"[HA Polling] Error: {e}")


# ─── Monitor (estadístico legacy + ML) ───────────────────────────────────────

_monitor_thread:       Optional[threading.Thread] = None
_anomalias_preguntadas: set[str] = set()


def init_monitor(aviso_callback, escuchar_callback):
    """
    Inicia:
      - Monitor estadístico legacy (cold start)
      - Monitor ML (dispositivos con modelo entrenado)
      - Watchdog de reconexión (Fix 4)
      - Polling activo de estados (Fix 5)
    """
    global _aviso_anomalia_fn, _escuchar_anomalia_fn, _monitor_thread

    _aviso_anomalia_fn    = aviso_callback
    _escuchar_anomalia_fn = escuchar_callback

    _monitor_thread = threading.Thread(
        target=_bucle_monitor_legacy, daemon=True, name="ha-monitor-legacy"
    )
    _monitor_thread.start()

    ML.init_ml_monitor(aviso_callback, escuchar_callback)

    # Fix 4: watchdog de reconexión
    threading.Thread(
        target=_watchdog_reconexion, daemon=True, name="ha-watchdog"
    ).start()

    # Fix 5: polling activo
    threading.Thread(
        target=_polling_estados, daemon=True, name="ha-polling"
    ).start()

    print(
        f"[HA] Monitor estadístico (c/{HA_MONITOR_INTERVAL}min) + "
        f"Monitor ML + Watchdog + Polling (c/{HA_POLLING_INTERVAL}s) activos."
    )


def _bucle_monitor_legacy():
    time.sleep(120)
    while True:
        try:
            _chequear_anomalias_legacy()
        except Exception as e:
            print(f"[HA Monitor legacy] Error: {e}")
        time.sleep(HA_MONITOR_INTERVAL * 60)


def _patron_horario_legacy(entity_id: str, state: str) -> Optional[dict]:
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT hour_of_day, strftime('%M', ts) FROM device_usage "
        "WHERE entity_id=? AND state=? ORDER BY ts DESC LIMIT 200",
        (entity_id, state)
    ).fetchall()
    con.close()

    if len(rows) < 5:
        return None

    angles   = [(h + int(m) / 60) * 2 * math.pi / 24 for h, m in rows]
    sin_mean = sum(math.sin(a) for a in angles) / len(angles)
    cos_mean = sum(math.cos(a) for a in angles) / len(angles)
    mean_a   = math.atan2(sin_mean, cos_mean) % (2 * math.pi)
    media_h  = mean_a * 24 / (2 * math.pi)
    R        = math.sqrt(sin_mean**2 + cos_mean**2)
    std_h    = math.sqrt(-2 * math.log(R + 1e-9)) * 24 / (2 * math.pi)
    return {"media_h": media_h, "std_h": std_h, "n": len(rows)}


def _dias_legacy(entity_id: str) -> int:
    con = sqlite3.connect(DB_PATH)
    row = con.execute(
        "SELECT COUNT(DISTINCT DATE(ts)) FROM device_usage WHERE entity_id=?",
        (entity_id,)
    ).fetchone()
    con.close()
    return row[0] if row else 0


def _h_txt(h_float: float) -> str:
    h = int(h_float) % 24
    m = int((h_float % 1) * 60)
    return f"{h:02d}:{m:02d}"


def _chequear_anomalias_legacy():
    global _anomalias_preguntadas
    if _aviso_anomalia_fn is None:
        return

    # No chequear si HA está desconectado
    with _ha_conectado_lock:
        if not _ha_conectado:
            return

    entidades   = _cargar_entidades()
    ahora       = datetime.now()
    hora_actual = ahora.hour + ahora.minute / 60

    if ahora.hour == 4:
        _anomalias_preguntadas.clear()

    for e in entidades:
        state     = e.get("state", "")
        entity_id = e["entity_id"]
        name      = _nombre(e)

        if ML._cargar_modelo(entity_id) is not None:
            continue
        if _dias_legacy(entity_id) < HA_MIN_DIAS:
            continue
        if state != "on" or entity_id in _anomalias_preguntadas:
            continue

        on_pat = _patron_horario_legacy(entity_id, "on")
        if on_pat is None:
            continue

        diff   = abs(hora_actual - on_pat["media_h"])
        diff   = min(diff, 24 - diff)
        umbral = max(HA_ANOMALY_TOL / 60, 2 * on_pat["std_h"])

        if diff > umbral and on_pat["std_h"] < 3.0:
            _anomalias_preguntadas.add(entity_id)

            mensaje = (
                f"Señor, normalmente {name} está apagado a esta hora. "
                f"Lo suele encender a las {_h_txt(on_pat['media_h'])} "
                f"y ahora son las {_h_txt(hora_actual)}. ¿Lo sigue usando?"
            )
            _aviso_anomalia_fn(mensaje, importante=True)

            respuesta = _escuchar_anomalia_fn(timeout=30)

            if respuesta:
                t = respuesta.lower().strip()
                dice_no = any(p in t for p in [
                    "no", "apaga", "apagalo", "nope", "negativo", "para", "ya no"
                ])
                dice_si = any(p in t for p in [
                    "si", "sí", "lo uso", "sigo", "ok", "dale",
                    "dejalo", "lo necesito", "no apagues"
                ])
                if dice_no:
                    dominio = entity_id.split(".")[0]
                    ok = _llamar_servicio(dominio, "turn_off", entity_id)
                    msg = f"De acuerdo, apago {name}, señor." if ok \
                          else f"No pude apagar {name}, señor."
                    _aviso_anomalia_fn(msg, importante=False)
                elif dice_si:
                    _aviso_anomalia_fn(
                        "Entendido, lo dejo encendido, señor.", importante=False
                    )
                else:
                    _anomalias_preguntadas.discard(entity_id)
                    _aviso_anomalia_fn(
                        "No entendí bien. Lo dejo como está, señor.", importante=False
                    )

            time.sleep(5)
