#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
homeassistant.py — Control inteligente de dispositivos via Home Assistant REST API para Nina.

Novedades v2:
  - Registro automático de eventos (on/off + timestamp) en device_usage
  - Análisis de patrones: ventana horaria típica por dispositivo
  - Monitor de anomalías: si un dispositivo está fuera de su horario habitual,
    Nina pregunta proactivamente al usuario
  - Estado detallado: brillo, color, potencia, temperatura de color
  - Resumen de rutina diaria: "¿qué hago encender/apagar normalmente?"

Configuración en ~/.env_nina:
    HA_TOKEN=tu_token_aqui
    HA_URL=http://192.168.20.21:8123        ← opcional, localhost por defecto
    HA_MONITOR_INTERVAL=10                  ← minutos entre chequeos (defecto 10)
    HA_ANOMALY_TOLERANCE=45                 ← minutos de tolerancia (defecto 45)
    HA_MIN_DIAS=3                           ← días mínimos de histórico para analizar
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
HA_MONITOR_INTERVAL = int(_ENV.get("HA_MONITOR_INTERVAL", "10"))   # minutos
HA_ANOMALY_TOL      = int(_ENV.get("HA_ANOMALY_TOLERANCE", "45"))  # minutos
HA_MIN_DIAS         = int(_ENV.get("HA_MIN_DIAS", "3"))

_HEADERS = {
    "Authorization": f"Bearer {HA_TOKEN}",
    "Content-Type":  "application/json",
}

TIMEOUT = 5

# Ruta BD compartida con memoria.py
DB_PATH = "/home/juan/nina_memoria.db"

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


# ─── Persistencia de uso ──────────────────────────────────────────────────────

def init_ha_db():
    """Crea tabla device_usage si no existe. Llamar desde init_db() en memoria.py."""
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS device_usage (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id  TEXT NOT NULL,
            name       TEXT,
            state      TEXT NOT NULL,       -- 'on' | 'off'
            ts         TEXT NOT NULL,       -- ISO datetime
            hour_of_day INTEGER NOT NULL,   -- 0-23 (índice rápido)
            weekday    INTEGER NOT NULL     -- 0=lunes … 6=domingo
        )
    """)
    con.execute("CREATE INDEX IF NOT EXISTS idx_du_entity ON device_usage(entity_id)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_du_hour   ON device_usage(entity_id, hour_of_day)")
    con.commit()
    con.close()


def _registrar_evento(entity_id: str, name: str, state: str):
    """Guarda un evento on/off en device_usage."""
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
        print(f"[HA] Error guardando evento: {e}")


# ─── Análisis de patrones ─────────────────────────────────────────────────────

def _dias_con_datos(entity_id: str) -> int:
    """Cuenta cuántos días distintos hay en el histórico del dispositivo."""
    con = sqlite3.connect(DB_PATH)
    row = con.execute(
        "SELECT COUNT(DISTINCT DATE(ts)) FROM device_usage WHERE entity_id = ?",
        (entity_id,)
    ).fetchone()
    con.close()
    return row[0] if row else 0


def _patron_horario(entity_id: str, state: str) -> Optional[dict]:
    """
    Calcula el centroide y la desviación estándar de la hora en que se
    registran eventos 'state' (on/off) para entity_id.

    Usa estadística circular para que la media de 23h y 1h sea medianoche,
    no las 12 del mediodía.

    Retorna:
        {"media_h": float, "std_h": float, "n": int}   o None si datos insuficientes
    """
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT hour_of_day, strftime('%M', ts) FROM device_usage "
        "WHERE entity_id = ? AND state = ? ORDER BY ts DESC LIMIT 200",
        (entity_id, state)
    ).fetchall()
    con.close()

    if len(rows) < 5:
        return None

    # Convertir hora+minuto a ángulo en radianes (0h → 0, 24h → 2π)
    angles = [
        (h + int(m) / 60) * 2 * math.pi / 24
        for h, m in rows
    ]
    sin_mean = sum(math.sin(a) for a in angles) / len(angles)
    cos_mean = sum(math.cos(a) for a in angles) / len(angles)
    mean_angle = math.atan2(sin_mean, cos_mean) % (2 * math.pi)
    media_h = mean_angle * 24 / (2 * math.pi)

    # Desviación circular en horas
    R = math.sqrt(sin_mean ** 2 + cos_mean ** 2)
    std_h = math.sqrt(-2 * math.log(R + 1e-9)) * 24 / (2 * math.pi)

    return {"media_h": media_h, "std_h": std_h, "n": len(rows)}


def _horas_a_texto(h_float: float) -> str:
    """Convierte 14.5 → '14:30'."""
    h  = int(h_float) % 24
    m  = int((h_float % 1) * 60)
    return f"{h:02d}:{m:02d}"


def analizar_rutina_dispositivo(entity_id: str, name: str) -> str:
    """
    Retorna una oración descriptiva de la rutina de un dispositivo.
    Ejemplo: "La sala se enciende normalmente a las 18:30 y se apaga a las 23:00."
    """
    if _dias_con_datos(entity_id) < HA_MIN_DIAS:
        return f"Aún no tengo suficiente histórico de {name} para analizar su rutina."

    on_pat  = _patron_horario(entity_id, "on")
    off_pat = _patron_horario(entity_id, "off")

    partes = []
    if on_pat:
        partes.append(f"se enciende normalmente a las {_horas_a_texto(on_pat['media_h'])}")
    if off_pat:
        partes.append(f"se apaga normalmente a las {_horas_a_texto(off_pat['media_h'])}")

    if not partes:
        return f"No tengo suficientes datos de {name} todavía."

    return f"{name} " + " y ".join(partes) + ", señor."


def anomalias_activas() -> list[dict]:
    """
    Revisa todos los dispositivos encendidos y detecta cuáles están fuera
    de su ventana horaria habitual.

    Retorna lista de dicts:
        {"entity_id": str, "name": str, "estado": str,
         "media_h": float, "std_h": float, "hora_actual": float}
    """
    entidades = _cargar_entidades()
    ahora = datetime.now()
    hora_actual = ahora.hour + ahora.minute / 60
    resultado = []

    for e in entidades:
        state     = e.get("state", "")
        entity_id = e["entity_id"]
        name      = _nombre(e)

        if _dias_con_datos(entity_id) < HA_MIN_DIAS:
            continue

        # Solo analizamos dispositivos encendidos (anomalía = encendido fuera de hora)
        if state != "on":
            continue

        on_pat = _patron_horario(entity_id, "on")
        if on_pat is None:
            continue

        # Desviación circular entre hora actual y media del patrón
        diff = abs(hora_actual - on_pat["media_h"])
        diff = min(diff, 24 - diff)   # menor arco circular

        # Umbral dinámico: max(tolerancia_config, 2×std) para no ser rígido
        umbral_h = max(HA_ANOMALY_TOL / 60, 2 * on_pat["std_h"])

        if diff > umbral_h and on_pat["std_h"] < 3.0:
            # std_h < 3h significa que el patrón es suficientemente regular
            resultado.append({
                "entity_id": entity_id,
                "name":       name,
                "estado":     state,
                "media_h":    on_pat["media_h"],
                "std_h":      on_pat["std_h"],
                "hora_actual": hora_actual,
            })

    return resultado


# ─── Cache de entidades ───────────────────────────────────────────────────────

_cache_entidades: list[dict] = []
_cache_ts: float = 0.0
_cache_lock = threading.Lock()
_CACHE_TTL  = 300.0
_estados_previos: dict[str, str] = {}   # entity_id → estado anterior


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


def _cargar_entidades(forzar: bool = False) -> list[dict]:
    global _cache_entidades, _cache_ts, _estados_previos
    with _cache_lock:
        if not forzar and time.time() - _cache_ts < _CACHE_TTL and _cache_entidades:
            return _cache_entidades
        data = _get("states")
        if data:
            nuevas = [
                e for e in data
                if e["entity_id"].startswith(("light.", "switch.", "scene.", "input_boolean."))
            ]
            # Detectar cambios de estado y registrarlos
            for e in nuevas:
                eid   = e["entity_id"]
                state = e.get("state", "")
                prev  = _estados_previos.get(eid)
                if state in ("on", "off") and state != prev:
                    _registrar_evento(eid, _nombre(e), state)
                    _estados_previos[eid] = state

            _cache_entidades = nuevas
            _cache_ts = time.time()
        return _cache_entidades


# ─── Búsqueda de entidades ────────────────────────────────────────────────────

def _buscar_entidades(texto_norm: str, dominios: tuple = ("light.", "switch.")) -> list[dict]:
    entidades = _cargar_entidades()

    PALABRAS_IGNORAR = {"switch", "light", "relay", "plug", "socket", "the", "el",
                        "la", "de", "un", "una", "1", "2", "3", "4", "5"}

    palabras_busqueda = set(texto_norm.split()) - PALABRAS_IGNORAR
    todas_palabras    = set(texto_norm.split())

    scored = []
    for e in entidades:
        if not any(e["entity_id"].startswith(d) for d in dominios):
            continue
        attrs        = e.get("attributes", {})
        friendly     = _norm(attrs.get("friendly_name", ""))
        area         = _norm(attrs.get("area_id", attrs.get("area", "")))
        entity_norm  = _norm(e["entity_id"].replace("_", " ").split(".")[-1])
        candidato    = f"{friendly} {area} {entity_norm}"
        palabras_dev = set(candidato.split()) - PALABRAS_IGNORAR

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

def _llamar_servicio(dominio: str, servicio: str, entity_id: str, extras: dict = {}) -> bool:
    payload = {"entity_id": entity_id, **extras}
    resultado = _post(f"services/{dominio}/{servicio}", payload)
    return resultado is not None


def _respuesta(accion: str, ok: list, fail: list) -> str:
    partes = []
    if ok:
        partes.append(f"{', '.join(ok)} {accion}")
    if fail:
        partes.append(f"no pude con {', '.join(fail)}")
    return ". ".join(partes) + ", señor." if partes else "Sin cambios, señor."


def _nombre(entidad: dict) -> str:
    return entidad.get("attributes", {}).get("friendly_name", entidad["entity_id"])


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
    """
    Estado detallado: encendido/apagado + brillo + color + potencia si disponible.
    """
    devs = _buscar_entidades(texto_norm)
    if not devs:
        return "No encontré ese dispositivo, señor."
    partes = []
    for e in devs:
        nombre  = _nombre(e)
        est     = "encendido" if e["state"] == "on" else "apagado"
        attrs   = e.get("attributes", {})
        detalles = []

        if e["entity_id"].startswith("light.") and e["state"] == "on":
            brillo = attrs.get("brightness")
            if brillo is not None:
                pct = round(brillo / 255 * 100)
                detalles.append(f"brillo al {pct} por ciento")

            color_temp = attrs.get("color_temp")
            if color_temp is not None:
                if color_temp < 250:
                    detalles.append("luz fría")
                elif color_temp > 370:
                    detalles.append("luz cálida")
                else:
                    detalles.append("luz neutra")

            hs = attrs.get("hs_color")
            if hs:
                h = hs[0]
                nombre_color = (
                    "roja" if h < 20 or h > 340 else
                    "naranja" if h < 45 else
                    "amarilla" if h < 75 else
                    "verde" if h < 160 else
                    "celeste" if h < 200 else
                    "azul" if h < 260 else
                    "morada" if h < 310 else "rosa"
                )
                detalles.append(f"color {nombre_color}")

        # Potencia si el switch la reporta (ej: Shelly, Sonoff POW)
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


def resumen_rutina() -> str:
    """
    Describe en lenguaje natural la rutina de todos los dispositivos con histórico.
    """
    devs = _todas_las_entidades()
    if not devs:
        return "No hay dispositivos registrados, señor."

    descripciones = []
    for e in devs:
        eid  = e["entity_id"]
        name = _nombre(e)
        if _dias_con_datos(eid) >= HA_MIN_DIAS:
            on_pat  = _patron_horario(eid, "on")
            off_pat = _patron_horario(eid, "off")
            if on_pat or off_pat:
                partes = []
                if on_pat:
                    partes.append(f"enciende a las {_horas_a_texto(on_pat['media_h'])}")
                if off_pat:
                    partes.append(f"apaga a las {_horas_a_texto(off_pat['media_h'])}")
                descripciones.append(f"{name}: " + " y ".join(partes))

    if not descripciones:
        return "Aún no tengo suficiente histórico para analizar rutinas, señor."

    return "Su rutina habitual: " + ". ".join(descripciones) + "."


def verificar_conexion() -> bool:
    data = _get("config")
    if data is not None and "location_name" in data:
        print(f"[HA] Conectado en {HA_URL}")
        return True
    return False


# ─── Monitor de anomalías (hilo daemon) ──────────────────────────────────────

_monitor_thread: Optional[threading.Thread] = None
_aviso_anomalia_fn = None   # callback inyectado desde nina.py


def init_monitor(aviso_callback, escuchar_callback):
    """
    Inicia el hilo de monitoreo de anomalías.
    aviso_callback(texto, importante)    → beep + hablar
    escuchar_callback(timeout)           → str | None
    """
    global _aviso_anomalia_fn, _escuchar_anomalia_fn, _monitor_thread
    _aviso_anomalia_fn    = aviso_callback
    _escuchar_anomalia_fn = escuchar_callback

    _monitor_thread = threading.Thread(
        target=_bucle_monitor, daemon=True, name="ha-monitor"
    )
    _monitor_thread.start()
    print(f"[HA] Monitor de anomalías iniciado (cada {HA_MONITOR_INTERVAL} min, "
          f"tolerancia {HA_ANOMALY_TOL} min)")


def _bucle_monitor():
    """Corre en hilo daemon. Cada N minutos chequea anomalías."""
    # Esperar un par de ciclos al inicio para que se acumule el cache
    time.sleep(120)
    while True:
        try:
            _chequear_anomalias()
        except Exception as e:
            print(f"[HA Monitor] Error: {e}")
        time.sleep(HA_MONITOR_INTERVAL * 60)


# Evitar preguntar dos veces por el mismo dispositivo en la misma sesión
_anomalias_preguntadas: set[str] = set()


def _chequear_anomalias():
    global _anomalias_preguntadas
    if _aviso_anomalia_fn is None:
        return

    anomalias = anomalias_activas()
    if not anomalias:
        return

    # Resetear set cada día a las 4 AM
    hora = datetime.now().hour
    if hora == 4:
        _anomalias_preguntadas.clear()

    for a in anomalias:
        eid = a["entity_id"]
        if eid in _anomalias_preguntadas:
            continue

        media_txt    = _horas_a_texto(a["media_h"])
        hora_act_txt = _horas_a_texto(a["hora_actual"])
        nombre       = a["name"]

        _anomalias_preguntadas.add(eid)

        # Construir pregunta natural
        mensaje = (
            f"Señor, normalmente {nombre} está apagado a esta hora. "
            f"Lo suele encender a las {media_txt} y ahora son las {hora_act_txt}. "
            f"¿Lo sigue usando?"
        )
        _aviso_anomalia_fn(mensaje, importante=True)

        # Escuchar respuesta
        respuesta = _escuchar_anomalia_fn(timeout=30) if _escuchar_anomalia_fn else None

        if respuesta:
            t = respuesta.lower().strip()
            dice_no = any(p in t for p in [
                "no", "apaga", "apagalo", "nope", "negativo", "para", "ya no"
            ])
            dice_si = any(p in t for p in [
                "si", "sí", "lo uso", "sigo", "ok", "dale", "dejalo",
                "lo necesito", "no apagues"
            ])

            if dice_no:
                # Apagar el dispositivo
                dominio = eid.split(".")[0]
                exito   = _llamar_servicio(dominio, "turn_off", eid)
                if exito:
                    _aviso_anomalia_fn(f"De acuerdo, apago {nombre}, señor.", importante=False)
                else:
                    _aviso_anomalia_fn(f"No pude apagar {nombre}, señor.", importante=False)
            elif dice_si:
                _aviso_anomalia_fn("Entendido, lo dejo encendido, señor.", importante=False)
            else:
                # Respuesta ambigua → dejar como está, reintentar en el siguiente ciclo
                _anomalias_preguntadas.discard(eid)
                _aviso_anomalia_fn("No entendí bien. Lo dejo como está, señor.", importante=False)

        # Pausa entre avisos para no abrumar si hay varias anomalías
        time.sleep(5)
