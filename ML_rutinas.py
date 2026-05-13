#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ml_rutinas.py — Motor de Machine Learning para rutinas de dispositivos domóticos.

Integración con homeassistant.py y nina (asistente de voz).

Flujo:
  1. Cada sesión (encendido → apagado) se registra en device_usage.
  2. Cada noche (o al alcanzar MIN_SESIONES) se entrena/reajusta un modelo
     RandomForest por dispositivo.
  3. Al encender un dispositivo se predice la duración esperada.
  4. Un monitor en hilo daemon comprueba si la sesión activa excede
     la predicción + tolerancia dinámica.
  5. Se clasifica la anomalía (excepción / patrón emergente / nuevo patrón)
     y Nina reacciona de forma distinta en cada caso.

Requisitos:
    pip install scikit-learn numpy --break-system-packages
"""

import os
import math
import sqlite3
import threading
import time
import pickle
import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# ─── Configuración ────────────────────────────────────────────────────────────

DB_PATH     = "/home/juan/nina_memoria.db"
MODELS_DIR  = os.path.expanduser("~/nina_models")
os.makedirs(MODELS_DIR, exist_ok=True)

MIN_SESIONES        = 15    # mínimo de sesiones completas para entrenar
RETRAIN_INTERVAL_H  = 24    # horas entre reentrenamientos automáticos
ANOMALY_FACTOR      = 1.5   # hora_actual > predicha + factor×std → anomalía
MIN_STD_MINUTOS     = 15    # desviación mínima para no ser demasiado estricto
CONSECUTIVAS_PATRON = 2     # anomalías seguidas para "patrón emergente"
CONSECUTIVAS_NUEVO  = 5     # anomalías seguidas para "nuevo patrón"
MONITOR_INTERVAL_S  = 120   # segundos entre chequeos del monitor

log = logging.getLogger("ml_rutinas")
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(name)s %(message)s",
                    datefmt="%H:%M:%S")

# ─── Helpers de BD ────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def init_ml_db():
    """Crea las tablas necesarias para el módulo ML si no existen."""
    con = _conn()
    con.executescript("""
        -- Sesiones completas (encendido + apagado)
        CREATE TABLE IF NOT EXISTS device_sessions (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id     TEXT    NOT NULL,
            name          TEXT,
            ts_inicio     TEXT    NOT NULL,   -- ISO datetime encendido
            ts_fin        TEXT,               -- ISO datetime apagado (NULL = sesión activa)
            duracion_min  REAL,               -- minutos de uso (NULL si activa)
            hora_inicio   REAL    NOT NULL,   -- hora decimal (ej. 21.5 = 21:30)
            dia_semana    INTEGER NOT NULL,   -- 0=lun … 6=dom
            mes           INTEGER NOT NULL,
            es_finde      INTEGER NOT NULL,   -- 0/1
            es_excepcion  INTEGER DEFAULT 0,  -- marcada manualmente como excepción
            created_at    TEXT    DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_ses_entity
            ON device_sessions(entity_id);

        CREATE INDEX IF NOT EXISTS idx_ses_entity_fin
            ON device_sessions(entity_id, ts_fin);

        -- Metadatos de modelos entrenados
        CREATE TABLE IF NOT EXISTS ml_models_meta (
            entity_id       TEXT PRIMARY KEY,
            ultima_sesiones INTEGER DEFAULT 0,
            ultimo_train    TEXT,
            mae_minutos     REAL
        );

        -- Anomalías detectadas (historial para clasificación)
        CREATE TABLE IF NOT EXISTS ml_anomalias (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id     TEXT    NOT NULL,
            session_id    INTEGER,
            ts            TEXT    DEFAULT (datetime('now')),
            tipo          TEXT,               -- excepcion / patron_emergente / nuevo_patron
            exceso_min    REAL,               -- cuántos minutos se pasó
            resolucion    TEXT                -- apagado / continua / actualizado
        );
    """)
    con.commit()
    con.close()


# ─── Registro de sesiones ─────────────────────────────────────────────────────

# entity_id → {"session_id": int, "ts_inicio": datetime}
_sesiones_activas: dict[str, dict] = {}
_sesiones_lock = threading.Lock()


def registrar_encendido(entity_id: str, name: str):
    """Llama cuando un dispositivo se enciende."""
    ahora = datetime.now()
    hora_dec = ahora.hour + ahora.minute / 60
    con = _conn()
    cur = con.execute(
        """INSERT INTO device_sessions
           (entity_id, name, ts_inicio, hora_inicio, dia_semana, mes, es_finde)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (entity_id, name, ahora.isoformat(),
         hora_dec, ahora.weekday(), ahora.month,
         1 if ahora.weekday() >= 5 else 0)
    )
    sid = cur.lastrowid
    con.commit()
    con.close()

    with _sesiones_lock:
        _sesiones_activas[entity_id] = {
            "session_id": sid,
            "ts_inicio":  ahora,
            "name":       name,
        }
    log.info(f"Sesión iniciada: {name} ({entity_id}) → id={sid}")


def registrar_apagado(entity_id: str):
    """Llama cuando un dispositivo se apaga. Cierra la sesión activa."""
    with _sesiones_lock:
        info = _sesiones_activas.pop(entity_id, None)
    if info is None:
        return

    ahora    = datetime.now()
    duracion = (ahora - info["ts_inicio"]).total_seconds() / 60

    con = _conn()
    con.execute(
        """UPDATE device_sessions
           SET ts_fin = ?, duracion_min = ?
           WHERE id = ?""",
        (ahora.isoformat(), duracion, info["session_id"])
    )
    con.commit()
    con.close()
    log.info(f"Sesión cerrada: {info['name']} — {duracion:.1f} min")


def marcar_sesion_excepcion(session_id: int):
    con = _conn()
    con.execute("UPDATE device_sessions SET es_excepcion=1 WHERE id=?", (session_id,))
    con.commit()
    con.close()


# ─── Feature engineering ─────────────────────────────────────────────────────

def _hora_a_circular(h: float) -> tuple[float, float]:
    """Codifica hora decimal en seno/coseno para que 23 y 1 sean 'cercanas'."""
    rad = h * 2 * math.pi / 24
    return math.sin(rad), math.cos(rad)


def _dia_a_circular(d: int) -> tuple[float, float]:
    rad = d * 2 * math.pi / 7
    return math.sin(rad), math.cos(rad)


def _construir_features(hora_inicio: float, dia_semana: int,
                         mes: int, es_finde: int,
                         duracion_anterior: float = 0.0,
                         n_sesiones_7d: int = 0) -> list[float]:
    sh, ch = _hora_a_circular(hora_inicio)
    sd, cd = _dia_a_circular(dia_semana)
    sm     = math.sin(mes * 2 * math.pi / 12)
    cm     = math.cos(mes * 2 * math.pi / 12)
    return [sh, ch, sd, cd, sm, cm,
            float(es_finde), duracion_anterior, float(n_sesiones_7d)]


def _ultimas_n_sesiones(entity_id: str, n: int = 50,
                         solo_completas: bool = True) -> list[sqlite3.Row]:
    con = _conn()
    filtro = "AND ts_fin IS NOT NULL AND es_excepcion = 0" if solo_completas else ""
    rows = con.execute(
        f"""SELECT * FROM device_sessions
            WHERE entity_id = ? {filtro}
            ORDER BY id DESC LIMIT ?""",
        (entity_id, n)
    ).fetchall()
    con.close()
    return rows


def _duracion_anterior(entity_id: str) -> float:
    rows = _ultimas_n_sesiones(entity_id, n=1)
    return rows[0]["duracion_min"] if rows else 0.0


def _n_sesiones_7d(entity_id: str) -> int:
    hace7 = (datetime.now() - timedelta(days=7)).isoformat()
    con   = _conn()
    row   = con.execute(
        "SELECT COUNT(*) FROM device_sessions "
        "WHERE entity_id=? AND ts_inicio>? AND ts_fin IS NOT NULL",
        (entity_id, hace7)
    ).fetchone()
    con.close()
    return row[0] if row else 0


# ─── Entrenamiento ────────────────────────────────────────────────────────────

def _model_path(entity_id: str) -> str:
    safe = entity_id.replace(".", "_").replace("/", "_")
    return os.path.join(MODELS_DIR, f"{safe}.pkl")


def entrenar_modelo(entity_id: str) -> Optional["RandomForestRegressor"]:
    """Entrena (o reajusta) el modelo para un dispositivo concreto."""
    rows = _ultimas_n_sesiones(entity_id, n=300)
    if len(rows) < MIN_SESIONES:
        log.info(f"[{entity_id}] Solo {len(rows)} sesiones, mínimo {MIN_SESIONES}.")
        return None

    X, y = [], []
    for i, r in enumerate(rows):
        dur_ant = rows[i + 1]["duracion_min"] if i + 1 < len(rows) else 0.0
        feats   = _construir_features(
            r["hora_inicio"], r["dia_semana"], r["mes"],
            r["es_finde"], dur_ant or 0.0,
            _n_sesiones_7d(entity_id)
        )
        X.append(feats)
        y.append(r["duracion_min"])

    X = np.array(X)
    y = np.array(y)

    modelo = RandomForestRegressor(
        n_estimators=100,
        max_depth=6,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    modelo.fit(X, y)

    # MAE estimado con últimas sesiones (validación simple)
    preds = modelo.predict(X[-10:])
    mae   = float(np.mean(np.abs(preds - y[-10:]))) if len(y) >= 10 else 0.0

    # Guardar
    with open(_model_path(entity_id), "wb") as f:
        pickle.dump({"modelo": modelo, "std_y": float(np.std(y))}, f)

    con = _conn()
    con.execute(
        """INSERT INTO ml_models_meta (entity_id, ultima_sesiones, ultimo_train, mae_minutos)
           VALUES (?, ?, ?, ?)
           ON CONFLICT(entity_id) DO UPDATE SET
               ultima_sesiones = excluded.ultima_sesiones,
               ultimo_train    = excluded.ultimo_train,
               mae_minutos     = excluded.mae_minutos""",
        (entity_id, len(rows), datetime.now().isoformat(), mae)
    )
    con.commit()
    con.close()

    log.info(f"[{entity_id}] Modelo entrenado con {len(rows)} sesiones. MAE≈{mae:.1f} min")
    return modelo


def _cargar_modelo(entity_id: str) -> Optional[dict]:
    path = _model_path(entity_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def predecir_duracion(entity_id: str, hora_inicio: float,
                       dia_semana: int, mes: int, es_finde: int) -> Optional[dict]:
    """
    Retorna {"prediccion_min": float, "std_min": float}
    o None si no hay modelo disponible.
    """
    data = _cargar_modelo(entity_id)
    if data is None:
        # Intentar entrenar al vuelo
        modelo = entrenar_modelo(entity_id)
        if modelo is None:
            return None
        data = _cargar_modelo(entity_id)
        if data is None:
            return None

    modelo   = data["modelo"]
    std_y    = max(data["std_y"], MIN_STD_MINUTOS)
    dur_ant  = _duracion_anterior(entity_id)
    n7d      = _n_sesiones_7d(entity_id)
    feats    = _construir_features(hora_inicio, dia_semana, mes, es_finde, dur_ant, n7d)
    pred     = float(modelo.predict([feats])[0])
    return {"prediccion_min": max(pred, 1.0), "std_min": std_y}


# ─── Clasificación de anomalías ───────────────────────────────────────────────

def _anomalias_recientes(entity_id: str, n: int = 7) -> list[sqlite3.Row]:
    con = _conn()
    rows = con.execute(
        "SELECT * FROM ml_anomalias WHERE entity_id=? ORDER BY id DESC LIMIT ?",
        (entity_id, n)
    ).fetchall()
    con.close()
    return rows


def clasificar_anomalia(entity_id: str, exceso_min: float) -> str:
    """
    Analiza las últimas anomalías y clasifica la actual:
      - 'excepcion'         → 1 sola vez fuera de patrón
      - 'patron_emergente'  → 2–4 veces seguidas
      - 'nuevo_patron'      → 5+ veces seguidas
    """
    recientes = _anomalias_recientes(entity_id, n=CONSECUTIVAS_NUEVO + 1)
    # Contar anomalías consecutivas recientes (sin resolución "actualizado")
    consecutivas = 0
    for a in recientes:
        if a["resolucion"] == "actualizado":
            break
        consecutivas += 1

    if consecutivas >= CONSECUTIVAS_NUEVO - 1:
        return "nuevo_patron"
    elif consecutivas >= CONSECUTIVAS_PATRON - 1:
        return "patron_emergente"
    else:
        return "excepcion"


def registrar_anomalia(entity_id: str, session_id: Optional[int],
                        tipo: str, exceso_min: float, resolucion: str):
    con = _conn()
    con.execute(
        """INSERT INTO ml_anomalias
           (entity_id, session_id, tipo, exceso_min, resolucion)
           VALUES (?, ?, ?, ?, ?)""",
        (entity_id, session_id, tipo, exceso_min, resolucion)
    )
    con.commit()
    con.close()


def actualizar_patron(entity_id: str):
    """
    Marca las últimas sesiones como 'no excepción' y reentrenar el modelo
    para que absorba el nuevo comportamiento.
    """
    con = _conn()
    # Las últimas 10 sesiones pasan a ser parte del patrón normal
    ids = [r[0] for r in con.execute(
        "SELECT id FROM device_sessions WHERE entity_id=? ORDER BY id DESC LIMIT 10",
        (entity_id,)
    ).fetchall()]
    if ids:
        con.execute(
            f"UPDATE device_sessions SET es_excepcion=0 WHERE id IN ({','.join('?'*len(ids))})",
            ids
        )
    con.commit()
    con.close()
    entrenar_modelo(entity_id)
    log.info(f"[{entity_id}] Patrón actualizado y modelo reentrenado.")


# ─── Job de reentrenamiento nocturno ─────────────────────────────────────────

def _job_reentrenamiento():
    """Reentrenar todos los modelos con datos nuevos. Corre en hilo daemon."""
    while True:
        time.sleep(RETRAIN_INTERVAL_H * 3600)
        log.info("Reentrenamiento nocturno iniciado...")
        con = _conn()
        entities = [r[0] for r in con.execute(
            "SELECT DISTINCT entity_id FROM device_sessions WHERE ts_fin IS NOT NULL"
        ).fetchall()]
        con.close()
        for eid in entities:
            try:
                entrenar_modelo(eid)
            except Exception as e:
                log.error(f"Error reentrenando {eid}: {e}")
        log.info(f"Reentrenamiento completado. {len(entities)} dispositivos.")


def iniciar_reentrenamiento_nocturno():
    t = threading.Thread(target=_job_reentrenamiento, daemon=True, name="ml-retrain")
    t.start()


# ─── Monitor de sesiones activas ─────────────────────────────────────────────

_aviso_fn      = None
_escuchar_fn   = None
_monitor_activo = False


def init_ml_monitor(aviso_callback, escuchar_callback):
    """
    Inicia el monitor ML de sesiones activas.
    aviso_callback(texto, importante=False)
    escuchar_callback(timeout) → str | None
    """
    global _aviso_fn, _escuchar_fn, _monitor_activo
    _aviso_fn       = aviso_callback
    _escuchar_fn    = escuchar_callback
    _monitor_activo = True

    t = threading.Thread(target=_bucle_monitor, daemon=True, name="ml-monitor")
    t.start()
    iniciar_reentrenamiento_nocturno()
    log.info("Monitor ML iniciado.")


# entity_id → timestamp del último aviso (para no repetir en el mismo ciclo)
_ultimo_aviso: dict[str, datetime] = {}
_COOLDOWN_AVISO = timedelta(minutes=20)


def _bucle_monitor():
    time.sleep(60)  # arranque diferido
    while _monitor_activo:
        try:
            _chequear_sesiones_activas()
        except Exception as e:
            log.error(f"Monitor ML error: {e}")
        time.sleep(MONITOR_INTERVAL_S)


def _chequear_sesiones_activas():
    ahora = datetime.now()

    with _sesiones_lock:
        activas = dict(_sesiones_activas)   # copia segura

    for entity_id, info in activas.items():
        # Cooldown: no preguntar más de una vez cada 20 min por dispositivo
        ultimo = _ultimo_aviso.get(entity_id)
        if ultimo and (ahora - ultimo) < _COOLDOWN_AVISO:
            continue

        ts_inicio   = info["ts_inicio"]
        duracion_actual_min = (ahora - ts_inicio).total_seconds() / 60

        pred = predecir_duracion(
            entity_id,
            hora_inicio = ts_inicio.hour + ts_inicio.minute / 60,
            dia_semana  = ts_inicio.weekday(),
            mes         = ts_inicio.month,
            es_finde    = 1 if ts_inicio.weekday() >= 5 else 0,
        )

        if pred is None:
            # Sin modelo aún — fallback estadístico mínimo (no hace nada)
            continue

        prediccion_min  = pred["prediccion_min"]
        std_min         = pred["std_min"]
        umbral          = prediccion_min + ANOMALY_FACTOR * std_min

        if duracion_actual_min <= umbral:
            continue

        # ─── Anomalía detectada ───────────────────────────────────────────────
        exceso_min = duracion_actual_min - prediccion_min
        tipo       = clasificar_anomalia(entity_id, exceso_min)
        nombre     = info["name"]
        session_id = info["session_id"]

        _ultimo_aviso[entity_id] = ahora
        log.info(f"[{entity_id}] Anomalía '{tipo}': exceso={exceso_min:.1f} min")

        _gestionar_anomalia(entity_id, nombre, session_id,
                            tipo, exceso_min, prediccion_min)


def _gestionar_anomalia(entity_id: str, nombre: str, session_id: int,
                         tipo: str, exceso_min: float, prediccion_min: float):
    """
    Construye el mensaje según el tipo de anomalía y gestiona la respuesta.
    El micrófono se activa automáticamente vía _escuchar_fn.
    """
    if _aviso_fn is None or _escuchar_fn is None:
        return

    h_pred = int(prediccion_min // 60)
    m_pred = int(prediccion_min % 60)
    tiempo_pred = f"{h_pred}h {m_pred}min" if h_pred else f"{m_pred} minutos"

    if tipo == "excepcion":
        mensaje = (
            f"Señor, {nombre} lleva más tiempo del habitual encendido. "
            f"Normalmente lo usa unos {tiempo_pred}. ¿Sigue en uso o lo apago?"
        )
    elif tipo == "patron_emergente":
        mensaje = (
            f"Señor, {nombre} lleva ya varias veces más tiempo del patrón habitual. "
            f"¿Desea que actualice su rutina o prefiere que lo apague?"
        )
    else:  # nuevo_patron
        mensaje = (
            f"Señor, parece que su rutina con {nombre} ha cambiado. "
            f"¿Actualizo el horario habitual con el nuevo patrón?"
        )

    _aviso_fn(mensaje, importante=(tipo != "excepcion"))

    # Activar micrófono y esperar respuesta
    respuesta = _escuchar_fn(timeout=35)
    _procesar_respuesta(entity_id, nombre, session_id,
                        tipo, exceso_min, respuesta)


def _procesar_respuesta(entity_id: str, nombre: str, session_id: int,
                         tipo: str, exceso_min: float,
                         respuesta: Optional[str]):
    """Interpreta la respuesta del usuario y actúa en consecuencia."""
    import homeassistant as HA

    if respuesta is None:
        # Sin respuesta → no hacer nada, reintentar en el próximo ciclo
        registrar_anomalia(entity_id, session_id, tipo, exceso_min, "sin_respuesta")
        return

    t = respuesta.lower().strip()

    dice_apagar = any(p in t for p in [
        "apaga", "apagalo", "apágalo", "no", "nope", "ya no",
        "para", "cierra", "detén", "deten",
    ])
    dice_continua = any(p in t for p in [
        "si", "sí", "sigo", "lo uso", "dejalo", "déjalo",
        "ok", "dale", "continua", "continúa", "necesito",
    ])
    dice_actualizar = any(p in t for p in [
        "actualiza", "actualizar", "cambia", "nueva rutina",
        "nuevo horario", "guarda", "aprende",
    ])

    if dice_apagar:
        resultado = HA.apagar(entity_id)
        _aviso_fn(f"De acuerdo, apago {nombre}. {resultado}", importante=False)
        registrar_anomalia(entity_id, session_id, tipo, exceso_min, "apagado")
        if session_id:
            marcar_sesion_excepcion(session_id)

    elif dice_actualizar or (tipo == "nuevo_patron" and dice_continua):
        actualizar_patron(entity_id)
        _aviso_fn(f"Listo, señor. He actualizado la rutina habitual de {nombre}.", importante=False)
        registrar_anomalia(entity_id, session_id, tipo, exceso_min, "actualizado")

    elif dice_continua:
        if tipo == "excepcion":
            _aviso_fn("Entendido, lo dejo encendido, señor.", importante=False)
            registrar_anomalia(entity_id, session_id, tipo, exceso_min, "continua")
            if session_id:
                marcar_sesion_excepcion(session_id)
        elif tipo == "patron_emergente":
            _aviso_fn(
                "De acuerdo, señor. Si este patrón continúa le preguntaré si desea actualizar su rutina.",
                importante=False
            )
            registrar_anomalia(entity_id, session_id, tipo, exceso_min, "continua")
        else:
            # nuevo_patron + continua sin "actualizar" → preguntar más directo
            _aviso_fn(
                "Entendido. ¿Desea que guarde esto como su nueva rutina habitual?",
                importante=False
            )
            respuesta2 = _escuchar_fn(timeout=25)
            if respuesta2 and any(p in respuesta2.lower() for p in
                                   ["si", "sí", "sí", "dale", "ok", "actualiza", "guarda"]):
                actualizar_patron(entity_id)
                _aviso_fn(f"Rutina de {nombre} actualizada, señor.", importante=False)
                registrar_anomalia(entity_id, session_id, tipo, exceso_min, "actualizado")
            else:
                registrar_anomalia(entity_id, session_id, tipo, exceso_min, "continua")
    else:
        # Respuesta ambigua
        _aviso_fn("No entendí bien, señor. Lo dejo encendido por ahora.", importante=False)
        registrar_anomalia(entity_id, session_id, tipo, exceso_min, "ambiguo")


# ─── Resumen de rutina (para homeassistant.py) ────────────────────────────────

def resumen_rutina_ml(entity_id: str, name: str) -> str:
    """
    Genera una descripción natural de la rutina aprendida por el modelo.
    Usa los datos de sesiones históricas directamente (no el modelo pkl).
    """
    rows = _ultimas_n_sesiones(entity_id, n=60)
    if len(rows) < MIN_SESIONES:
        return f"Aún no tengo suficiente histórico de {name} para analizar su rutina, señor."

    horas_inicio = [r["hora_inicio"] for r in rows]
    duraciones   = [r["duracion_min"] for r in rows]

    # Media circular para hora de inicio
    sin_m = sum(math.sin(h * 2 * math.pi / 24) for h in horas_inicio) / len(horas_inicio)
    cos_m = sum(math.cos(h * 2 * math.pi / 24) for h in horas_inicio) / len(horas_inicio)
    media_h = math.atan2(sin_m, cos_m) % (2 * math.pi) * 24 / (2 * math.pi)
    h_ini   = int(media_h)
    m_ini   = int((media_h % 1) * 60)

    # Duración media y hora fin estimada
    dur_media = float(np.mean(duraciones))
    hora_fin  = (media_h + dur_media / 60) % 24
    h_fin     = int(hora_fin)
    m_fin     = int((hora_fin % 1) * 60)

    dias_uso = {r["dia_semana"] for r in rows}
    nombres_dias = ["lunes","martes","miércoles","jueves","viernes","sábado","domingo"]
    if len(dias_uso) >= 6:
        dias_txt = "todos los días"
    elif dias_uso == {0,1,2,3,4}:
        dias_txt = "entre semana"
    elif dias_uso == {5,6}:
        dias_txt = "los fines de semana"
    else:
        dias_txt = "los " + ", ".join(nombres_dias[d] for d in sorted(dias_uso))

    return (
        f"{name}: normalmente encendido {dias_txt} "
        f"desde las {h_ini:02d}:{m_ini:02d} "
        f"hasta las {h_fin:02d}:{m_fin:02d} "
        f"(~{int(dur_media)} minutos), señor."
    )
