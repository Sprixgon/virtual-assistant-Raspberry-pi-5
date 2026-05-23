#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ml_rutinas.py — Motor ML para rutinas domóticas. v3
Fixes:
  - Fix 1: cierre de sesiones huérfanas al arrancar
  - Fix 2: debounce de encendidos duplicados (ventana 2 minutos)

Variables 100% numéricas: device_id (int), state (0/1), features circulares.

V.I. (features del modelo RandomForest):
    device_id      → integer  ID numérico del dispositivo
    hora_sin       → float    seno circular de hora_inicio
    hora_cos       → float    coseno circular de hora_inicio
    dia_sin        → float    seno circular de dia_semana
    dia_cos        → float    coseno circular de dia_semana
    mes_sin        → float    seno circular de mes
    mes_cos        → float    coseno circular de mes
    es_finde       → int 0/1  boolean fin de semana
    dur_anterior   → float    duración sesión anterior (minutos)
    n_sesiones_7d  → integer  sesiones en últimos 7 días

V.D. (lo que predice el modelo):
    duracion_min   → float    minutos de uso de la sesión

Estado (monitor de anomalías):
    state          → int 0/1  1=encendido, 0=apagado (boolean)
"""

import os, math, sqlite3, threading, time, pickle, logging
from datetime import datetime, timedelta
from typing import Optional
import numpy as np
from sklearn.ensemble import RandomForestRegressor

DB_PATH    = "/home/juan/nina_memoria.db"
MODELS_DIR = os.path.expanduser("~/nina_models")
os.makedirs(MODELS_DIR, exist_ok=True)

MIN_SESIONES        = 15
RETRAIN_INTERVAL_H  = 24
ANOMALY_FACTOR      = 1.5
MIN_STD_MINUTOS     = 15
CONSECUTIVAS_PATRON = 2
CONSECUTIVAS_NUEVO  = 5
MONITOR_INTERVAL_S  = 120
_EXCLUIR_ML         = {"wifi", "internet", "router", "modem"}

# ── Fix 2: ventana de debounce en segundos ────────────────────────────────────
_DEBOUNCE_SEGUNDOS = 120   # ignorar re-encendido si la sesión tiene < 2 min

# ── Fix 1: umbral para descartar sesiones huérfanas muy largas ───────────────
_HUERFANA_MAX_HORAS = 8    # sesiones abiertas > 8h se descartan como excepción

log = logging.getLogger("ml_rutinas")
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(name)s %(message)s",
                    datefmt="%H:%M:%S")

# ─── BD ───────────────────────────────────────────────────────────────────────

def _conn():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    return con

def init_ml_db():
    con = _conn()
    con.executescript("""
        CREATE TABLE IF NOT EXISTS device_catalog (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id  TEXT UNIQUE NOT NULL,
            name       TEXT,
            registrado TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS device_sessions (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            device_id    INTEGER NOT NULL,
            state        INTEGER NOT NULL DEFAULT 1,
            ts_inicio    TEXT    NOT NULL,
            ts_fin       TEXT,
            duracion_min REAL,
            hora_inicio  REAL    NOT NULL,
            dia_semana   INTEGER NOT NULL,
            mes          INTEGER NOT NULL,
            es_finde     INTEGER NOT NULL,
            es_excepcion INTEGER DEFAULT 0,
            created_at   TEXT    DEFAULT (datetime('now')),
            FOREIGN KEY (device_id) REFERENCES device_catalog(id)
        );
        CREATE INDEX IF NOT EXISTS idx_ses_device     ON device_sessions(device_id);
        CREATE INDEX IF NOT EXISTS idx_ses_device_fin ON device_sessions(device_id, ts_fin);
        CREATE TABLE IF NOT EXISTS ml_models_meta (
            device_id       INTEGER PRIMARY KEY,
            ultima_sesiones INTEGER DEFAULT 0,
            ultimo_train    TEXT,
            mae_minutos     REAL
        );
        CREATE TABLE IF NOT EXISTS ml_anomalias (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            device_id  INTEGER NOT NULL,
            session_id INTEGER,
            ts         TEXT DEFAULT (datetime('now')),
            tipo       TEXT,
            exceso_min REAL,
            resolucion TEXT,
            FOREIGN KEY (device_id) REFERENCES device_catalog(id)
        );
    """)
    con.commit()
    con.close()

# ─── Fix 1: cierre de sesiones huérfanas ─────────────────────────────────────

def cerrar_sesiones_huerfanas():
    """
    Al arrancar Nina, revisa si quedaron sesiones con ts_fin NULL
    (dispositivos que estaban encendidos cuando Nina se cerró o la Pi se apagó).

    - Huérfana < 8h  → calcular duración aproximada y cerrarla normalmente.
                        Se incluye en el entrenamiento del modelo.
    - Huérfana >= 8h → marcarla como excepción y cerrarla con duración 0.
                        Se excluye del entrenamiento para no contaminar el modelo.

    También limpia _sesiones_activas para que no queden referencias fantasma.
    """
    ahora = datetime.now()
    con   = _conn()
    rows  = con.execute(
        "SELECT id, device_id, ts_inicio FROM device_sessions "
        "WHERE ts_fin IS NULL"
    ).fetchall()
    con.close()

    if not rows:
        return

    log.info(f"[Fix 1] Encontradas {len(rows)} sesiones huérfanas. Cerrando...")

    for row in rows:
        sid       = row["id"]
        ts_inicio = datetime.fromisoformat(row["ts_inicio"])
        antiguedad_h = (ahora - ts_inicio).total_seconds() / 3600

        con = _conn()
        if antiguedad_h < _HUERFANA_MAX_HORAS:
            # Sesión reciente: calcular duración aproximada
            duracion = (ahora - ts_inicio).total_seconds() / 60
            con.execute(
                "UPDATE device_sessions "
                "SET ts_fin=?, duracion_min=?, state=0 WHERE id=?",
                (ahora.isoformat(), duracion, sid)
            )
            log.info(
                f"[Fix 1] Sesión {sid} cerrada — duración aprox. {duracion:.1f} min"
            )
        else:
            # Sesión muy antigua: descartar del modelo
            con.execute(
                "UPDATE device_sessions "
                "SET ts_fin=?, duracion_min=0, state=0, es_excepcion=1 WHERE id=?",
                (ahora.isoformat(), sid)
            )
            log.info(
                f"[Fix 1] Sesión {sid} descartada — abierta {antiguedad_h:.1f}h "
                f"(>{_HUERFANA_MAX_HORAS}h, marcada excepción)"
            )
        con.commit()
        con.close()

    # Limpiar referencias en memoria
    with _sesiones_lock:
        _sesiones_activas.clear()

    log.info("[Fix 1] Sesiones huérfanas procesadas.")

# ─── Catálogo device_id ↔ nombre ──────────────────────────────────────────────

_catalog_cache: dict[str, int] = {}
_catalog_lock  = threading.Lock()

def _obtener_o_crear_device_id(entity_id: str, name: str) -> int:
    with _catalog_lock:
        if entity_id in _catalog_cache:
            return _catalog_cache[entity_id]
    con = _conn()
    row = con.execute(
        "SELECT id FROM device_catalog WHERE entity_id=?", (entity_id,)
    ).fetchone()
    if row:
        did = row["id"]
    else:
        cur = con.execute(
            "INSERT INTO device_catalog (entity_id, name) VALUES (?,?)",
            (entity_id, name)
        )
        did = cur.lastrowid
        con.commit()
        log.info(f"Catálogo: {name} ({entity_id}) → device_id={did}")
    con.close()
    with _catalog_lock:
        _catalog_cache[entity_id] = did
    return did

def _obtener_nombre(device_id: int) -> str:
    con = _conn()
    row = con.execute(
        "SELECT name, entity_id FROM device_catalog WHERE id=?", (device_id,)
    ).fetchone()
    con.close()
    return (row["name"] or row["entity_id"]) if row else f"dispositivo {device_id}"

def _obtener_entity_id(device_id: int) -> str:
    con = _conn()
    row = con.execute(
        "SELECT entity_id FROM device_catalog WHERE id=?", (device_id,)
    ).fetchone()
    con.close()
    return row["entity_id"] if row else ""

def listar_catalogo() -> list[dict]:
    con  = _conn()
    rows = con.execute(
        "SELECT id, entity_id, name, registrado FROM device_catalog ORDER BY id"
    ).fetchall()
    con.close()
    return [dict(r) for r in rows]

# ─── Registro de sesiones ─────────────────────────────────────────────────────

_sesiones_activas: dict[str, dict] = {}
_sesiones_lock = threading.Lock()

def _es_excluido(entity_id: str, name: str) -> bool:
    return any(x in f"{entity_id} {name}".lower() for x in _EXCLUIR_ML)

def registrar_encendido(entity_id: str, name: str):
    """
    Registra el inicio de una sesión de uso.

    Fix 2 — Debounce:
    Si el dispositivo ya tiene una sesión activa abierta hace menos de
    _DEBOUNCE_SEGUNDOS (2 min), se ignora el evento. Esto evita registros
    duplicados causados por refrescos o eventos redundantes de HA.
    """
    if _es_excluido(entity_id, name):
        return

    # ── Fix 2: verificar debounce ─────────────────────────────────────────────
    with _sesiones_lock:
        sesion_existente = _sesiones_activas.get(entity_id)
        if sesion_existente:
            antiguedad_s = (
                datetime.now() - sesion_existente["ts_inicio"]
            ).total_seconds()
            if antiguedad_s < _DEBOUNCE_SEGUNDOS:
                log.info(
                    f"[Fix 2] Debounce: encendido ignorado para {name} "
                    f"(sesión activa desde hace {antiguedad_s:.0f}s)"
                )
                return
            # Sesión activa pero más antigua que el debounce:
            # el dispositivo se apagó y volvió a encender sin que Nina lo viera.
            # Cerrar la sesión anterior antes de abrir la nueva.
            log.info(
                f"[Fix 2] Sesión previa sin cerrar para {name} "
                f"({antiguedad_s:.0f}s). Cerrando antes de abrir nueva."
            )
            _cerrar_sesion_interna(entity_id, sesion_existente)

    ahora     = datetime.now()
    hora_dec  = ahora.hour + ahora.minute / 60
    device_id = _obtener_o_crear_device_id(entity_id, name)

    con = _conn()
    cur = con.execute(
        "INSERT INTO device_sessions "
        "(device_id, state, ts_inicio, hora_inicio, dia_semana, mes, es_finde) "
        "VALUES (?, 1, ?, ?, ?, ?, ?)",
        (device_id, ahora.isoformat(), hora_dec,
         ahora.weekday(), ahora.month,
         1 if ahora.weekday() >= 5 else 0)
    )
    sid = cur.lastrowid
    con.commit()
    con.close()

    with _sesiones_lock:
        _sesiones_activas[entity_id] = {
            "session_id": sid,
            "device_id":  device_id,
            "ts_inicio":  ahora,
            "name":       name,
        }
    log.info(f"Sesión ON: {name} (device_id={device_id}) session_id={sid}")

def _cerrar_sesion_interna(entity_id: str, info: dict):
    """
    Cierra una sesión activa directamente desde memoria.
    Usado internamente por debounce y por registrar_apagado.
    Debe llamarse con _sesiones_lock ya adquirido o de forma segura.
    """
    ahora    = datetime.now()
    duracion = (ahora - info["ts_inicio"]).total_seconds() / 60
    con = _conn()
    con.execute(
        "UPDATE device_sessions SET ts_fin=?, duracion_min=?, state=0 WHERE id=?",
        (ahora.isoformat(), duracion, info["session_id"])
    )
    con.commit()
    con.close()
    log.info(
        f"Sesión OFF (interna): {info['name']} — {duracion:.1f} min"
    )

def registrar_apagado(entity_id: str):
    with _sesiones_lock:
        info = _sesiones_activas.pop(entity_id, None)
    if not info:
        return
    _cerrar_sesion_interna(entity_id, info)

def marcar_sesion_excepcion(session_id: int):
    con = _conn()
    con.execute(
        "UPDATE device_sessions SET es_excepcion=1 WHERE id=?", (session_id,)
    )
    con.commit()
    con.close()

# ─── Features 100% numéricas ─────────────────────────────────────────────────

def _circ(val, periodo):
    r = val * 2 * math.pi / periodo
    return math.sin(r), math.cos(r)

def _construir_features(device_id, hora_inicio, dia_semana, mes,
                         es_finde, dur_anterior=0.0, n_sesiones_7d=0):
    sh, ch = _circ(hora_inicio, 24)
    sd, cd = _circ(dia_semana,  7)
    sm, cm = _circ(mes,         12)
    return [float(device_id), sh, ch, sd, cd, sm, cm,
            float(es_finde), float(dur_anterior), float(n_sesiones_7d)]

def _ultimas_sesiones(device_id, n=50, solo_completas=True):
    con = _conn()
    f   = "AND ts_fin IS NOT NULL AND es_excepcion=0" if solo_completas else ""
    rows = con.execute(
        f"SELECT * FROM device_sessions WHERE device_id=? {f} "
        f"ORDER BY id DESC LIMIT ?",
        (device_id, n)
    ).fetchall()
    con.close()
    return rows

def _dur_anterior(device_id):
    rows = _ultimas_sesiones(device_id, n=1)
    return float(rows[0]["duracion_min"]) if rows else 0.0

def _n_sesiones_7d(device_id):
    hace7 = (datetime.now() - timedelta(days=7)).isoformat()
    con   = _conn()
    row   = con.execute(
        "SELECT COUNT(*) FROM device_sessions "
        "WHERE device_id=? AND ts_inicio>? AND ts_fin IS NOT NULL",
        (device_id, hace7)
    ).fetchone()
    con.close()
    return row[0] if row else 0

# ─── Entrenamiento RF ─────────────────────────────────────────────────────────

def _model_path(device_id):
    return os.path.join(MODELS_DIR, f"device_{device_id}.pkl")

def _cargar_modelo(device_id):
    p = _model_path(device_id)
    if not os.path.exists(p):
        return None
    try:
        with open(p, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None

def entrenar_modelo(device_id):
    rows = _ultimas_sesiones(device_id, n=300)
    if len(rows) < MIN_SESIONES:
        return None
    X, y = [], []
    for i, r in enumerate(rows):
        dur_ant = float(rows[i+1]["duracion_min"]) if i+1 < len(rows) else 0.0
        X.append(_construir_features(
            r["device_id"], r["hora_inicio"], r["dia_semana"],
            r["mes"], r["es_finde"], dur_ant, _n_sesiones_7d(device_id)
        ))
        y.append(float(r["duracion_min"]))
    X, y = np.array(X, dtype=np.float64), np.array(y, dtype=np.float64)
    modelo = RandomForestRegressor(
        n_estimators=100, max_depth=6,
        min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    modelo.fit(X, y)
    mae   = float(np.mean(np.abs(modelo.predict(X[-10:]) - y[-10:]))) \
            if len(y) >= 10 else 0.0
    std_y = float(np.std(y))
    with open(_model_path(device_id), "wb") as f:
        pickle.dump({"modelo": modelo, "std_y": std_y}, f)
    con = _conn()
    con.execute(
        "INSERT INTO ml_models_meta "
        "(device_id, ultima_sesiones, ultimo_train, mae_minutos) "
        "VALUES (?,?,?,?) ON CONFLICT(device_id) DO UPDATE SET "
        "ultima_sesiones=excluded.ultima_sesiones, "
        "ultimo_train=excluded.ultimo_train, "
        "mae_minutos=excluded.mae_minutos",
        (device_id, len(rows), datetime.now().isoformat(), mae)
    )
    con.commit()
    con.close()
    log.info(
        f"[{_obtener_nombre(device_id)}] RF entrenado — "
        f"{len(rows)} sesiones, MAE≈{mae:.1f} min"
    )
    return modelo

def predecir_duracion(device_id, hora_inicio, dia_semana, mes, es_finde):
    data = _cargar_modelo(device_id)
    if data is None:
        if entrenar_modelo(device_id) is None:
            return None
        data = _cargar_modelo(device_id)
        if data is None:
            return None
    feats = _construir_features(
        device_id, hora_inicio, dia_semana, mes, es_finde,
        _dur_anterior(device_id), _n_sesiones_7d(device_id)
    )
    pred = float(data["modelo"].predict([feats])[0])
    return {
        "prediccion_min": max(pred, 1.0),
        "std_min":        max(data["std_y"], float(MIN_STD_MINUTOS)),
    }

# ─── Anomalías ────────────────────────────────────────────────────────────────

def _anomalias_recientes(device_id, n=7):
    con  = _conn()
    rows = con.execute(
        "SELECT * FROM ml_anomalias WHERE device_id=? ORDER BY id DESC LIMIT ?",
        (device_id, n)
    ).fetchall()
    con.close()
    return rows

def clasificar_anomalia(device_id, exceso_min):
    recientes    = _anomalias_recientes(device_id, n=CONSECUTIVAS_NUEVO+1)
    consecutivas = 0
    for a in recientes:
        if a["resolucion"] == "actualizado":
            break
        consecutivas += 1
    if consecutivas >= CONSECUTIVAS_NUEVO - 1:
        return "nuevo_patron"
    elif consecutivas >= CONSECUTIVAS_PATRON - 1:
        return "patron_emergente"
    return "excepcion"

def registrar_anomalia(device_id, session_id, tipo, exceso_min, resolucion):
    con = _conn()
    con.execute(
        "INSERT INTO ml_anomalias "
        "(device_id, session_id, tipo, exceso_min, resolucion) "
        "VALUES (?,?,?,?,?)",
        (device_id, session_id, tipo, exceso_min, resolucion)
    )
    con.commit()
    con.close()

def actualizar_patron(device_id):
    con = _conn()
    ids = [r[0] for r in con.execute(
        "SELECT id FROM device_sessions WHERE device_id=? ORDER BY id DESC LIMIT 10",
        (device_id,)
    ).fetchall()]
    if ids:
        con.execute(
            f"UPDATE device_sessions SET es_excepcion=0 "
            f"WHERE id IN ({','.join('?'*len(ids))})",
            ids
        )
    con.commit()
    con.close()
    entrenar_modelo(device_id)
    log.info(f"[{_obtener_nombre(device_id)}] Patrón actualizado y RF reentrenado.")

# ─── Monitor ──────────────────────────────────────────────────────────────────

_aviso_fn    = None
_escuchar_fn = None
_ultimo_aviso: dict[str, datetime] = {}
_COOLDOWN    = timedelta(minutes=20)

def init_ml_monitor(aviso_callback, escuchar_callback):
    global _aviso_fn, _escuchar_fn
    _aviso_fn, _escuchar_fn = aviso_callback, escuchar_callback
    threading.Thread(
        target=_bucle_monitor, daemon=True, name="ml-monitor"
    ).start()
    threading.Thread(
        target=_job_reentrenamiento, daemon=True, name="ml-retrain"
    ).start()
    log.info("Monitor ML + reentrenamiento nocturno iniciados.")

def _bucle_monitor():
    time.sleep(60)
    while True:
        try:
            _chequear_sesiones_activas()
        except Exception as e:
            log.error(f"Monitor: {e}")
        time.sleep(MONITOR_INTERVAL_S)

def _job_reentrenamiento():
    while True:
        time.sleep(RETRAIN_INTERVAL_H * 3600)
        con     = _conn()
        devices = [r[0] for r in con.execute(
            "SELECT DISTINCT device_id FROM device_sessions "
            "WHERE ts_fin IS NOT NULL"
        ).fetchall()]
        con.close()
        for did in devices:
            try:
                entrenar_modelo(did)
            except Exception as e:
                log.error(f"Retrain device_id={did}: {e}")

def _chequear_sesiones_activas():
    ahora = datetime.now()
    with _sesiones_lock:
        activas = dict(_sesiones_activas)
    for entity_id, info in activas.items():
        if (u := _ultimo_aviso.get(entity_id)) and (ahora - u) < _COOLDOWN:
            continue
        device_id           = info["device_id"]
        ts_inicio           = info["ts_inicio"]
        duracion_actual_min = (ahora - ts_inicio).total_seconds() / 60
        pred = predecir_duracion(
            device_id,
            ts_inicio.hour + ts_inicio.minute / 60,
            ts_inicio.weekday(), ts_inicio.month,
            1 if ts_inicio.weekday() >= 5 else 0
        )
        if pred is None:
            continue
        umbral = pred["prediccion_min"] + ANOMALY_FACTOR * pred["std_min"]
        if duracion_actual_min <= umbral:
            continue
        exceso = duracion_actual_min - pred["prediccion_min"]
        tipo   = clasificar_anomalia(device_id, exceso)
        nombre = _obtener_nombre(device_id)
        _ultimo_aviso[entity_id] = ahora
        _gestionar_anomalia(
            entity_id, device_id, nombre, info["session_id"],
            tipo, exceso, pred["prediccion_min"]
        )

def _gestionar_anomalia(entity_id, device_id, nombre, session_id,
                         tipo, exceso_min, pred_min):
    if not _aviso_fn or not _escuchar_fn:
        return
    h, m   = int(pred_min // 60), int(pred_min % 60)
    t_pred = f"{h}h {m}min" if h else f"{m} minutos"
    mensajes = {
        "excepcion":
            f"Señor, {nombre} lleva más tiempo del habitual. "
            f"Normalmente lo usa {t_pred}. ¿Sigue en uso o lo apago?",
        "patron_emergente":
            f"Señor, {nombre} lleva varias veces más tiempo del patrón. "
            f"¿Actualizo su rutina o lo apago?",
        "nuevo_patron":
            f"Señor, su rutina con {nombre} parece haber cambiado. "
            f"¿Actualizo el horario habitual?",
    }
    _aviso_fn(mensajes[tipo], importante=(tipo != "excepcion"))
    respuesta = _escuchar_fn(timeout=35)
    _procesar_respuesta(
        entity_id, device_id, nombre, session_id, tipo, exceso_min, respuesta
    )

def _procesar_respuesta(entity_id, device_id, nombre, session_id,
                         tipo, exceso_min, respuesta):
    import homeassistant as HA
    if respuesta is None:
        registrar_anomalia(device_id, session_id, tipo, exceso_min, "sin_respuesta")
        return
    t = respuesta.lower().strip()
    apagar     = any(p in t for p in ["apaga","apagalo","no","nope","ya no","para","cierra"])
    continua   = any(p in t for p in ["si","sí","sigo","lo uso","dejalo","ok","dale","necesito"])
    actualizar = any(p in t for p in ["actualiza","actualizar","cambia","nueva rutina","guarda","aprende"])
    if apagar:
        HA.apagar(entity_id)
        _aviso_fn(f"De acuerdo, apago {nombre}, señor.", importante=False)
        registrar_anomalia(device_id, session_id, tipo, exceso_min, "apagado")
        if session_id:
            marcar_sesion_excepcion(session_id)
    elif actualizar or (tipo == "nuevo_patron" and continua):
        actualizar_patron(device_id)
        _aviso_fn(f"Rutina de {nombre} actualizada, señor.", importante=False)
        registrar_anomalia(device_id, session_id, tipo, exceso_min, "actualizado")
    elif continua:
        _aviso_fn("Entendido, lo dejo encendido, señor.", importante=False)
        registrar_anomalia(device_id, session_id, tipo, exceso_min, "continua")
        if tipo == "excepcion" and session_id:
            marcar_sesion_excepcion(session_id)
    else:
        _aviso_fn("No entendí bien, señor. Lo dejo como está.", importante=False)
        registrar_anomalia(device_id, session_id, tipo, exceso_min, "ambiguo")

# ─── Resumen legible ──────────────────────────────────────────────────────────

def resumen_rutina_ml(device_id: int) -> str:
    nombre = _obtener_nombre(device_id)
    rows   = _ultimas_sesiones(device_id, n=60)
    if len(rows) < MIN_SESIONES:
        return f"Aún no tengo suficiente histórico de {nombre}, señor."
    horas = [r["hora_inicio"] for r in rows]
    durs  = [r["duracion_min"] for r in rows]
    sm = sum(math.sin(h * 2 * math.pi / 24) for h in horas) / len(horas)
    cm = sum(math.cos(h * 2 * math.pi / 24) for h in horas) / len(horas)
    mh = math.atan2(sm, cm) % (2 * math.pi) * 24 / (2 * math.pi)
    dm = float(np.mean(durs))
    hf = (mh + dm / 60) % 24
    dias_uso = {r["dia_semana"] for r in rows}
    nd = ["lunes","martes","miércoles","jueves","viernes","sábado","domingo"]
    if len(dias_uso) >= 6:     dias_txt = "todos los días"
    elif dias_uso == {0,1,2,3,4}: dias_txt = "entre semana"
    elif dias_uso == {5,6}:    dias_txt = "los fines de semana"
    else: dias_txt = "los " + ", ".join(nd[d] for d in sorted(dias_uso))
    return (
        f"{nombre}: normalmente encendido {dias_txt} "
        f"desde las {int(mh):02d}:{int((mh%1)*60):02d} "
        f"hasta las {int(hf):02d}:{int((hf%1)*60):02d} "
        f"unos {int(dm)} minutos, señor."
    )

def resumen_todos_los_dispositivos() -> str:
    catalogo = listar_catalogo()
    if not catalogo:
        return "No hay dispositivos registrados aún, señor."
    descs = [
        resumen_rutina_ml(d["id"]) for d in catalogo
        if "no tengo suficiente" not in resumen_rutina_ml(d["id"]).lower()
    ]
    return ("Su rutina habitual: " + " ".join(descs)) if descs \
           else "Aún no tengo suficiente histórico, señor."
