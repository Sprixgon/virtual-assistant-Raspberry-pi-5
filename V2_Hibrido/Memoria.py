#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modulo de memoria persistente y recordatorios para Nina.
Requiere:  pip install apscheduler --break-system-packages
"""

import sqlite3
import time
import threading
import requests
import re as _re
from datetime import datetime, timedelta
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron     import CronTrigger
from apscheduler.triggers.date     import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger


DB_PATH = "/home/juan/nina_memoria.db"


# ─────────────────────────────────────────────
#  INICIALIZACION
# ─────────────────────────────────────────────

def init_db():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS user_profile (
            key        TEXT PRIMARY KEY,
            value      TEXT,
            updated_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS conversations (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            summary    TEXT,
            full_turns TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS reminders (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            texto             TEXT NOT NULL,
            trigger_type      TEXT NOT NULL,
            trigger_data      TEXT NOT NULL,
            repeat            INTEGER DEFAULT 0,
            active            INTEGER DEFAULT 1,
            con_confirmacion  INTEGER DEFAULT 0,
            intentos          INTEGER DEFAULT 0,
            cumplido          INTEGER DEFAULT 0,
            created_at        TEXT DEFAULT (datetime('now'))
        );
    """)
    # migrar tabla existente si le faltan columnas nuevas
    for col, defval in [
        ("con_confirmacion", "INTEGER DEFAULT 0"),
        ("intentos",         "INTEGER DEFAULT 0"),
        ("cumplido",         "INTEGER DEFAULT 0"),
    ]:
        try:
            cur.execute(f"ALTER TABLE reminders ADD COLUMN {col} {defval}")
        except sqlite3.OperationalError:
            pass
    con.commit()
    con.close()


# ─────────────────────────────────────────────
#  PERFIL DE USUARIO
# ─────────────────────────────────────────────

def guardar_dato(key, value):
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        INSERT INTO user_profile (key, value, updated_at)
        VALUES (?, ?, datetime('now'))
        ON CONFLICT(key) DO UPDATE SET
            value      = excluded.value,
            updated_at = excluded.updated_at
    """, (key.lower().strip(), value.strip()))
    con.commit()
    con.close()


def obtener_dato(key):
    con = sqlite3.connect(DB_PATH)
    row = con.execute(
        "SELECT value FROM user_profile WHERE key = ?", (key.lower().strip(),)
    ).fetchone()
    con.close()
    return row[0] if row else None


def todos_los_datos():
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("SELECT key, value FROM user_profile").fetchall()
    con.close()
    return {k: v for k, v in rows}


def perfil_como_texto():
    datos = todos_los_datos()
    if not datos:
        return ""
    lineas = [f"- {k}: {v}" for k, v in datos.items()]
    return "Datos del usuario:\n" + "\n".join(lineas)


def borrar_perfil():
    con = sqlite3.connect(DB_PATH)
    con.execute("DELETE FROM user_profile")
    con.commit()
    con.close()


# ─────────────────────────────────────────────
#  CONVERSACIONES
# ─────────────────────────────────────────────

def guardar_conversacion(summary, turns):
    import json
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "INSERT INTO conversations (summary, full_turns) VALUES (?, ?)",
        (summary, json.dumps(turns, ensure_ascii=False))
    )
    con.commit()
    con.close()


def ultimas_conversaciones(n=3):
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT summary, created_at FROM conversations ORDER BY id DESC LIMIT ?", (n,)
    ).fetchall()
    con.close()
    return [{"summary": r[0], "when": r[1]} for r in rows]


def contexto_reciente_texto(n=3):
    convs = ultimas_conversaciones(n)
    if not convs:
        return ""
    lineas = [f"- [{c['when'][:16]}] {c['summary']}" for c in convs]
    return "Conversaciones recientes:\n" + "\n".join(lineas)


def resumir_con_llm(turns, url="http://127.0.0.1:8080"):
    import json
    turnos_txt = "\n".join(
        f"{t['role'].upper()}: {t['content']}" for t in turns
    )
    payload = {
        "model": "qwen",
        "messages": [
            {"role": "system", "content":
                "Eres un asistente que resume conversaciones en UNA sola oracion "
                "en español, sin adornos. Solo la oracion, nada mas."},
            {"role": "user", "content":
                f"Resume esta conversacion:\n{turnos_txt}"}
        ],
        "max_tokens": 80,
        "temperature": 0.3,
    }
    try:
        r = requests.post(
            f"{url}/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            json=payload, timeout=30
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return "; ".join(
            t["content"][:60] for t in turns if t["role"] == "user"
        )[:200]


# ─────────────────────────────────────────────
#  RECORDATORIOS
# ─────────────────────────────────────────────

# Callbacks inyectados desde nina.py
# _aviso_fn(texto, importante=False)  →  beep(N) + pausa + hablar
# _escuchar_fn(timeout)               →  str | None
_aviso_fn           = None
_escuchar_fn        = None
_scheduler          = None
_lock_confirm       = threading.Lock()


def init_scheduler(aviso_callback, escuchar_callback):
    """
    aviso_callback debe tener firma: aviso(texto: str, importante: bool = False)
    escuchar_callback debe tener firma: escuchar_confirmacion(timeout: int) -> str | None
    """
    global _aviso_fn, _escuchar_fn, _scheduler
    _aviso_fn    = aviso_callback
    _escuchar_fn = escuchar_callback

    _scheduler = BackgroundScheduler(timezone="America/Bogota")
    _scheduler.start()
    _cargar_recordatorios_db()


# ── helpers de BD ─────────────────────────────

def marcar_cumplido(reminder_id):
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "UPDATE reminders SET cumplido = 1, active = 0 WHERE id = ?",
        (reminder_id,)
    )
    con.commit()
    con.close()


def incrementar_intento(reminder_id):
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "UPDATE reminders SET intentos = intentos + 1 WHERE id = ?",
        (reminder_id,)
    )
    con.commit()
    con.close()


def obtener_intentos(reminder_id):
    con = sqlite3.connect(DB_PATH)
    row = con.execute(
        "SELECT intentos FROM reminders WHERE id = ?", (reminder_id,)
    ).fetchone()
    con.close()
    return row[0] if row else 0


def _desactivar_recordatorio(reminder_id):
    con = sqlite3.connect(DB_PATH)
    con.execute("UPDATE reminders SET active = 0 WHERE id = ?", (reminder_id,))
    con.commit()
    con.close()


# ── lógica de aviso ───────────────────────────

def _es_confirmacion(texto):
    """Detecta si el texto del usuario es una confirmacion positiva."""
    if not texto:
        return False
    t = texto.lower().strip()
    palabras_ok = [
        "si", "sí", "listo", "ya", "hecho", "hice", "esta", "está",
        "claro", "ok", "dale", "confirmo", "confirmado", "lo hice",
        "ya lo hice", "ya esta", "ya está", "lo hice", "termine",
    ]
    return any(p in t for p in palabras_ok)


def _disparar_recordatorio(reminder_id, texto, repeat, con_confirmacion):
    """
    Callback del scheduler.
    - 1er disparo              → aviso normal  (1 beep)
    - Reintentos (intentos > 0) → aviso importante (2 beeps)
    """
    if _aviso_fn is None:
        return

    intentos_previos = obtener_intentos(reminder_id)
    importante = intentos_previos > 0   # reintento → 2 beeps

    _aviso_fn(f"Recordatorio: {texto}", importante=importante)

    if con_confirmacion:
        _flujo_confirmacion(reminder_id, texto, repeat)
    else:
        if not repeat:
            _desactivar_recordatorio(reminder_id)


def _flujo_confirmacion(reminder_id, texto, repeat):
    """Espera confirmacion del usuario. Reintenta si no responde."""
    MAX_INTENTOS     = 2
    ESPERA_REINTENTO = 5 * 60   # 5 minutos en segundos

    time.sleep(1)
    if _aviso_fn:
        # Pregunta de confirmacion = aviso normal (sin beep extra, ya sonó)
        _aviso_fn("Ya lo hiciste?", importante=False)

    respuesta = _escuchar_fn(timeout=30) if _escuchar_fn else None

    if _es_confirmacion(respuesta):
        if _aviso_fn:
            _aviso_fn("Perfecto, señor. Marcado como hecho.", importante=False)
        marcar_cumplido(reminder_id)
        if repeat:
            _desactivar_recordatorio(reminder_id)
        return

    # No confirmó — verificar intentos
    intentos_actuales = obtener_intentos(reminder_id)
    incrementar_intento(reminder_id)

    if intentos_actuales >= MAX_INTENTOS:
        if _aviso_fn:
            _aviso_fn(
                f"Señor, ya le avisé {MAX_INTENTOS} veces lo de {texto}. Lo marco como perdido.",
                importante=True,   # aviso de cierre = importante
            )
        _desactivar_recordatorio(reminder_id)
        return

    # Agenda reintento en 5 minutos
    if _aviso_fn:
        _aviso_fn("De acuerdo, le recuerdo en 5 minutos.", importante=False)

    run_date = datetime.now() + timedelta(seconds=ESPERA_REINTENTO)
    _scheduler.add_job(
        _disparar_recordatorio,
        trigger=DateTrigger(run_date=run_date),
        args=[reminder_id, texto, repeat, True],
        id=f"reintento_{reminder_id}_{intentos_actuales}",
        replace_existing=True,
        misfire_grace_time=60,
    )


# ── carga / agenda ─────────────────────────────

def _cargar_recordatorios_db():
    import json
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT id, texto, trigger_type, trigger_data, repeat, con_confirmacion "
        "FROM reminders WHERE active = 1"
    ).fetchall()
    con.close()

    for rid, texto, ttype, tdata_raw, repeat, con_conf in rows:
        tdata = json.loads(tdata_raw)
        _agendar_job(rid, texto, ttype, tdata, bool(repeat), bool(con_conf))


def _agendar_job(rid, texto, ttype, tdata, repeat, con_confirmacion):
    job_id = f"reminder_{rid}"

    if ttype == "date":
        run_date = datetime.fromisoformat(tdata["run_date"])
        if run_date <= datetime.now():
            return
        trigger = DateTrigger(run_date=run_date)
    elif ttype == "cron":
        trigger = CronTrigger(**tdata)
    elif ttype == "interval":
        trigger = IntervalTrigger(**tdata)
    else:
        return

    _scheduler.add_job(
        _disparar_recordatorio,
        trigger=trigger,
        args=[rid, texto, repeat, con_confirmacion],
        id=job_id,
        replace_existing=True,
        misfire_grace_time=60,
    )


def agregar_recordatorio(texto, trigger_type, trigger_data, repeat=False, con_confirmacion=False):
    import json
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.execute(
        "INSERT INTO reminders "
        "(texto, trigger_type, trigger_data, repeat, con_confirmacion) "
        "VALUES (?, ?, ?, ?, ?)",
        (texto, trigger_type, json.dumps(trigger_data), int(repeat), int(con_confirmacion))
    )
    rid = cur.lastrowid
    con.commit()
    con.close()
    _agendar_job(rid, texto, trigger_type, trigger_data, repeat, con_confirmacion)
    return rid


def cancelar_recordatorio(reminder_id):
    _desactivar_recordatorio(reminder_id)
    job_id = f"reminder_{reminder_id}"
    if _scheduler and _scheduler.get_job(job_id):
        _scheduler.remove_job(job_id)


def cancelar_recordatorio_por_nombre(nombre):
    """Cancela el primer recordatorio activo cuyo texto contenga nombre."""
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT id FROM reminders WHERE active=1 AND lower(texto) LIKE ?",
        (f"%{nombre.lower()}%",)
    ).fetchall()
    con.close()
    if not rows:
        return False
    for (rid,) in rows:
        cancelar_recordatorio(rid)
    return True


def listar_recordatorios_activos():
    import json
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT id, texto, trigger_type, trigger_data, repeat, con_confirmacion "
        "FROM reminders WHERE active=1 ORDER BY id"
    ).fetchall()
    con.close()
    return [
        {
            "id": r[0], "texto": r[1], "tipo": r[2],
            "config": json.loads(r[3]), "repeat": bool(r[4]),
            "con_confirmacion": bool(r[5]),
        }
        for r in rows
    ]


def obtener_recordatorios_hoy():
    """Devuelve recordatorios cron/interval activos y date de hoy."""
    import json
    hoy = datetime.now().strftime("%Y-%m-%d")
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT id, texto, trigger_type, trigger_data FROM reminders WHERE active=1"
    ).fetchall()
    con.close()
    resultado = []
    for rid, texto, ttype, tdata_raw in rows:
        tdata = json.loads(tdata_raw)
        if ttype in ("cron", "interval"):
            resultado.append({"id": rid, "texto": texto, "tipo": ttype})
        elif ttype == "date":
            if tdata.get("run_date", "").startswith(hoy):
                resultado.append({"id": rid, "texto": texto, "tipo": ttype,
                                  "hora": tdata["run_date"][11:16]})
    return resultado


def obtener_siguiente_recordatorio():
    """Devuelve el próximo job del scheduler."""
    if not _scheduler:
        return None
    jobs = _scheduler.get_jobs()
    if not jobs:
        return None
    jobs_con_fecha = []
    for job in jobs:
        try:
            nf = job.next_run_time
            if nf:
                jobs_con_fecha.append((nf, job))
        except Exception:
            pass
    if not jobs_con_fecha:
        return None
    jobs_con_fecha.sort(key=lambda x: x[0])
    siguiente_time, siguiente_job = jobs_con_fecha[0]
    return {"job_id": siguiente_job.id, "cuando": siguiente_time}


# ─────────────────────────────────────────────
#  EXTRACCION AUTOMATICA DE PERFIL
# ─────────────────────────────────────────────

PATRONES_PERFIL = [
    (r"me llamo\s+(\w+)",                                          "nombre"),
    (r"mi nombre es\s+(\w+)",                                      "nombre"),
    (r"tengo\s+(\d+)\s+a(?:ñ|n)os",                               "edad"),
    (r"soy\s+(desarrollador|medico|ingeniero|estudiante|chef|\w+)","profesion"),
    (r"vivo en\s+(.+?)[\.,]",                                      "ciudad"),
    (r"trabajo\s+(?:en|para)\s+(.+?)[\.,]",                        "empresa"),
    (r"me levanto a las\s+([\d:apm ]+)",                           "hora_despertar"),
    (r"duermo a las\s+([\d:apm ]+)",                               "hora_dormir"),
    (r"hago ejercicio\s+(.+?)[\.,]",                               "rutina_ejercicio"),
    (r"tomo\s+(.+?)\s+(?:cada d(?:i|í)a|diario|todos los d(?:i|í)as)", "medicamento_habito"),
]

def extraer_y_guardar_perfil(texto):
    texto_lower = texto.lower()
    for patron, key in PATRONES_PERFIL:
        m = _re.search(patron, texto_lower)
        if m:
            guardar_dato(key, m.group(1).strip().title())


# ─────────────────────────────────────────────
#  PARSER DE RECORDATORIO ESTRUCTURADO
# ─────────────────────────────────────────────
#
#  Formato del comando de voz esperado:
#
#    "crear recordatorio <nombre> <cuando> [con confirmación]"
#    "crear alarma       <nombre> <cuando> [con confirmación]"
#    "crear evento       <nombre> <cuando> [con confirmación]"
#
#  Ejemplos:
#    "crear recordatorio estudiar inglés todos los días a las 10 pm"
#    "crear alarma reunión mañana a las 3"
#    "crear recordatorio tomar agua cada 2 horas con confirmación"
#    "crear recordatorio pastilla en 30 minutos"
#    "crear alarma despertador a las 6"      ← hoy o mañana según hora actual
#
#  El parser trabaja en 4 pasos independientes sobre el texto normalizado:
#    1. Quitar prefijo de acción  (crear / nueva / agregar …)
#    2. Quitar modificador        (con confirmación)
#    3. Detectar frecuencia/trigger
#    4. Extraer nombre = lo que queda
# ─────────────────────────────────────────────

import unicodedata as _ud

def _norm(texto: str) -> str:
    """Minúsculas + quitar tildes + colapsar espacios. Sin regex."""
    nfkd = _ud.normalize("NFD", texto.lower())
    s = "".join(c for c in nfkd if _ud.category(c) != "Mn")
    for ch in "¿?¡!.,;:\"'()[]{}":
        s = s.replace(ch, " ")
    return " ".join(s.split())


# Prefijos de acción que se eliminan del texto antes de extraer el nombre
_PREFIJO_ACCION = _re.compile(
    r"^(?:crear?|nuevo|nueva|agregar?|anadir?|programar?)\s+"
    r"(?:un[ao]?\s+)?"                         # artículo opcional: un, una, unos
    r"(?:recordatorio|alarma|evento|aviso|alerta)\s*",
    _re.IGNORECASE,
)

# Modificador: con confirmación
_MOD_CONFIRMACION = _re.compile(r"\bcon\s+confirmacion\b")

# ── bloques de tiempo (orden importa: más específico primero) ──────────────────

# "todos los días a las HH[:MM] [am|pm]"
_RE_CRON_DIARIO = _re.compile(
    r"todos\s+los\s+dias?\s+a\s+las\s+(\d{1,2})(?:[:\s](\d{2}))?\s*(am|pm)?"
)

# "cada N horas|minutos"
_RE_INTERVAL = _re.compile(
    r"cada\s+(\d+)\s*(hora|horas|minuto|minutos)"
)

# "en N minutos|horas"  (temporizador one-shot)
_RE_EN_N = _re.compile(
    r"\ben\s+(\d+)\s*(minuto|minutos|hora|horas)\b"
)

# "mañana a las HH[:MM] [am|pm]"
_RE_MANANA = _re.compile(
    r"manana\s+a\s+las\s+(\d{1,2})(?:[:\s](\d{2}))?\s*(am|pm)?"
)

# "hoy|esta tarde|esta noche a las HH[:MM] [am|pm]"
_RE_HOY = _re.compile(
    r"(?:hoy|esta\s+tarde|esta\s+noche)\s+a\s+las\s+(\d{1,2})(?:[:\s](\d{2}))?\s*(am|pm)?"
)

# "a las HH[:MM] [am|pm]"  (sin día → hoy o mañana según si ya pasó)
_RE_HORA_SOLA = _re.compile(
    r"\ba\s+las\s+(\d{1,2})(?:[:\s](\d{2}))?\s*(am|pm)?"
)


def _hora_a_24(h: int, mi: int, ampm: str | None) -> tuple[int, int]:
    """Convierte hora 12h con am/pm a 24h."""
    if ampm == "pm" and h != 12:
        h += 12
    elif ampm == "am" and h == 12:
        h = 0
    return h, mi


def _quitar_bloque_tiempo(t: str) -> str:
    """Elimina del texto normalizado todos los fragmentos de tiempo."""
    for pat in (_RE_CRON_DIARIO, _RE_INTERVAL, _RE_EN_N,
                _RE_MANANA, _RE_HOY, _RE_HORA_SOLA):
        t = pat.sub("", t)
    # quitar palabras funcionales sobrantes (solo como palabras completas)
    for palabra in (r"\ba\b", r"\blas\b", r"\bpara\b", r"\bde\b",
                    r"\blos\b", r"\bdias\b", r"\btodos\b", r"\bcon\b",
                    r"\bconfirmacion\b"):
        t = _re.sub(palabra, " ", t)
    # quitar "s" suelta que queda del plural "horas/minutos" al recortar
    t = _re.sub(r"\bs\b", " ", t)
    return " ".join(t.split())


def detectar_con_confirmacion(texto: str) -> bool:
    return bool(_MOD_CONFIRMACION.search(_norm(texto)))


def parsear_recordatorio_nuevo(texto: str) -> dict | None:
    """
    Parser estructurado para el formato de comando explícito.
    Retorna dict compatible con agregar_recordatorio() o None si no parsea.
    """
    t = _norm(texto)

    # 1. Verificar que empieza con prefijo de acción + tipo
    if not _PREFIJO_ACCION.match(t):
        return None

    # 2. Quitar prefijo de acción
    t_sin_prefijo = _PREFIJO_ACCION.sub("", t).strip()

    # 3. Detectar y quitar modificador con confirmación
    con_conf = bool(_MOD_CONFIRMACION.search(t_sin_prefijo))
    t_sin_mod = _MOD_CONFIRMACION.sub("", t_sin_prefijo).strip()

    # ── 4. Detectar trigger (más específico primero) ──────────────────────────

    # CRON DIARIO: "todos los días a las 10 pm"
    m = _RE_CRON_DIARIO.search(t_sin_mod)
    if m:
        h, mi_str, ampm = int(m.group(1)), m.group(2) or "0", m.group(3)
        h, mi = _hora_a_24(h, int(mi_str), ampm)
        nombre = _quitar_bloque_tiempo(t_sin_mod).strip() or "Recordatorio diario"
        return {
            "texto": nombre,
            "trigger_type": "cron",
            "trigger_data": {"hour": h, "minute": mi},
            "repeat": True,
            "con_confirmacion": con_conf,
        }

    # INTERVALO: "cada 2 horas"
    m = _RE_INTERVAL.search(t_sin_mod)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        kwargs = {"hours": n} if "hora" in unit else {"minutes": n}
        nombre = _quitar_bloque_tiempo(t_sin_mod).strip() or f"Cada {n} {'hora' if 'hora' in unit else 'minuto'}s"
        return {
            "texto": nombre,
            "trigger_type": "interval",
            "trigger_data": kwargs,
            "repeat": True,
            "con_confirmacion": con_conf,
        }

    # TEMPORIZADOR: "en 30 minutos"
    m = _RE_EN_N.search(t_sin_mod)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        delta = timedelta(hours=n) if "hora" in unit else timedelta(minutes=n)
        run_date = datetime.now() + delta
        nombre = _quitar_bloque_tiempo(t_sin_mod).strip() or f"Temporizador {n} {'hora' if 'hora' in unit else 'minuto'}s"
        return {
            "texto": nombre,
            "trigger_type": "date",
            "trigger_data": {"run_date": run_date.strftime("%Y-%m-%d %H:%M:%S")},
            "repeat": False,
            "con_confirmacion": con_conf,
        }

    # MAÑANA A LAS HH
    m = _RE_MANANA.search(t_sin_mod)
    if m:
        h, mi_str, ampm = int(m.group(1)), m.group(2) or "0", m.group(3)
        h, mi = _hora_a_24(h, int(mi_str), ampm)
        run_date = (datetime.now() + timedelta(days=1)).replace(
            hour=h, minute=mi, second=0, microsecond=0)
        nombre = _quitar_bloque_tiempo(t_sin_mod).strip() or "Recordatorio"
        return {
            "texto": nombre,
            "trigger_type": "date",
            "trigger_data": {"run_date": run_date.strftime("%Y-%m-%d %H:%M:%S")},
            "repeat": False,
            "con_confirmacion": con_conf,
        }

    # HOY A LAS HH
    m = _RE_HOY.search(t_sin_mod)
    if m:
        h, mi_str, ampm = int(m.group(1)), m.group(2) or "0", m.group(3)
        h, mi = _hora_a_24(h, int(mi_str), ampm)
        run_date = datetime.now().replace(hour=h, minute=mi, second=0, microsecond=0)
        nombre = _quitar_bloque_tiempo(t_sin_mod).strip() or "Recordatorio"
        return {
            "texto": nombre,
            "trigger_type": "date",
            "trigger_data": {"run_date": run_date.strftime("%Y-%m-%d %H:%M:%S")},
            "repeat": False,
            "con_confirmacion": con_conf,
        }

    # HORA SOLA: "a las 6"  → hoy si no pasó, mañana si ya pasó
    m = _RE_HORA_SOLA.search(t_sin_mod)
    if m:
        h, mi_str, ampm = int(m.group(1)), m.group(2) or "0", m.group(3)
        h, mi = _hora_a_24(h, int(mi_str), ampm)
        ahora = datetime.now()
        run_date = ahora.replace(hour=h, minute=mi, second=0, microsecond=0)
        if run_date <= ahora:
            run_date += timedelta(days=1)
        nombre = _quitar_bloque_tiempo(t_sin_mod).strip() or "Recordatorio"
        return {
            "texto": nombre,
            "trigger_type": "date",
            "trigger_data": {"run_date": run_date.strftime("%Y-%m-%d %H:%M:%S")},
            "repeat": False,
            "con_confirmacion": con_conf,
        }

    return None

