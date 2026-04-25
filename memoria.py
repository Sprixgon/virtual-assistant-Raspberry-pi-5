#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de memoria persistente y recordatorios para Nina.
Requiere:  pip install apscheduler --break-system-packages
"""

import sqlite3
import time
import threading
import requests
from datetime import datetime, timedelta
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron   import CronTrigger
from apscheduler.triggers.date   import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger


DB_PATH = "/home/pi/nina_memoria.db"   # ajusta a tu usuario


# ─────────────────────────────────────────────
#  INICIALIZACIÓN
# ─────────────────────────────────────────────

def init_db():
    """Crea las tablas si no existen."""
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS user_profile (
            key   TEXT PRIMARY KEY,
            value TEXT,
            updated_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS conversations (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            summary    TEXT,
            full_turns TEXT,          -- JSON con turns del chat
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS reminders (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            texto       TEXT NOT NULL,
            trigger_type TEXT NOT NULL,  -- 'date' | 'cron' | 'interval'
            trigger_data TEXT NOT NULL,  -- JSON con parámetros del trigger
            repeat      INTEGER DEFAULT 0,
            active      INTEGER DEFAULT 1,
            created_at  TEXT DEFAULT (datetime('now'))
        );
    """)
    con.commit()
    con.close()


# ─────────────────────────────────────────────
#  PERFIL DE USUARIO
# ─────────────────────────────────────────────

def guardar_dato(key: str, value: str):
    """Guarda o actualiza un dato del usuario (nombre, hábito, etc.)."""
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


def obtener_dato(key: str) -> str | None:
    con = sqlite3.connect(DB_PATH)
    row = con.execute(
        "SELECT value FROM user_profile WHERE key = ?", (key.lower().strip(),)
    ).fetchone()
    con.close()
    return row[0] if row else None


def todos_los_datos() -> dict:
    """Devuelve todo el perfil como diccionario."""
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("SELECT key, value FROM user_profile").fetchall()
    con.close()
    return {k: v for k, v in rows}


def perfil_como_texto() -> str:
    """Formatea el perfil para incluirlo en el system prompt."""
    datos = todos_los_datos()
    if not datos:
        return ""
    lineas = [f"- {k}: {v}" for k, v in datos.items()]
    return "Datos del usuario:\n" + "\n".join(lineas)


# ─────────────────────────────────────────────
#  CONVERSACIONES (resumen)
# ─────────────────────────────────────────────

def guardar_conversacion(summary: str, turns: list):
    """
    Guarda el resumen y los turnos de la conversación.
    turns: lista de dict {"role": ..., "content": ...}
    """
    import json
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "INSERT INTO conversations (summary, full_turns) VALUES (?, ?)",
        (summary, json.dumps(turns, ensure_ascii=False))
    )
    con.commit()
    con.close()


def ultimas_conversaciones(n: int = 3) -> list[dict]:
    """Devuelve los últimos n resúmenes para el contexto."""
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT summary, created_at FROM conversations ORDER BY id DESC LIMIT ?", (n,)
    ).fetchall()
    con.close()
    return [{"summary": r[0], "when": r[1]} for r in rows]


def contexto_reciente_texto(n: int = 3) -> str:
    """Formatea los resúmenes para el system prompt."""
    convs = ultimas_conversaciones(n)
    if not convs:
        return ""
    lineas = [f"- [{c['when'][:16]}] {c['summary']}" for c in convs]
    return "Conversaciones recientes:\n" + "\n".join(lineas)


def resumir_con_llm(turns: list, url: str = "http://127.0.0.1:8080") -> str:
    """Pide a Qwen que resuma la conversación en una oración."""
    import json
    turnos_txt = "\n".join(
        f"{t['role'].upper()}: {t['content']}" for t in turns
    )
    payload = {
        "model": "qwen",
        "messages": [
            {"role": "system", "content":
                "Eres un asistente que resume conversaciones en UNA sola oración "
                "en español, sin adornos. Solo la oración, nada más."},
            {"role": "user", "content":
                f"Resume esta conversación:\n{turnos_txt}"}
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
        # Resumen de emergencia sin LLM
        return "; ".join(
            t["content"][:60] for t in turns if t["role"] == "user"
        )[:200]


# ─────────────────────────────────────────────
#  RECORDATORIOS + SCHEDULER
# ─────────────────────────────────────────────

_hablar_fn = None   # se inyecta desde asistente_voz.py
_scheduler  = None


def init_scheduler(hablar_callback):
    """
    Inicia el scheduler y carga los recordatorios persistidos.
    hablar_callback: la función hablar() del asistente principal.
    """
    global _hablar_fn, _scheduler
    _hablar_fn = hablar_callback

    _scheduler = BackgroundScheduler(timezone="America/Bogota")
    _scheduler.start()
    _cargar_recordatorios_db()


def _disparar_recordatorio(reminder_id: int, texto: str, repeat: bool):
    """Callback que ejecuta el scheduler al dispararse un recordatorio."""
    if _hablar_fn:
        _hablar_fn(f"Recordatorio: {texto}")
    if not repeat:
        # elimina de BD si no se repite
        _desactivar_recordatorio(reminder_id)


def _desactivar_recordatorio(reminder_id: int):
    con = sqlite3.connect(DB_PATH)
    con.execute("UPDATE reminders SET active = 0 WHERE id = ?", (reminder_id,))
    con.commit()
    con.close()


def _cargar_recordatorios_db():
    """Restaura los recordatorios activos al arrancar."""
    import json
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT id, texto, trigger_type, trigger_data, repeat "
        "FROM reminders WHERE active = 1"
    ).fetchall()
    con.close()

    for rid, texto, ttype, tdata_raw, repeat in rows:
        tdata = json.loads(tdata_raw)
        _agendar_job(rid, texto, ttype, tdata, bool(repeat))


def _agendar_job(rid, texto, ttype, tdata, repeat):
    """Agrega un job al scheduler según el tipo de trigger."""
    job_id = f"reminder_{rid}"

    if ttype == "date":
        # tdata: {"run_date": "2025-06-01 07:30:00"}
        run_date = datetime.fromisoformat(tdata["run_date"])
        if run_date <= datetime.now():
            return   # ya pasó
        trigger = DateTrigger(run_date=run_date)

    elif ttype == "cron":
        # tdata: {"hour": 7, "minute": 30, "day_of_week": "mon-fri"}
        trigger = CronTrigger(**tdata)

    elif ttype == "interval":
        # tdata: {"hours": 2} | {"minutes": 30}
        trigger = IntervalTrigger(**tdata)

    else:
        return

    _scheduler.add_job(
        _disparar_recordatorio,
        trigger=trigger,
        args=[rid, texto, repeat],
        id=job_id,
        replace_existing=True,
        misfire_grace_time=60,
    )


def agregar_recordatorio(
    texto: str,
    trigger_type: str,
    trigger_data: dict,
    repeat: bool = False
) -> int:
    """
    Persiste y agenda un recordatorio.

    Ejemplos de uso:
        # Una sola vez mañana a las 7:30
        agregar_recordatorio(
            "Tomar vitaminas",
            "date",
            {"run_date": "2025-06-01 07:30:00"}
        )

        # Cada día lunes a viernes a las 8:00
        agregar_recordatorio(
            "Reunión de equipo",
            "cron",
            {"hour": 8, "minute": 0, "day_of_week": "mon-fri"},
            repeat=True
        )

        # Cada 2 horas
        agregar_recordatorio(
            "Tomar agua",
            "interval",
            {"hours": 2},
            repeat=True
        )
    """
    import json
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.execute(
        "INSERT INTO reminders (texto, trigger_type, trigger_data, repeat) "
        "VALUES (?, ?, ?, ?)",
        (texto, trigger_type, json.dumps(trigger_data), int(repeat))
    )
    rid = cur.lastrowid
    con.commit()
    con.close()

    _agendar_job(rid, texto, trigger_type, trigger_data, repeat)
    return rid


def listar_recordatorios() -> list[dict]:
    """Devuelve recordatorios activos para mostrar al usuario."""
    import json
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT id, texto, trigger_type, trigger_data, repeat, created_at "
        "FROM reminders WHERE active = 1 ORDER BY id DESC"
    ).fetchall()
    con.close()
    return [
        {"id": r[0], "texto": r[1], "tipo": r[2],
         "config": json.loads(r[3]), "repeat": bool(r[4]), "created": r[5]}
        for r in rows
    ]


def cancelar_recordatorio(reminder_id: int):
    _desactivar_recordatorio(reminder_id)
    job_id = f"reminder_{reminder_id}"
    if _scheduler and _scheduler.get_job(job_id):
        _scheduler.remove_job(job_id)


# ─────────────────────────────────────────────
#  EXTRACCIÓN AUTOMÁTICA DE DATOS DEL USUARIO
# ─────────────────────────────────────────────

PATRONES_PERFIL = [
    # (regex, key)  — se expande según necesites
    (r"me llamo\s+(\w+)",              "nombre"),
    (r"mi nombre es\s+(\w+)",          "nombre"),
    (r"tengo\s+(\d+)\s+años",          "edad"),
    (r"soy\s+(desarrollador|médico|ingeniero|estudiante|chef|\w+)",  "profesion"),
    (r"vivo en\s+(.+?)[\.,]",          "ciudad"),
    (r"trabajo\s+(?:en|para)\s+(.+?)[\.,]", "empresa"),
    (r"me levanto a las\s+([\d:apm ]+)", "hora_despertar"),
    (r"duermo a las\s+([\d:apm ]+)",    "hora_dormir"),
    (r"hago ejercicio\s+(.+?)[\.,]",    "rutina_ejercicio"),
    (r"tomo\s+(.+?)\s+(?:cada día|diario|todos los días)", "medicamento_habito"),
]

def extraer_y_guardar_perfil(texto: str):
    """
    Analiza el texto del usuario y guarda automáticamente
    los datos personales que detecta.
    """
    import re
    texto_lower = texto.lower()
    for patron, key in PATRONES_PERFIL:
        m = re.search(patron, texto_lower)
        if m:
            guardar_dato(key, m.group(1).strip().title())


# ─────────────────────────────────────────────
#  DETECCIÓN DE INTENCIÓN DE RECORDATORIO
# ─────────────────────────────────────────────

import re as _re

_INTENT_RECORDATORIO = [
    r"recuérdame",
    r"ponme (?:un )?recordatorio",
    r"avísame",
    r"alarma para",
    r"agenda (?:que|para)",
]

def detectar_intencion_recordatorio(texto: str) -> bool:
    t = texto.lower()
    return any(_re.search(p, t) for p in _INTENT_RECORDATORIO)


def parsear_recordatorio_simple(texto: str) -> dict | None:
    """
    Parsing básico de lenguaje natural para recordatorios simples.
    Para casos complejos se delega al LLM.

    Soporta:
        "recuérdame tomar agua cada 2 horas"
        "recuérdame la reunión mañana a las 9"
        "ponme recordatorio todos los días a las 7:30"
    """
    import json
    t = texto.lower()

    # ── intervalo: "cada N horas/minutos"
    m = _re.search(r"cada (\d+)\s*(hora|horas|minuto|minutos)", t)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        kwargs = {"hours": n} if "hora" in unit else {"minutes": n}
        contenido = _re.sub(r"recuérdame|avísame|ponme.*?recordatorio", "", t).strip()
        contenido = _re.sub(r"cada \d+ (hora|horas|minuto|minutos)", "", contenido).strip()
        return {
            "texto": contenido or texto,
            "trigger_type": "interval",
            "trigger_data": kwargs,
            "repeat": True,
        }

    # ── cron diario: "todos los días a las HH:MM"
    m = _re.search(r"todos los días a las (\d{1,2})[:\s]?(\d{0,2})", t)
    if m:
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        contenido = _re.sub(r"(recuérdame|avísame|ponme.*?recordatorio|todos los días a las \d+[:\s]?\d*)", "", t).strip()
        return {
            "texto": contenido or texto,
            "trigger_type": "cron",
            "trigger_data": {"hour": h, "minute": mi},
            "repeat": True,
        }

    # ── fecha única: "mañana a las HH"
    m = _re.search(r"mañana a las (\d{1,2})[:\s]?(\d{0,2})", t)
    if m:
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        manana = datetime.now() + timedelta(days=1)
        run_date = manana.replace(hour=h, minute=mi, second=0, microsecond=0)
        contenido = _re.sub(r"(recuérdame|avísame|ponme.*?recordatorio|mañana a las \d+[:\s]?\d*)", "", t).strip()
        return {
            "texto": contenido or texto,
            "trigger_type": "date",
            "trigger_data": {"run_date": run_date.strftime("%Y-%m-%d %H:%M:%S")},
            "repeat": False,
        }

    return None   # no se pudo parsear automáticamente
