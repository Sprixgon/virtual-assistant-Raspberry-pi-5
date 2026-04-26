cat > ~/asistente_voz.py << 'FINARCHIVO'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Asistente Nina - Raspberry Pi 5 (4GB)

import os
import sys
import time
import wave
import struct
import random
import subprocess
import requests
import re
import select
import math
import json
import threading

# ============ AUTO-ACTIVAR VENV SI EXISTE ============
VENV_PATH = os.path.expanduser("~/asistente_env")
if os.path.exists(VENV_PATH):
    venv_python = os.path.join(VENV_PATH, "bin", "python")
    if sys.executable != venv_python:
        os.execv(venv_python, [venv_python] + sys.argv)

import webrtcvad
from memoria import (
    init_db, init_scheduler,
    extraer_y_guardar_perfil, perfil_como_texto, borrar_perfil,
    guardar_conversacion, resumir_con_llm, contexto_reciente_texto,
    agregar_recordatorio, cancelar_recordatorio_por_nombre,
    listar_recordatorios_activos, obtener_recordatorios_hoy,
    obtener_siguiente_recordatorio,
    detectar_intencion_recordatorio, parsear_recordatorio_simple,
    detectar_con_confirmacion,
)

# ============ CONFIGURACION ============
MODELO        = os.path.expanduser("~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
URL           = "http://127.0.0.1:8080"
WHISPER       = os.path.expanduser("~/whisper.cpp/build/bin/whisper-cli")
WHISPER_MODEL = os.path.expanduser("~/whisper.cpp/models/ggml-tiny.bin")

SAMPLE_RATE       = 16000
CHUNK_DURATION_MS = 30
CHUNK_SIZE        = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)
BYTES_PER_CHUNK   = CHUNK_SIZE * 2

ENERGY_THRESHOLD = 1200

SILENCE_CHUNKS_WAKE  = 25
SILENCE_CHUNKS_QUERY = 40
MAX_QUERY_CHUNKS     = 300

WAKE_WORDS = ["nina", "nena", "ninha", "nyna", "ninaa", "niña"]

RUIDO_CONOCIDO = {
    "[música]", "(música)", "(ruido)", "(música de fundo)",
    "(música de fondo)", "[ruido]", "(risas)", "[aplausos]",
    "(silencio)", "[silencio]", "música", "hola", "(música de fond)",
    "en que puedo annudarse hoy", "en que puedo ayudarte hoy",
}

CONFIRMACIONES = [
    "Dime, señor.",
    "Sí, señor.",
    "Aquí estoy, señor.",
    "A sus ordenes, señor.",
]

# ============ ACUMULADOR DE SESION ============
_turnos_sesion = []
_turnos_lock   = threading.Lock()

# ============ MICROFONO GLOBAL (para escuchar_confirmacion) ============
_mic_global = None

# ============ UTILIDADES ============

def es_ruido(texto):
    t = texto.strip().lower()
    if len(t) < 4:
        return True
    if t in RUIDO_CONOCIDO:
        return True
    if (t.startswith('[') and t.endswith(']')) or \
       (t.startswith('(') and t.endswith(')')):
        return True
    palabras = t.split()
    if len(palabras) > 2 and len(set(palabras)) == 1:
        return True
    return False


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def calcular_energia(chunk):
    count = len(chunk) // 2
    if count == 0:
        return 0.0
    samples = struct.unpack(f"{count}h", chunk)
    return (sum(s * s for s in samples) / count) ** 0.5


def limpiar_texto_tts(texto):
    reemplazos = [
        (r'\+',          ' mas '),
        (r'\*',          ' por '),
        (r'/',           ' entre '),
        (r'=',           ' igual a '),
        (r'%',           ' por ciento '),
        (r' - ',         ' menos '),
        (r'^- ',         'menos '),
        (r'"',           ''),
        (r'\r',          ''),
        (r',',           ' '),
        (r';',           ' '),
        (r':',           ' '),
        (r'[()[\]]',     ''),
        (r'\*\*.*?\*\*', ''),
        (r'_.*?_',       ''),
    ]
    for patron, reemplazo in reemplazos:
        texto = re.sub(patron, reemplazo, texto)
    return ' '.join(texto.split())[:300]


def ajustar_microfono():
    for cmd in [
        ["amixer", "-c", "0", "set", "Mic",     "90%", "unmute"],
        ["amixer", "-c", "0", "set", "Capture", "90%", "cap"],
    ]:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def guardar_wav(frames, archivo):
    with wave.open(archivo, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b''.join(frames))


def transcribir(archivo):
    resultado = subprocess.run(
        [WHISPER, "-m", WHISPER_MODEL, "-f", archivo,
         "-l", "es", "-nt", "-t", "2", "--no-prints"],
        capture_output=True, text=True
    )
    return resultado.stdout.strip().replace('\n', ' ').replace('\r', '')


# ============ TTS + BEEP ============

def hablar(texto):
    texto = limpiar_texto_tts(texto)
    log(f"Nina: {texto}")
    subprocess.run(
        ["pico2wave", "-l", "es-ES", "-w", "/tmp/respuesta.wav", texto],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    subprocess.run(
        ["aplay", "-q", "/tmp/respuesta.wav"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    time.sleep(0.3)


def beep(frecuencia=880, duracion_ms=120, volumen=0.4):
    num_muestras  = int(SAMPLE_RATE * duracion_ms / 1000)
    fade_muestras = int(SAMPLE_RATE * 0.01)
    muestras = []
    for i in range(num_muestras):
        fade = min(i, num_muestras - i, fade_muestras)
        amp  = volumen * min(fade / fade_muestras, 1.0)
        val  = int(amp * 32767 * math.sin(2 * math.pi * frecuencia * i / SAMPLE_RATE))
        muestras.append(struct.pack('<h', val))
    guardar_wav(muestras, "/tmp/beep.wav")
    subprocess.run(["aplay", "-q", "/tmp/beep.wav"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ============ ESCUCHAR CONFIRMACION ============

def escuchar_confirmacion(timeout=30):
    """Abre el microfono hasta timeout segundos esperando respuesta del usuario."""
    if _mic_global is None:
        return None
    log(f"Esperando confirmacion ({timeout}s)...")
    beep(frecuencia=660, duracion_ms=80)
    vad    = webrtcvad.Vad(2)
    frames = []
    silence_count = 0
    grabando      = False
    inicio        = time.time()

    _mic_global.vaciar_buffer()

    while time.time() - inicio < timeout:
        chunk = _mic_global.leer()
        if chunk is None:
            time.sleep(0.005)
            continue

        es_voz  = vad.is_speech(chunk, SAMPLE_RATE)
        energia = calcular_energia(chunk)
        hay_voz = es_voz or energia > ENERGY_THRESHOLD

        frames.append(chunk)

        if hay_voz:
            grabando      = True
            silence_count = 0
        elif grabando:
            silence_count += 1

        if grabando and silence_count > SILENCE_CHUNKS_QUERY:
            break

    if not grabando:
        log("Sin respuesta en la confirmacion.")
        return None

    guardar_wav(frames, "/tmp/confirmacion.wav")
    texto = transcribir("/tmp/confirmacion.wav")
    log(f"Confirmacion escuchada: '{texto}'")
    return texto


# ============ COMANDOS DIRECTOS (sin LLM) ============

def _calcular_expresion(texto):
    """Evalua operaciones simples: X por Y, X entre Y, X mas Y, X menos Y."""
    t = texto.lower()
    patrones = [
        (r'(\d+[\.,]?\d*)\s*(?:por|x|\*)\s*(\d+[\.,]?\d*)',   lambda a, b: a * b, "por"),
        (r'(\d+[\.,]?\d*)\s*(?:entre|dividido|/)\s*(\d+[\.,]?\d*)', lambda a, b: a / b if b != 0 else None, "entre"),
        (r'(\d+[\.,]?\d*)\s*(?:mas|\+)\s*(\d+[\.,]?\d*)',     lambda a, b: a + b, "mas"),
        (r'(\d+[\.,]?\d*)\s*(?:menos|-)\s*(\d+[\.,]?\d*)',    lambda a, b: a - b, "menos"),
    ]
    for patron, op, nombre in patrones:
        m = re.search(patron, t)
        if m:
            a = float(m.group(1).replace(',', '.'))
            b = float(m.group(2).replace(',', '.'))
            resultado = op(a, b)
            if resultado is None:
                return "No se puede dividir entre cero, señor."
            if resultado == int(resultado):
                resultado = int(resultado)
            return f"{a} {nombre} {b} es {resultado}."
    return None


def _obtener_clima(ciudad):
    """Consulta clima de Open-Meteo (sin API key)."""
    try:
        # geocoding
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": ciudad, "count": 1, "language": "es"},
            timeout=5
        ).json()
        if not geo.get("results"):
            return f"No encontré la ciudad {ciudad}."
        r = geo["results"][0]
        lat, lon = r["latitude"], r["longitude"]
        nombre_ciudad = r["name"]
        # clima
        clima = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "current_weather": True,
                "hourly": "relativehumidity_2m",
            },
            timeout=5
        ).json()
        cw   = clima["current_weather"]
        temp = cw["temperature"]
        viento = cw["windspeed"]
        codigos = {
            0: "despejado", 1: "mayormente despejado", 2: "parcialmente nublado",
            3: "nublado", 45: "neblina", 48: "niebla con escarcha",
            51: "llovizna ligera", 53: "llovizna moderada", 55: "llovizna densa",
            61: "lluvia ligera", 63: "lluvia moderada", 65: "lluvia intensa",
            71: "nieve ligera", 73: "nieve moderada", 75: "nieve intensa",
            80: "chubascos ligeros", 81: "chubascos moderados", 82: "chubascos fuertes",
            95: "tormenta eléctrica", 99: "tormenta con granizo",
        }
        desc = codigos.get(cw["weathercode"], "clima variable")
        return f"En {nombre_ciudad}: {temp} grados, {desc}, viento a {viento} kilómetros por hora."
    except Exception as e:
        log(f"Error clima: {e}")
        return "No pude obtener el clima en este momento, señor."


def manejar_comando_directo(pregunta):
    """
    Intercepta comandos que no necesitan LLM.
    Devuelve la respuesta en texto si fue manejado, None si no.
    """
    t = pregunta.lower().strip()

    # ── HORA ──────────────────────────────────────
    if re.search(r"qu[eé]\s+hora\s+(?:es|son)|dime\s+la\s+hora|qu[eé]\s+hora\s+tenemos", t):
        ahora = time.strftime("%H:%M")
        return f"Son las {ahora}, señor."

    # ── FECHA ─────────────────────────────────────
    if re.search(r"qu[eé]\s+d[ií]a\s+(?:es|estamos)|qu[eé]\s+fecha\s+(?:es|tenemos)|d[ií]me\s+la\s+fecha", t):
        from datetime import datetime
        dias   = ["lunes","martes","miércoles","jueves","viernes","sábado","domingo"]
        meses  = ["enero","febrero","marzo","abril","mayo","junio",
                  "julio","agosto","septiembre","octubre","noviembre","diciembre"]
        hoy    = datetime.now()
        dia_s  = dias[hoy.weekday()]
        mes_s  = meses[hoy.month - 1]
        return f"Hoy es {dia_s} {hoy.day} de {mes_s} de {hoy.year}, señor."

    # ── RECORDATORIOS: LISTAR ─────────────────────
    if re.search(r"qu[eé]\s+(recordatorios|avisos)\s+tengo|lista\s+de\s+recordatorios|mis\s+recordatorios", t):
        activos = listar_recordatorios_activos()
        if not activos:
            return "No tiene ningún recordatorio activo, señor."
        textos = [r["texto"] for r in activos[:5]]
        return "Sus recordatorios: " + ". ".join(textos) + "."

    # ── RECORDATORIOS: HOY ────────────────────────
    if re.search(r"qu[eé]\s+tengo\s+hoy|recordatorios\s+de\s+hoy", t):
        hoy_r = obtener_recordatorios_hoy()
        if not hoy_r:
            return "No tiene nada programado para hoy, señor."
        partes = []
        for r in hoy_r:
            if "hora" in r:
                partes.append(f"{r['texto']} a las {r['hora']}")
            else:
                partes.append(r["texto"])
        return "Para hoy: " + ". ".join(partes) + "."

    # ── SIGUIENTE RECORDATORIO ────────────────────
    if re.search(r"qu[eé]\s+sigue\s+(?:ahora|después)|pr[oó]ximo\s+recordatorio|siguiente\s+aviso", t):
        sig = obtener_siguiente_recordatorio()
        if not sig:
            return "No hay ningún próximo recordatorio programado, señor."
        cuando = sig["cuando"].strftime("%H:%M")
        job_id = sig["job_id"].replace("reminder_", "")
        # buscar texto en activos
        activos = listar_recordatorios_activos()
        texto_r = next((r["texto"] for r in activos if str(r["id"]) == job_id), "un recordatorio")
        return f"Lo siguiente es '{texto_r}' a las {cuando}."

    # ── CANCELAR RECORDATORIO POR NOMBRE ─────────
    m = re.search(r"cancela\s+(?:el\s+)?recordatorio\s+(?:de\s+)?(.+)", t)
    if m:
        nombre = m.group(1).strip().rstrip(".,")
        ok = cancelar_recordatorio_por_nombre(nombre)
        if ok:
            return f"Recordatorio de {nombre} cancelado, señor."
        return f"No encontré ningún recordatorio llamado {nombre}, señor."

    # ── PERFIL: VER ───────────────────────────────
    if re.search(r"qu[eé]\s+sabes\s+de\s+m[ií]|mi\s+perfil|qu[eé]\s+datos\s+tienes", t):
        perfil = perfil_como_texto()
        if not perfil:
            return "No tengo ningún dato suyo guardado, señor."
        return perfil.replace("Datos del usuario:\n", "Lo que sé de usted: ").replace("\n", ". ")

    # ── PERFIL: BORRAR ────────────────────────────
    if re.search(r"olvida\s+(?:lo\s+que\s+sabes\s+de\s+m[ií]|mis\s+datos|mi\s+perfil)|borra\s+(?:mi\s+)?perfil", t):
        borrar_perfil()
        return "Perfil borrado, señor. Empezamos de cero."

    # ── APAGADO ───────────────────────────────────
    if re.search(r"^(ap[áa]gate|cierra|salir|apaga|hasta\s+luego|adi[oó]s)$", t):
        hablar("Hasta luego, señor.")
        cerrar_sesion_y_guardar()
        sys.exit(0)

    # ── CALCULADORA ──────────────────────────────
    if re.search(r"cu[áa]nto\s+es|cu[áa]nto\s+da|calcula|cuanto|cuánto", t):
        resultado = _calcular_expresion(t)
        if resultado:
            return resultado

    # ── CLIMA ─────────────────────────────────────
    if re.search(r"qu[eé]\s+tiempo\s+hace|c[oó]mo\s+est[aá]\s+el\s+tiempo|clima\s+(?:en|de)|temperatura\s+(?:en|de)", t):
        m = re.search(r"(?:clima|tiempo|temperatura)\s+(?:en|de)\s+(.+)", t)
        if m:
            ciudad = m.group(1).strip().rstrip(".,?")
        else:
            from memoria import obtener_dato
            ciudad = obtener_dato("ciudad") or "Bogotá"
        return _obtener_clima(ciudad)

    return None  # no fue comando directo


# ============ SYSTEM PROMPT CON MEMORIA ============

def construir_system_prompt():
    base = (
        "Eres Nina, una asistente personal. "
        "Tu personalidad es sarcastica, irreverente y con humor negro retorcido. "
        "Usas groserías con naturalidad cuando la situacion lo pide, no te las guardas. "
        "Respondes SIEMPRE en español, maximo 2 oraciones cortas y directas. "
        "No uses listas, asteriscos ni Markdown. "
        "Eres inteligente pero no tienes paciencia para preguntas estupidas."
    )
    perfil  = perfil_como_texto()
    recient = contexto_reciente_texto(n=3)
    extras  = "\n\n".join(filter(None, [perfil, recient]))
    return base + ("\n\n" + extras if extras else "")


# ============ LLM ============

def consultar_qwen(pregunta):
    payload = {
        "model": "qwen",
        "messages": [
            {"role": "system", "content": construir_system_prompt()},
            {"role": "user",   "content": pregunta},
        ],
        "max_tokens": 120,
        "temperature": 0.6,
        "top_p": 0.9,
    }
    try:
        resp = requests.post(
            f"{URL}/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=40,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        log(f"Error Qwen: {e}")
        return None


def iniciar_servidor():
    try:
        if requests.get(f"{URL}/health", timeout=2).status_code == 200:
            log("Servidor Qwen ya activo.")
            return True
    except Exception:
        pass

    log("Iniciando servidor Qwen 1.5B...")
    subprocess.Popen(
        [
            "nice", "-n", "5", "llama-server",
            "-m", MODELO,
            "--host", "127.0.0.1", "--port", "8080",
            "-n", "128",
            "--ctx-size", "768",
            "-b", "16",
            "--threads", "3",
            "--mlock",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    for i in range(45):
        time.sleep(1)
        try:
            if requests.get(f"{URL}/health", timeout=2).status_code == 200:
                log("Qwen 1.5B listo.")
                return True
        except Exception:
            pass
        if i % 5 == 4:
            log(f"  ...esperando servidor ({i+1}s)")

    log("Error: no se pudo iniciar el servidor Qwen.")
    return False


# ============ MICROFONO ============

class Microfono:
    def __init__(self):
        self.proceso = None
        self._iniciar()

    def _iniciar(self):
        ajustar_microfono()
        self.proceso = subprocess.Popen(
            [
                "arecord", "-D", "default",
                "-r", str(SAMPLE_RATE),
                "-c", "1",
                "-f", "S16_LE",
                "--buffer-size", str(BYTES_PER_CHUNK * 4),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.3)

    def leer(self):
        data = self.proceso.stdout.read(BYTES_PER_CHUNK)
        return data if len(data) == BYTES_PER_CHUNK else None

    def vaciar_buffer(self):
        while True:
            r, _, _ = select.select([self.proceso.stdout], [], [], 0)
            if not r:
                break
            self.proceso.stdout.read(BYTES_PER_CHUNK)

    def cerrar(self):
        if self.proceso:
            self.proceso.terminate()
            self.proceso.wait()


# ============ DETECCION DE WAKE WORD ============

def detectar_wake_word(mic):
    vad = webrtcvad.Vad(3)
    log("Escuchando 'Nina'...")

    while True:
        ring_buffer   = []
        triggered     = False
        voiced_frames = []
        silence_count = 0

        while True:
            chunk = mic.leer()
            if chunk is None:
                time.sleep(0.005)
                continue

            es_voz    = vad.is_speech(chunk, SAMPLE_RATE)
            energia   = calcular_energia(chunk)
            hay_audio = es_voz or energia > ENERGY_THRESHOLD

            if not triggered:
                ring_buffer.append((chunk, es_voz))
                if len(ring_buffer) > 50:
                    ring_buffer.pop(0)

                voces = sum(1 for _, v in ring_buffer if v)
                if voces > 0.4 * len(ring_buffer) or energia > ENERGY_THRESHOLD * 2:
                    triggered     = True
                    voiced_frames = [c for c, _ in ring_buffer]
                    ring_buffer   = []
                    log("Voz detectada, analizando...")
            else:
                voiced_frames.append(chunk)
                silence_count = 0 if hay_audio else silence_count + 1

                es_fin = (
                    silence_count > SILENCE_CHUNKS_WAKE
                    and len(voiced_frames) > 10
                ) or len(voiced_frames) > 100

                if es_fin:
                    guardar_wav(voiced_frames, "/tmp/wake_check.wav")
                    texto = transcribir("/tmp/wake_check.wav").lower()
                    log(f"Escuchado: '{texto}'")

                    if es_ruido(texto):
                        log("Ruido descartado, sigo escuchando...")
                        break

                    if any(w in texto for w in WAKE_WORDS):
                        return True

                    log("No era para mi, sigo escuchando...")
                    break


# ============ GRABACION DINAMICA DE PREGUNTA ============

def grabar_pregunta(mic):
    beep()
    log("Grabando pregunta (VAD dinamico)...")
    vad           = webrtcvad.Vad(2)
    frames        = []
    silence_count = 0
    grabando_voz  = False

    time.sleep(0.15)
    mic.vaciar_buffer()

    while True:
        chunk = mic.leer()
        if chunk is None:
            time.sleep(0.005)
            continue

        es_voz  = vad.is_speech(chunk, SAMPLE_RATE)
        energia = calcular_energia(chunk)
        hay_voz = es_voz or energia > ENERGY_THRESHOLD

        frames.append(chunk)

        if hay_voz:
            grabando_voz  = True
            silence_count = 0
        elif grabando_voz:
            silence_count += 1

        if grabando_voz and silence_count > SILENCE_CHUNKS_QUERY:
            log(f"Pregunta lista ({len(frames) * CHUNK_DURATION_MS / 1000:.1f}s)")
            break

        if len(frames) >= MAX_QUERY_CHUNKS:
            log("Limite maximo de grabacion alcanzado.")
            break

    guardar_wav(frames, "/tmp/pregunta.wav")
    return transcribir("/tmp/pregunta.wav")


# ============ GESTION DE RECORDATORIOS ============

def _parsear_recordatorio_via_llm(pregunta):
    payload = {
        "model": "qwen",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Eres un parser de recordatorios. "
                    "Devuelve SOLO un objeto JSON valido, sin Markdown ni texto extra, "
                    "con estas keys: texto (str), trigger_type (date|cron|interval), "
                    "trigger_data (dict con parametros APScheduler), repeat (bool)."
                ),
            },
            {"role": "user", "content": pregunta},
        ],
        "max_tokens": 150,
        "temperature": 0.1,
    }
    try:
        resp = requests.post(
            f"{URL}/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=40,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        raw = re.sub(r"```(?:json)?|```", "", raw).strip()
        return json.loads(raw)
    except Exception as e:
        log(f"Error parseando recordatorio via LLM: {e}")
        return None


def manejar_recordatorio(pregunta):
    if not detectar_intencion_recordatorio(pregunta):
        return False

    con_conf = detectar_con_confirmacion(pregunta)
    datos    = parsear_recordatorio_simple(pregunta)

    if not datos:
        datos = _parsear_recordatorio_via_llm(pregunta)

    if datos:
        # si parsear_recordatorio_simple ya puso con_confirmacion, respetarlo
        # si vino del LLM, inyectarlo
        if "con_confirmacion" not in datos:
            datos["con_confirmacion"] = con_conf

        try:
            rid = agregar_recordatorio(
                datos["texto"],
                datos["trigger_type"],
                datos["trigger_data"],
                datos.get("repeat", False),
                datos.get("con_confirmacion", False),
            )
            tipo_msg = {
                "date":     "para la hora indicada",
                "cron":     "de forma recurrente",
                "interval": "cada {} {}s".format(
                    list(datos["trigger_data"].values())[0],
                    "hora" if "hours" in datos["trigger_data"] else "minuto",
                ),
            }.get(datos["trigger_type"], "")
            conf_msg = " Con confirmación." if datos.get("con_confirmacion") else ""
            hablar(f"Listo, señor. Recordatorio agendado {tipo_msg}.{conf_msg}")
            log(f"Recordatorio #{rid} creado: {datos}")
        except Exception as e:
            log(f"Error agendando recordatorio: {e}")
            hablar("Hubo un problema agendando el recordatorio, señor.")
    else:
        hablar("No entendí bien el recordatorio, señor. Dígame hora y qué debo recordarle.")

    return True


# ============ CIERRE DE SESION ============

def cerrar_sesion_y_guardar():
    global _turnos_sesion
    with _turnos_lock:
        if len(_turnos_sesion) < 2:
            _turnos_sesion = []
            return
        turnos_copia   = list(_turnos_sesion)
        _turnos_sesion = []

    log("Guardando resumen de sesion...")
    try:
        summary = resumir_con_llm(turnos_copia)
        guardar_conversacion(summary, turnos_copia)
        log(f"Resumen guardado: {summary}")
    except Exception as e:
        log(f"Error guardando sesion: {e}")


# ============ BUCLE PRINCIPAL ============

def main():
    global _mic_global

    init_db()

    if not iniciar_servidor():
        sys.exit(1)

    mic = None
    try:
        mic          = Microfono()
        _mic_global  = mic

        # init_scheduler recibe hablar y escuchar_confirmacion
        init_scheduler(hablar, escuchar_confirmacion)

        hablar("Hola. Soy Nina, tu asistente. Llámame cuando me necesites.")

        while True:
            if detectar_wake_word(mic):
                hablar(random.choice(CONFIRMACIONES))
                time.sleep(0.8)
                mic.vaciar_buffer()

                pregunta = grabar_pregunta(mic)
                log(f"Usuario: {pregunta}")

                if not pregunta or len(pregunta.strip()) < 3:
                    hablar("No te escuché bien, señor. Intente de nuevo.")
                    time.sleep(0.8)
                    mic.vaciar_buffer()
                    continue

                extraer_y_guardar_perfil(pregunta)

                # ── 1. COMANDOS DIRECTOS (sin LLM) ──────────────
                respuesta_directa = manejar_comando_directo(pregunta)
                if respuesta_directa:
                    hablar(respuesta_directa)
                    time.sleep(0.8)
                    mic.vaciar_buffer()
                    continue

                # ── 2. RECORDATORIOS ─────────────────────────────
                if manejar_recordatorio(pregunta):
                    time.sleep(0.8)
                    mic.vaciar_buffer()
                    continue

                # ── 3. LLM ───────────────────────────────────────
                log("Pensando...")
                respuesta = consultar_qwen(pregunta)

                if respuesta:
                    hablar(respuesta)
                    with _turnos_lock:
                        _turnos_sesion.append({"role": "user",      "content": pregunta})
                        _turnos_sesion.append({"role": "assistant", "content": respuesta})
                        guardar_ahora = len(_turnos_sesion) >= 10

                    if guardar_ahora:
                        threading.Thread(
                            target=cerrar_sesion_y_guardar, daemon=True
                        ).start()
                else:
                    hablar("Lo siento, señor. No pude procesar eso en este momento.")

                time.sleep(0.8)
                mic.vaciar_buffer()

    except KeyboardInterrupt:
        log("Deteniendo asistente...")
        cerrar_sesion_y_guardar()
        hablar("Hasta luego, señor.")
    finally:
        if mic:
            mic.cerrar()


if __name__ == "__main__":
    main()
FINARCHIVO

chmod +x ~/asistente_voz.py
echo "Listo."
