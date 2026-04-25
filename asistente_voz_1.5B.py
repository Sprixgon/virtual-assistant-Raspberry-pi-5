cat > ~/asistente_voz.py << 'EOF'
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

# ============ AUTO-ACTIVAR VENV SI EXISTE ============
VENV_PATH = os.path.expanduser("~/asistente_env")
if os.path.exists(VENV_PATH):
    venv_python = os.path.join(VENV_PATH, "bin", "python")
    if sys.executable != venv_python:
        os.execv(venv_python, [venv_python] + sys.argv)

import webrtcvad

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

SYSTEM_PROMPT = (
    "Eres Nina, una asistente personal."
    "Tu personalidad es sarcástica, irreverente y con humor negro retorcido. "
    "Usas groserías con naturalidad cuando la situación lo pide, no te las guardas. "
    "Respondes SIEMPRE en español, máximo 2 oraciones cortas y directas. "
    "No uses listas, asteriscos ni Markdown. "
    "Eres inteligente pero no tienes paciencia para preguntas estúpidas."
)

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
    """Tono de confirmacion generado por sintesis directa, sin dependencias."""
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


# ============ LLM ============

def consultar_qwen(pregunta):
    payload = {
        "model": "qwen",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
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
                    silence_count > SILENCE_CHUNKS_WAKE and len(voiced_frames) > 10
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

                    log("No era para mí, sigo escuchando...")
                    break


# ============ GRABACION DINAMICA DE PREGUNTA ============

def grabar_pregunta(mic):
    beep()
    log("Grabando pregunta (VAD dinámico)...")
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
            log("Límite máximo de grabación alcanzado.")
            break

    guardar_wav(frames, "/tmp/pregunta.wav")
    return transcribir("/tmp/pregunta.wav")


# ============ BUCLE PRINCIPAL ============

def main():
    if not iniciar_servidor():
        sys.exit(1)

    mic = Microfono()
    hablar("Hola. Soy Nina, tu asistente. Llámame cuando me necesites.")

    try:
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

                log("Pensando...")
                respuesta = consultar_qwen(pregunta)

                if respuesta:
                    hablar(respuesta)
                else:
                    hablar("Lo siento, señor. No pude procesar eso en este momento.")

                time.sleep(0.8)
                mic.vaciar_buffer()

    except KeyboardInterrupt:
        log("Deteniendo asistente...")
        hablar("Hasta luego, señor.")
    finally:
        mic.cerrar()


if __name__ == "__main__":
    main()
EOF

chmod +x ~/asistente_voz.py
