cat > ~/asistente_voz.py << 'PYEOF'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import wave
import struct
import subprocess
import requests

# ============ AUTO-ACTIVAR VENV SI EXISTE ============
VENV_PATH = os.path.expanduser("~/asistente_env")
if os.path.exists(VENV_PATH):
    venv_python = os.path.join(VENV_PATH, "bin", "python")
    if sys.executable != venv_python:
        os.execv(venv_python, [venv_python] + sys.argv)

import webrtcvad

# ============ CONFIGURACION ============
MODELO = os.path.expanduser("~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
VOZ = os.path.expanduser("~/piper/voices/es_ES-carlfm-x_low.onnx")
CONFIG = os.path.expanduser("~/piper/voices/es_ES-carlfm-x_low.onnx.json")
URL = "http://127.0.0.1:8080"
WHISPER = os.path.expanduser("~/whisper.cpp/build/bin/whisper-cli")
WHISPER_MODEL = os.path.expanduser("~/whisper.cpp/models/ggml-tiny.bin")

SAMPLE_RATE = 16000
CHUNK_DURATION_MS = 30
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)
BYTES_PER_CHUNK = CHUNK_SIZE * 2

ENERGY_THRESHOLD = 500
SILENCE_CHUNKS = 25

# Wake words para "Ades" y variaciones foneticas
WAKE_WORDS = ["ades", "ahdes", "hades", "ades", "a des", "adés"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ajustar_microfono():
    subprocess.run(["amixer", "-c", "0", "set", "Mic", "100%", "unmute"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["amixer", "-c", "0", "set", "Capture", "100%", "cap"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def calcular_energia(chunk):
    count = len(chunk) // 2
    if count == 0:
        return 0
    fmt = "%dh" % count
    samples = struct.unpack(fmt, chunk)
    sum_squares = sum((s * s) for s in samples)
    return (sum_squares / count) ** 0.5


def hablar(texto):
    texto = texto.replace('"', '').replace('\r', '')[:300]
    log(f"Asistente: {texto}")
    
    with open("/tmp/piper_input.txt", "w") as f:
        f.write(texto)
    
    with open("/tmp/piper_input.txt", "r") as stdin:
        subprocess.run(
            [os.path.expanduser("~/piper/piper/piper"),
             "--model", VOZ, "--config", CONFIG, "--output_file", "/tmp/respuesta.wav"],
            stdin=stdin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    
    subprocess.run(["aplay", "/tmp/respuesta.wav"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    # Esperar a que termine de hablar + delay adicional
    # aplay tipicamente dura ~1-2 segundos para frases cortas
    time.sleep(0.5)


def guardar_wav(frames, archivo):
    with wave.open(archivo, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b''.join(frames))


def transcribir(archivo):
    resultado = subprocess.run(
        [WHISPER, "-m", WHISPER_MODEL, "-f", archivo,
         "-l", "es", "-nt", "-t", "1", "--no-prints"],
        capture_output=True, text=True
    )
    return resultado.stdout.strip().replace('\n', ' ').replace('\r', '')


def consultar_qwen(pregunta):
    payload = {
        "model": "qwen",
        "messages": [
            {"role": "system", "content": "Eres un asistente util y muy conciso. Responde en espanol en maximo 2 oraciones cortas."},
            {"role": "user", "content": pregunta}
        ],
        "max_tokens": 100,
        "temperature": 0.5
    }
    try:
        resp = requests.post(f"{URL}/v1/chat/completions",
                           headers={"Content-Type": "application/json"},
                           json=payload, timeout=30)
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        log(f"Error Qwen: {e}")
        return None


def iniciar_servidor():
    try:
        r = requests.get(f"{URL}/health", timeout=2)
        if r.status_code == 200:
            log("Servidor ya corriendo.")
            return True
    except:
        pass
    
    log("Iniciando Qwen...")
    subprocess.Popen([
        "nice", "-n", "5", "llama-server",
        "-m", MODELO, "--host", "127.0.0.1", "--port", "8080",
        "-n", "128", "--ctx-size", "256", "-b", "16",
        "--threads", "2", "--mlock", "--flash-attn", "off"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    for _ in range(30):
        time.sleep(1)
        try:
            if requests.get(f"{URL}/health", timeout=2).status_code == 200:
                log("Qwen listo.")
                return True
        except:
            pass
    log("Error iniciando Qwen.")
    return False


class Microfono:
    def __init__(self):
        self.proceso = None
        self._iniciar()
    
    def _iniciar(self):
        ajustar_microfono()
        self.proceso = subprocess.Popen(
            ["arecord", "-D", "default", "-r", str(SAMPLE_RATE), "-c", "1",
             "-f", "S16_LE", "--buffer-size", str(BYTES_PER_CHUNK)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        time.sleep(0.3)
    
    def leer(self):
        data = self.proceso.stdout.read(BYTES_PER_CHUNK)
        if len(data) < BYTES_PER_CHUNK:
            return None
        return data
    
    def cerrar(self):
        if self.proceso:
            self.proceso.terminate()
            self.proceso.wait()
    
    def vaciar_buffer(self):
        """Vacia el buffer de audio acumulado (util despues de hablar)."""
        import select
        # Leer todo lo que haya en el pipe sin bloquear
        while True:
            import select
            disponible, _, _ = select.select([self.proceso.stdout], [], [], 0)
            if not disponible:
                break
            self.proceso.stdout.read(BYTES_PER_CHUNK)


def detectar_wake_word(microfono):
    vad = webrtcvad.Vad(1)
    
    log("Escuchando 'Hola Ades'...")
    
    while True:
        ring_buffer = []
        triggered = False
        voiced_frames = []
        silence_count = 0
        
        while True:
            chunk = microfono.leer()
            if chunk is None:
                time.sleep(0.01)
                continue
            
            is_speech = vad.is_speech(chunk, SAMPLE_RATE)
            energy = calcular_energia(chunk)
            
            if not triggered:
                ring_buffer.append((chunk, is_speech))
                if len(ring_buffer) > 50:
                    ring_buffer.pop(0)
                
                num_voiced = sum(1 for _, speech in ring_buffer if speech)
                
                if num_voiced > 0.5 * len(ring_buffer) or energy > ENERGY_THRESHOLD * 2:
                    triggered = True
                    voiced_frames.extend([c for c, _ in ring_buffer])
                    ring_buffer = []
                    log("Voz detectada, analizando...")
            else:
                voiced_frames.append(chunk)
                
                if is_speech or energy > ENERGY_THRESHOLD:
                    silence_count = 0
                else:
                    silence_count += 1
                
                if silence_count > SILENCE_CHUNKS and len(voiced_frames) > 10:
                    guardar_wav(voiced_frames, "/tmp/wake_check.wav")
                    texto = transcribir("/tmp/wake_check.wav").lower()
                    log(f"Escuchado: '{texto}'")
                    
                    if any(w in texto for w in WAKE_WORDS):
                        return True
                    
                    log("No era para mi, sigo escuchando...")
                    break
                
                if len(voiced_frames) > 100:
                    guardar_wav(voiced_frames, "/tmp/wake_check.wav")
                    texto = transcribir("/tmp/wake_check.wav").lower()
                    log(f"Escuchado: '{texto}'")
                    
                    if any(w in texto for w in WAKE_WORDS):
                        return True
                    
                    log("No era para mi, sigo escuchando...")
                    break


def grabar_pregunta(microfono, duracion=5):
    """
    Graba la pregunta del usuario.
    Duracion extendida a 5 segundos para dar mas tiempo de respuesta.
    """
    log(f"Grabando pregunta ({duracion} segundos)...")
    frames = []
    for _ in range(int(SAMPLE_RATE / CHUNK_SIZE * duracion)):
        chunk = microfono.leer()
        if chunk:
            frames.append(chunk)
        else:
            time.sleep(0.001)
    guardar_wav(frames, "/tmp/pregunta.wav")


def main():
    if not iniciar_servidor():
        sys.exit(1)
    
    microfono = Microfono()
    hablar("Hola. Soy Ades. Di hola Ades cuando me necesites.")
    
    try:
        while True:
            if detectar_wake_word(microfono):
                # Responder al wake word
                hablar("Dime señor.")
                
                # DELAY CRITICO: Esperar 1 segundo para que termine de hablar
                # y vaciar el buffer del microfono para no grabar su propia voz
                time.sleep(1.0)
                microfono.vaciar_buffer()
                
                # Ahora si grabar la pregunta del usuario
                grabar_pregunta(microfono, duracion=5)
                
                pregunta = transcribir("/tmp/pregunta.wav")
                log(f"Usuario: {pregunta}")
                
                if not pregunta or len(pregunta) < 2:
                    hablar("No te entendi. Intenta de nuevo.")
                    continue
                
                log("Pensando...")
                respuesta = consultar_qwen(pregunta)
                
                if respuesta:
                    hablar(respuesta)
                else:
                    hablar("No pude procesar tu pregunta.")
                    
    except KeyboardInterrupt:
        log("Deteniendo...")
        hablar("Hasta luego.")
    finally:
        microfono.cerrar()


if __name__ == "__main__":
    main()
PYEOF

chmod +x ~/asistente_voz.py
