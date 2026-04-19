cat > asistente_voz.py << 'EOF'
#!/usr/bin/env python3
import os
import sys
import json
import wave
import time
import subprocess
import requests
import re
from vosk import Model, KaldiRecognizer

# ============ CONFIGURACION PARA RASPBERRY PI 5 4GB RAM ============
# MODELO DE IA (Qwen) SIEMPRE ENCENDIDO como estaba antes
MODELO_VOSK = os.path.expanduser("~/vosk-model/model")
PIPER_BIN = os.path.expanduser("~/piper/piper/piper")
PIPER_VOZ = os.path.expanduser("~/piper/voices/es_ES-carlfm-x_low.onnx")
PIPER_CONFIG = os.path.expanduser("~/piper/voices/es_ES-carlfm-x_low.onnx.json")
QWEN_URL = "http://127.0.0.1:8080/v1/chat/completions"

LLAMA_SERVER_PATHS = [
    "llama-server",
    os.path.expanduser("~/llama.cpp/build/bin/llama-server"),
    os.path.expanduser("~/llama.cpp/llama-server"),
    "/usr/local/bin/llama-server",
    "/usr/bin/llama-server"
]

DISPOSITIVOS_MIC = ["hw:0,0", "plughw:0,0", "default"]
WAKE_WORDS = ["hola víctor", "oye víctor", "ola víctor", "ole víctor", "hola victor", "oye victor", "ole victor"]

SAMPLE_RATE = 16000
MAX_TTS_CHARS = 180
MAX_TOKENS_QWEN = 60

# Variables globales
llama_proc = None
ultimo_comando = ""
tiempo_ultimo = 0

# ============ FUNCIONES ============
def encontrar_llama_server():
    for ruta in LLAMA_SERVER_PATHS:
        if os.path.isfile(ruta) and os.access(ruta, os.X_OK):
            print("Servidor llama encontrado: " + ruta)
            return ruta
        try:
            result = subprocess.run(["which", ruta], capture_output=True, text=True)
            if result.returncode == 0 and result.stdout.strip():
                ruta_real = result.stdout.strip()
                if os.path.exists(ruta_real):
                    print("Servidor llama encontrado: " + ruta_real)
                    return ruta_real
        except:
            pass
    return None

def limpiar_procesos():
    subprocess.run(["pkill", "-f", "piper.*--model"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def sanitizar_para_piper(texto):
    if not texto:
        return ""
    texto = texto.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    texto = texto.replace('"', '').replace("'", "").replace('\\', '')
    texto = texto.replace('`', '').replace('|', '').replace('$', '')
    texto = ''.join(c for c in texto if c.isprintable() or c.isspace())
    texto = ' '.join(texto.split())
    if len(texto) > MAX_TTS_CHARS:
        texto = texto[:MAX_TTS_CHARS].rsplit(' ', 1)[0] + "."
    return texto.strip()

def hablar(texto):
    texto_limpio = sanitizar_para_piper(texto)
    if not texto_limpio:
        print("Texto vacío tras limpiar, omitiendo TTS")
        return
    print("HABLA: " + texto_limpio)
    try:
        with open("/tmp/piper_input.txt", "w", encoding="utf-8") as f:
            f.write(texto_limpio)
        proc = subprocess.run(
            [PIPER_BIN, "--model", PIPER_VOZ, "--config", PIPER_CONFIG,
             "--output_file", "/tmp/resp.wav"],
            stdin=open("/tmp/piper_input.txt", "rb"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=10
        )
        if os.path.exists("/tmp/piper_input.txt"):
            os.remove("/tmp/piper_input.txt")
        if proc.returncode != 0:
            err = proc.stderr.decode().strip()[:150] if proc.stderr else "desconocido"
            print("Error de Piper: " + err)
            limpiar_procesos()
            return
        if os.path.exists("/tmp/resp.wav") and os.path.getsize("/tmp/resp.wav") > 1000:
            subprocess.run(["aplay", "/tmp/resp.wav"],
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL,
                           timeout=10)
            os.remove("/tmp/resp.wav")
        else:
            print("WAV no generado o vacío")
    except subprocess.TimeoutExpired:
        print("Piper tardó demasiado, cancelando")
        limpiar_procesos()
    except Exception as e:
        print("Error TTS: " + str(e))
        limpiar_procesos()

def detectar_microfono():
    for disp in DISPOSITIVOS_MIC:
        resultado = subprocess.run([
            "arecord", "-D", disp, "-f", "S16_LE", "-r", str(SAMPLE_RATE),
            "-c", "1", "-d", "1", "/tmp/test_mic.wav"
        ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if resultado.returncode == 0 and os.path.exists("/tmp/test_mic.wav"):
            tamano = os.path.getsize("/tmp/test_mic.wav")
            os.remove("/tmp/test_mic.wav")
            if tamano > 1000:
                print("Micrófono detectado: " + disp)
                return disp
    return None

def grabar_audio(duracion, archivo, dispositivo):
    resultado = subprocess.run([
        "arecord", "-D", dispositivo, "-f", "S16_LE", "-r", str(SAMPLE_RATE),
        "-c", "1", "-d", str(duracion), archivo
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if resultado.returncode != 0:
        return None
    if not os.path.exists(archivo) or os.path.getsize(archivo) < 2000:
        return None
    return archivo

def limpiar_audio(entrada, salida):
    subprocess.run([
        "sox", entrada, "-r", str(SAMPLE_RATE), "-c", "1", "-b", "16", salida,
        "gain", "-n", "-3",
        "silence", "1", "0.3", "1%",
        "1", "0.5", "1%"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return salida if os.path.exists(salida) else entrada

def transcribir(ruta_wav):
    wf = wave.open(ruta_wav, "rb")
    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        rec.AcceptWaveform(data)
    wf.close()
    resultado = json.loads(rec.FinalResult())
    return resultado.get("text", "").strip()

def extraer_comando(texto):
    if not texto:
        return None
    texto_lower = texto.lower().strip()
    for wake in WAKE_WORDS:
        if wake in texto_lower:
            comando = texto_lower.split(wake, 1)[-1].strip(" ,.;:-¿?¡!'")
            return comando if comando else None
    return None

def obtener_temperatura():
    try:
        resultado = subprocess.run(["vcgencmd", "measure_temp"],
                                   capture_output=True, text=True, timeout=2)
        match = re.search(r'temp=([\d.]+)', resultado.stdout)
        if match:
            return "Mi temperatura es " + match.group(1) + " grados"
        return "No pude leer la temperatura"
    except Exception:
        return "Error al leer temperatura"

def es_pregunta_temperatura(texto):
    patrones = [r"temperatura", r"calor", r"grados", r"cu[aá]nto.*calienta",
                r"est[aá]s caliente", r"qu[eé].*temp", r"a cu[aá]nto.*grados"]
    return any(re.search(p, texto.lower()) for p in patrones)

def procesar_comando_local(comando):
    cmd_lower = comando.lower().strip()
    if cmd_lower in ["adios", "hasta luego", "chao", "salir"]:
        hablar("Hasta luego.")
        sys.exit(0)
    if any(x in cmd_lower for x in ["gracias", "thank you", "gracias ron"]):
        hablar("De nada, para eso estoy.")
        return True
    if es_pregunta_temperatura(comando):
        temp = obtener_temperatura()
        hablar(temp)
        return True
    return False

# ================== CONTROL DEL SERVIDOR QWEN (SIEMPRE ENCENDIDO) ==================
def servidor_activo():
    try:
        respuesta = requests.get("http://127.0.0.1:8080/health", timeout=2)
        return respuesta.status_code == 200
    except:
        return False

def iniciar_servidor(llama_bin):
    global llama_proc
    print("Iniciando servidor Qwen (siempre encendido)...")
    log_file = open("/tmp/llama_server.log", "w")
    proc = subprocess.Popen([
        llama_bin,
        "-m", os.path.expanduser("~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        "--host", "127.0.0.1",
        "--port", "8080",
        "-n", "512",
        "--ctx-size", "2048",
        "-b", "32",
        "--threads", "4",
        "--no-mmap",
        "--mlock"
    ], stdout=log_file, stderr=subprocess.STDOUT)
    llama_proc = proc
    print("PID servidor: " + str(proc.pid))
    for i in range(25):
        time.sleep(1)
        if servidor_activo():
            print("✅ Servidor Qwen listo y siempre encendido.")
            return True
        if proc.poll() is not None:
            print("Servidor murió al iniciar.")
            break
    log_file.flush()
    if os.path.exists("/tmp/llama_server.log"):
        print("Últimas líneas del log:")
        with open("/tmp/llama_server.log", "r") as f:
            for linea in f.readlines()[-15:]:
                print(" " + linea.strip())
    return False

def consultar_qwen(texto, llama_bin):
    # Ya está siempre encendido, solo consultamos
    try:
        response = requests.post(
            QWEN_URL,
            headers={"Content-Type": "application/json"},
            json={
                "model": "qwen",
                "messages": [
                    {"role": "system", "content": "Eres un asistente inmortal sarcástico, útil y muy conciso. Te llamas Víctor."},
                    {"role": "user", "content": texto[:200]}
                ],
                "max_tokens": MAX_TOKENS_QWEN,
                "temperature": 0.7
            },
            timeout=15
        )
        return response.json()['choices'][0]['message']['content']
    except requests.Timeout:
        return "Estoy tardando demasiado."
    except Exception as e:
        print("Error Qwen: " + str(e))
        return "Lo siento, tuve un problema."

# ============ BUCLE PRINCIPAL ============
def main():
    global model, ultimo_comando, tiempo_ultimo

    llama_bin = encontrar_llama_server()
    if not llama_bin:
        print("llama-server no encontrado.")
        sys.exit(1)

    if not os.path.exists(MODELO_VOSK):
        print("Modelo Vosk no encontrado")
        sys.exit(1)

    print("Cargando Vosk...")
    model = Model(MODELO_VOSK)

    mic = detectar_microfono()
    if not mic:
        print("Micrófono no detectado")
        sys.exit(1)

    # === INICIAMOS EL SERVIDOR QWEN UNA SOLA VEZ Y LO DEJAMOS SIEMPRE ENCENDIDO ===
    if not servidor_activo():
        if not iniciar_servidor(llama_bin):
            print("No se pudo iniciar el servidor Qwen.")
            sys.exit(1)

    print("Víctor listo (Pi 5 4GB - Qwen siempre encendido).")
    hablar("Hola, soy Víctor. Dime hola víctor cuando me necesites.")

    try:
        while True:
            time.sleep(0.1)
            print("Escuchando wake-word...")
            archivo = grabar_audio(4, "/tmp/wake.wav", mic)
            if not archivo:
                continue

            limpio = limpiar_audio(archivo, "/tmp/wake_clean.wav")
            texto = transcribir(limpio)
            for f in [archivo, limpio]:
                if f != archivo and os.path.exists(f):
                    os.remove(f)

            if not texto:
                continue

            print("Escuchado: '" + texto + "'")

            if any(wake in texto.lower() for wake in WAKE_WORDS):
                comando = extraer_comando(texto)
                if comando:
                    ahora = time.time()
                    if comando == ultimo_comando and (ahora - tiempo_ultimo) < 3:
                        print(" (ignorado por repetición)")
                        continue
                    ultimo_comando = comando
                    tiempo_ultimo = ahora
                    print("Comando directo: '" + comando + "'")
                    procesar_comando(comando, llama_bin)
                else:
                    print("Sí, dime...")
                    hablar("Dime")
                    archivo_cmd = grabar_audio(5, "/tmp/cmd.wav", mic)
                    if not archivo_cmd:
                        hablar("No te escuché.")
                        continue
                    limpio_cmd = limpiar_audio(archivo_cmd, "/tmp/cmd_clean.wav")
                    comando = transcribir(limpio_cmd)
                    for f in [archivo_cmd, limpio_cmd]:
                        if f != archivo_cmd and os.path.exists(f):
                            os.remove(f)
                    if comando:
                        print("Comando: '" + comando + "'")
                        procesar_comando(comando, llama_bin)
                    else:
                        hablar("No entendí. Intenta de nuevo.")
    except KeyboardInterrupt:
        print("Adiós")
        hablar("Hasta luego.")
    except Exception as e:
        print("Error crítico: " + str(e))
    finally:
        # Solo al cerrar el programa matamos el servidor
        if llama_proc and llama_proc.poll() is None:
            llama_proc.terminate()

def procesar_comando(comando, llama_bin):
    if procesar_comando_local(comando):
        return

    print("Pensando...")
    respuesta = consultar_qwen(comando, llama_bin)
    print("RESP: " + respuesta)
    hablar(respuesta)

if __name__ == "__main__":
    main()
EOF

chmod +x asistente_voz.py && python3 asistente_voz.py
