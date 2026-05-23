#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Asistente Nina — Raspberry Pi 5 (4GB)  v5
# Cambios v5:
#   - Qwen local: se inicia SOLO si no hay internet al arrancar,
#     se levanta automáticamente cuando se pierde la conexión y
#     se apaga cuando la conexión se restablece (ahorro de RAM).
#   - Saludo matutino configurable: hora fija en perfil o primer
#     wake-word del día. Incluye dato histórico + toque Nina.
#   - Comando "¿cuál es tu IP?" / "dime tu dirección IP".

import os, sys, time, wave, struct, random, subprocess
import requests, re, select, math, json, threading
import socket
from typing import Optional

# ============ AUTO-ACTIVAR VENV ============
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
    parsear_recordatorio_nuevo, detectar_con_confirmacion, obtener_dato,
    guardar_dato,
)
import homeassistant as HA

# ============ CONFIGURACION ============
MODELO_LOCAL  = os.path.expanduser("~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
MODELO_BACKUP = os.path.expanduser("~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
URL_LOCAL     = "http://127.0.0.1:8080"

OR_API_KEY = os.environ.get("OR_API_KEY", "")
OR_URL     = "https://openrouter.ai/api/v1/chat/completions"
OR_MODELS = [
    "openrouter/free",
    "meta-llama/llama-3.1-8b-instruct:free",
    "mistralai/mistral-7b-instruct:free",
    "google/gemma-3-4b-it:free",
    "deepseek/deepseek-v4-flash:free",
    "qwen/qwen-2.5-7b-instruct:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
]
_or_model_idx = 0   # índice del modelo activo actualmente
_or_model_lock = threading.Lock()


WHISPER       = os.path.expanduser("~/whisper.cpp/build/bin/whisper-cli")
WHISPER_MODEL = os.path.expanduser("~/whisper.cpp/models/ggml-base.bin")

SAMPLE_RATE       = 16000
CHUNK_DURATION_MS = 30
CHUNK_SIZE        = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)
BYTES_PER_CHUNK   = CHUNK_SIZE * 2
ENERGY_THRESHOLD  = 1200
SILENCE_CHUNKS_WAKE  = 25
SILENCE_CHUNKS_QUERY = 40
MAX_QUERY_CHUNKS     = 300

WAKE_WORDS = ["nina", "nena", "ninha", "nyna", "ninaa"]

RUIDO_CONOCIDO = {
    "[musica]", "(musica)", "(ruido)", "(musica de fundo)",
    "(musica de fondo)", "[ruido]", "(risas)", "[aplausos]",
    "(silencio)", "[silencio]", "musica", "hola", "(musica de fond)",
    "en que puedo annudarse hoy", "en que puedo ayudarte hoy",
}

CONFIRMACIONES = [
    "Dime, señor.", "Si, señor.",
    "Aqui estoy, señor.", "A sus ordenes, señor.",
]

# ============ ESTADO GLOBAL ============
_turnos_sesion    = []
_turnos_lock      = threading.Lock()
_mic_global       = None
_mic_lock         = threading.Lock()
_guardando_sesion = False
_prompt_cache     = {"texto": "", "ts": 0.0}
_PROMPT_CACHE_TTL = 60.0
_beep_cache: dict = {}

# ── Gestión dinámica del servidor local ──────────────────────────────────────
# _servidor_local_activo: True cuando llama-server está corriendo.
# _servidor_local_lock: mutex para _iniciar/_apagar desde distintos hilos.
_servidor_local_activo = False
_servidor_local_lock   = threading.Lock()
_servidor_local_proc   = None   # referencia al Popen del servidor

# ── Saludo matutino ───────────────────────────────────────────────────────────
# Hora configurada como "HH:MM" en el perfil con clave "hora_despertar".
# Si no está configurada, se usa el primer wake-word entre las 05:00 y las 11:59.
_saludo_dado_hoy   = False   # evita repetir el saludo en el mismo día
_saludo_lock       = threading.Lock()

# ============ CARGA DE ENV ============
def _cargar_env():
    global OR_API_KEY
    path = os.path.expanduser("~/.env_nina")
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == "OR_API_KEY":
                    OR_API_KEY = v.strip()

_cargar_env()

# ============ DETECCION DE INTERNET ============
def hay_internet(host="8.8.8.8", timeout=2) -> bool:
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, 53))
        return True
    except Exception:
        return False

# ============ SPACY — RECONOCIMIENTO DE INTENCIONES ============
_nlp = None
_spacy_disponible = False

def _iniciar_spacy():
    global _nlp, _spacy_disponible
    try:
        import spacy
        try:
            _nlp = spacy.load("es_core_news_sm")
            _spacy_disponible = True
            log("spaCy cargado: es_core_news_sm")
        except OSError:
            log("Modelo spaCy no encontrado. Descarga con: python -m spacy download es_core_news_sm")
            _spacy_disponible = False
    except ImportError:
        log("spaCy no instalado. Usando sistema de tags como fallback.")
        _spacy_disponible = False

_INTENCIONES_SPACY = {
    "encender":    ["encender", "prender", "activar", "subir", "iluminar"],
    "apagar":      ["apagar", "desactivar", "bajar", "quitar", "cortar", "parar"],
    "estado":      ["estado", "ver", "mostrar", "saber", "chequear", "revisar"],
    "brillo":      ["brillo", "intensidad", "atenuar", "dimmer"],
    "color":       ["color", "colorear", "cambiar"],
    "escena":      ["escena", "modo", "ambiente"],
    "rutina":      ["rutina", "análisis", "analizar", "patrón", "horario", "costumbre"],
    "recordatorio":["recordatorio", "alarma", "aviso", "evento", "recordar"],
    "crear":       ["crear", "agregar", "añadir", "programar", "nuevo", "poner"],
    "cancelar":    ["cancelar", "borrar", "eliminar", "quitar"],
    "clima":       ["clima", "temperatura", "tiempo", "lluvia", "calor", "frío"],
    "hora":        ["hora", "tiempo", "reloj"],
    "fecha":       ["fecha", "día", "hoy", "semana"],
    "calcular":    ["calcular", "sumar", "restar", "multiplicar", "dividir", "cuánto"],
    "perfil":      ["perfil", "dato", "saber", "guardar", "memoria"],
    "apagarse":    ["adiós", "chao", "salir", "cerrar", "hasta"],
    "ip":          ["ip", "dirección", "red", "address"],
}

def _detectar_intencion_spacy(texto: str) -> set[str]:
    if not _spacy_disponible or _nlp is None:
        return set()
    doc       = _nlp(texto.lower())
    lemmas    = {token.lemma_ for token in doc if not token.is_stop and not token.is_punct}
    entidades = {ent.text.lower() for ent in doc.ents}
    intenciones = set()
    for intencion, palabras_clave in _INTENCIONES_SPACY.items():
        if any(p in lemmas for p in palabras_clave):
            intenciones.add(intencion)
    return intenciones, entidades

def _extraer_dispositivo_spacy(texto: str) -> str:
    if not _spacy_disponible or _nlp is None:
        return ""
    doc = _nlp(texto)
    for ent in doc.ents:
        if ent.label_ in ("MISC", "LOC", "ORG", "PRODUCT"):
            return ent.text.lower()
    sustantivos = [t.text.lower() for t in doc
                   if t.pos_ in ("NOUN", "PROPN") and not t.is_stop]
    return " ".join(sustantivos[:3]) if sustantivos else ""

# ============ UTILIDADES ============

def es_ruido(texto):
    t = texto.strip().lower()
    if len(t) < 4: return True
    if t in RUIDO_CONOCIDO: return True
    if (t.startswith('[') and t.endswith(']')) or (t.startswith('(') and t.endswith(')')): return True
    palabras = t.split()
    if len(palabras) > 2 and len(set(palabras)) == 1: return True
    return False

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def calcular_energia(chunk):
    count = len(chunk) // 2
    if count == 0: return 0.0
    samples = struct.unpack(f"{count}h", chunk)
    return (sum(s*s for s in samples) / count) ** 0.5

def limpiar_texto_tts(texto):
    reemplazos = [
        (r'\+', ' mas '), (r'\*', ' por '), (r'/', ' entre '),
        (r'=', ' igual a '), (r'%', ' por ciento '), (r' - ', ' menos '),
        (r'"', ''), (r'\r', ''), (r',', ' '), (r';', ' '), (r':', ' '),
        (r'[()[\]]', ''), (r'\*\*.*?\*\*', ''), (r'_.*?_', ''),
    ]
    for p, r in reemplazos:
        texto = re.sub(p, r, texto)
    return ' '.join(texto.split())[:300]

def ajustar_microfono():
    for cmd in [
        ["amixer", "-c", "0", "set", "Mic",     "90%", "unmute"],
        ["amixer", "-c", "0", "set", "Capture", "90%", "cap"],
    ]:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def guardar_wav(frames, archivo):
    with wave.open(archivo, 'wb') as wf:
        wf.setnchannels(1); wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE); wf.writeframes(b''.join(frames))

def transcribir(archivo):
    r = subprocess.run(
        [WHISPER, "-m", WHISPER_MODEL, "-f", archivo, "-l", "es", "-nt", "-t", "2", "--no-prints"],
        capture_output=True, text=True
    )
    return r.stdout.strip().replace('\n', ' ').replace('\r', '')

# ============ TTS + BEEP ============

def hablar(texto):
    import signal
    texto = limpiar_texto_tts(texto)
    log(f"Nina: {texto}")
    if _mic_global and _mic_global.proceso:
        _mic_global.proceso.send_signal(signal.SIGSTOP)
    subprocess.run(["pico2wave", "-l", "es-ES", "-w", "/tmp/respuesta.wav", texto],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["aplay", "-q", "/tmp/respuesta.wav"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if _mic_global and _mic_global.proceso:
        _mic_global.proceso.send_signal(signal.SIGCONT)
    time.sleep(0.3)

def _generar_pcm_beep(frecuencia, duracion_ms, volumen):
    key = (frecuencia, duracion_ms)
    if key in _beep_cache: return _beep_cache[key]
    n  = int(SAMPLE_RATE * duracion_ms / 1000)
    fm = int(SAMPLE_RATE * 0.01)
    buf = bytearray(n * 2)
    for i in range(n):
        fade = min(i, n-i, fm)
        amp  = volumen * min(fade/fm, 1.0)
        val  = int(amp * 32767 * math.sin(2*math.pi*frecuencia*i/SAMPLE_RATE))
        struct.pack_into('<h', buf, i*2, val)
    data = bytes(buf)
    _beep_cache[key] = data
    return data

def beep(frecuencia=880, duracion_ms=120, volumen=0.4, veces=1, pausa_ms=120):
    pcm = _generar_pcm_beep(frecuencia, duracion_ms, volumen)
    if veces == 1:
        guardar_wav([pcm], "/tmp/beep.wav")
    else:
        silencio = bytes(int(SAMPLE_RATE * pausa_ms/1000) * 2)
        frames = []
        for i in range(veces):
            frames.append(pcm)
            if i < veces-1: frames.append(silencio)
        guardar_wav(frames, "/tmp/beep.wav")
    subprocess.run(["aplay", "-q", "/tmp/beep.wav"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def aviso(texto, importante=False):
    beep(veces=2 if importante else 1)
    time.sleep(0.5)
    hablar(texto)

# ============ MICROFONO ============

class Microfono:
    def __init__(self):
        self.proceso = None
        self._iniciar()

    def _iniciar(self):
        ajustar_microfono()
        self.proceso = subprocess.Popen(
            ["arecord", "-D", "plughw:Device,0", "-r", str(SAMPLE_RATE),
             "-c", "1", "-f", "S16_LE", "--buffer-size", str(BYTES_PER_CHUNK*4)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        time.sleep(0.3)

    def leer(self):
        data = self.proceso.stdout.read(BYTES_PER_CHUNK)
        return data if len(data) == BYTES_PER_CHUNK else None

    def vaciar_buffer(self):
        while True:
            r, _, _ = select.select([self.proceso.stdout], [], [], 0)
            if not r: break
            self.proceso.stdout.read(BYTES_PER_CHUNK)

    def cerrar(self):
        if self.proceso:
            self.proceso.terminate()
            self.proceso.wait()

# ============ ESCUCHAR CONFIRMACION ============

def escuchar_confirmacion(timeout=30):
    if _mic_global is None: return None
    acquired = _mic_lock.acquire(blocking=False)
    if not acquired:
        log("Microfono ocupado.")
        return None
    try:
        log(f"Esperando respuesta ({timeout}s)...")
        beep(frecuencia=660, duracion_ms=80)
        vad = webrtcvad.Vad(2)
        frames, silence_count, grabando = [], 0, False
        inicio = time.time()
        _mic_global.vaciar_buffer()
        while time.time() - inicio < timeout:
            chunk = _mic_global.leer()
            if chunk is None:
                time.sleep(0.005); continue
            es_voz  = vad.is_speech(chunk, SAMPLE_RATE)
            energia = calcular_energia(chunk)
            hay_voz = es_voz or energia > ENERGY_THRESHOLD
            frames.append(chunk)
            if hay_voz:
                grabando = True; silence_count = 0
            elif grabando:
                silence_count += 1
            if grabando and silence_count > SILENCE_CHUNKS_QUERY:
                break
        if not grabando:
            return None
        guardar_wav(frames, "/tmp/confirmacion.wav")
        texto = transcribir("/tmp/confirmacion.wav")
        log(f"Respuesta: '{texto}'")
        return texto
    finally:
        _mic_lock.release()

# ============ GESTIÓN DINÁMICA DEL SERVIDOR LOCAL ============
#
#  Lógica:
#  - Al arrancar: si hay internet NO se levanta Qwen (ahorra ~500MB RAM).
#  - Un hilo watchdog revisa la conexión cada 60 segundos:
#      • Perdida de internet  → inicia Qwen si no estaba activo.
#      • Recuperación         → mata Qwen para liberar memoria.
#  - consultar_local() siempre verifica _servidor_local_activo antes de llamar.

def _modelo_local_disponible():
    if os.path.exists(MODELO_LOCAL):  return MODELO_LOCAL
    if os.path.exists(MODELO_BACKUP): return MODELO_BACKUP
    return None

def _servidor_respondiendo() -> bool:
    try:
        return requests.get(f"{URL_LOCAL}/health", timeout=2).status_code == 200
    except Exception:
        return False

def _iniciar_servidor_local() -> bool:
    """Levanta llama-server. Devuelve True si quedó operativo."""
    global _servidor_local_activo, _servidor_local_proc
    if _servidor_respondiendo():
        _servidor_local_activo = True
        log("Servidor local ya activo.")
        return True
    modelo = _modelo_local_disponible()
    if not modelo:
        log("ADVERTENCIA: No hay modelo local disponible.")
        return False
    log(f"Iniciando servidor local: {os.path.basename(modelo)}...")
    _servidor_local_proc = subprocess.Popen(
        ["nice", "-n", "5", "llama-server", "-m", modelo,
         "--host", "127.0.0.1", "--port", "8080",
         "-n", "100", "--ctx-size", "512",
         "-b", "16", "--threads", "3", "--mlock"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(30):
        time.sleep(1)
        if _servidor_respondiendo():
            _servidor_local_activo = True
            log("Servidor local listo.")
            return True
    log("Servidor local no respondió en 30 s.")
    return False

def _apagar_servidor_local():
    """Termina llama-server para liberar RAM."""
    global _servidor_local_activo, _servidor_local_proc
    if _servidor_local_proc:
        try:
            _servidor_local_proc.terminate()
            _servidor_local_proc.wait(timeout=5)
        except Exception:
            pass
        _servidor_local_proc = None
    # Por si lo levantó otro proceso (arranque previo)
    subprocess.run(["pkill", "-f", "llama-server"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _servidor_local_activo = False
    log("Servidor local apagado (memoria liberada).")

def _watchdog_conexion():
    """
    Hilo daemon que monitoriza la conexión cada 60 s.
    - Sin internet  → levanta Qwen local.
    - Con internet  → apaga Qwen local si estaba corriendo.
    """
    global _servidor_local_activo
    ultimo_estado = hay_internet()
    while True:
        time.sleep(60)
        estado_actual = hay_internet()
        with _servidor_local_lock:
            if not estado_actual and not _servidor_local_activo:
                # Perdimos internet → necesitamos el modelo local
                log("[Watchdog] Sin internet. Iniciando Qwen local...")
                _iniciar_servidor_local()
                hablar("Señor, perdí la conexión. Cambiando a modo offline.")
            elif estado_actual and _servidor_local_activo:
                # Recuperamos internet → liberamos RAM
                log("[Watchdog] Conexión restablecida. Apagando Qwen local...")
                _apagar_servidor_local()
                hablar("Señor, la conexión se restableció. Volviendo a modo online.")
        ultimo_estado = estado_actual

def iniciar_servidor_local():
    """
    Punto de entrada original (llamado desde main).
    Solo inicia Qwen si NO hay internet al arrancar.
    El watchdog se encarga del resto.
    """
    with _servidor_local_lock:
        if hay_internet():
            log("Internet disponible — Qwen local en espera (no se inicia).")
        else:
            log("Sin internet al arrancar — iniciando Qwen local...")
            _iniciar_servidor_local()
    # Arrancar watchdog independientemente
    threading.Thread(target=_watchdog_conexion, daemon=True, name="watchdog-inet").start()

# ============ RECONOCIMIENTO DE COMANDOS (spaCy + tags) ============

import unicodedata

_SINONIMOS = [
    ("TAG_HORA",      {"hora","horas","tiempo","reloj"}),
    ("TAG_FECHA",     {"fecha","dia","dias","hoy","semana","mes"}),
    ("TAG_CLIMA",     {"clima","temperatura","calor","frio","lluvia","grados",
                       "nublado","sol","soleado","llueve","lloviendo","viento","humedo"}),
    ("TAG_CALC",      {"calcula","calculo","cuanto","cuantos","suma",
                       "resta","multiplica","divide","resultado"}),
    ("TAG_CREAR_REC", {"crear","crea","nuevo","nueva","agregar","agrega",
                       "anadir","anade","programar","programa"}),
    ("TAG_REC_VER",   {"recordatorio","recordatorios","aviso","avisos","alarma",
                       "alarmas","evento","eventos","alerta","alertas","pendiente","pendientes"}),
    ("TAG_HOY",       {"hoy","pendiente","pendientes","programado"}),
    ("TAG_SIGUIENTE", {"siguiente","proximo","proximamente","sigue","despues"}),
    ("TAG_CANCELA",   {"cancela","cancelar","borra","borrar","elimina","eliminar","quita","quitar"}),
    ("TAG_PERFIL",    {"perfil","datos","sabes","sabe","tengo","guardado"}),
    ("TAG_APAGAR",    {"apagate","cierra","salir","adios","chao","hasta","luego","bye"}),
    ("TAG_HA_ON",     {"enciende","encender","prende","prender","activa","activar"}),
    ("TAG_HA_OFF",    {"apaga","apagar","desactiva","desactivar","apagalo","apagala"}),
    ("TAG_HA_ESTADO", {"estado","como","esta","estan","funcionando","encendido","apagado","brillo","potencia"}),
    ("TAG_HA_TODO",   {"todo","todos","todas","general"}),
    ("TAG_HA_LUZ",    {"luz","luces","lampara","lamparas","foco","focos","iluminacion"}),
    ("TAG_HA_ESCENA", {"escena","escenas","modo","ambiente","cine","relax","fiesta"}),
    ("TAG_HA_BRILLO", {"brillo","intensidad","dimmer","atenuar","sube","baja","aumenta","reduce"}),
    ("TAG_HA_COLOR",  {"color","rojo","verde","azul","amarillo","naranja","morado","blanco","calido"}),
    ("TAG_HA_RUTINA", {"rutina","habitual","normalmente","costumbre","patron","horario","analiza","analisis"}),
    ("TAG_HA_LISTA",  {"lista","listar","dispositivos","aparatos"}),
    # ── NUEVO: dirección IP ──────────────────────────────────────────────────
    ("TAG_IP",        {"ip","direccion","red","network","address","raspberry","local"}),
]

_SINO_COMPILED = [(tag, frozenset(p)) for tag, p in _SINONIMOS]

_HA_STOP = frozenset({
    "enciende","apaga","prende","activa","la","el","los","las","de","del",
    "en","al","un","una","estado","como","esta","todo","todos","todas",
    "luz","luces","dispositivo","brillo","por","ciento","color","escena","modo",
})

def _normalizar(texto):
    nfkd = unicodedata.normalize("NFD", texto.lower())
    s = "".join(c for c in nfkd if unicodedata.category(c) != "Mn")
    for ch in "?!.,;:\"'()[]{}": s = s.replace(ch, " ")
    return " ".join(s.split())

def _taggear(texto_norm):
    palabras = set(texto_norm.split())
    tags = set()
    for tag, sino in _SINO_COMPILED:
        if palabras & sino: tags.add(tag)
    return frozenset(tags)

def _taggear_con_spacy(texto: str) -> frozenset:
    t_norm = _normalizar(texto)
    tags   = set(_taggear(t_norm))
    if _spacy_disponible:
        resultado = _detectar_intencion_spacy(texto)
        intenciones = resultado[0] if isinstance(resultado, tuple) else resultado
        mapa = {
            "encender":     "TAG_HA_ON",
            "apagar":       "TAG_HA_OFF",
            "estado":       "TAG_HA_ESTADO",
            "brillo":       "TAG_HA_BRILLO",
            "color":        "TAG_HA_COLOR",
            "escena":       "TAG_HA_ESCENA",
            "rutina":       "TAG_HA_RUTINA",
            "recordatorio": "TAG_REC_VER",
            "crear":        "TAG_CREAR_REC",
            "cancelar":     "TAG_CANCELA",
            "clima":        "TAG_CLIMA",
            "hora":         "TAG_HORA",
            "fecha":        "TAG_FECHA",
            "calcular":     "TAG_CALC",
            "perfil":       "TAG_PERFIL",
            "apagarse":     "TAG_APAGAR",
            "ip":           "TAG_IP",
        }
        for intencion, tag in mapa.items():
            if intencion in intenciones:
                tags.add(tag)
    return frozenset(tags)

def _tiene(tags, *req): return all(t in tags for t in req)
def _tiene_alguno(tags, *ops): return any(t in tags for t in ops)

def _extraer_nombre_dispositivo(texto_norm, texto_original=""):
    if _spacy_disponible and texto_original:
        nombre_spacy = _extraer_dispositivo_spacy(texto_original)
        if nombre_spacy:
            return nombre_spacy
    palabras = [p for p in texto_norm.split() if p not in _HA_STOP]
    return " ".join(palabras)

def _extraer_porcentaje(texto_norm):
    m = re.search(r'(\d+)\s*(?:por\s*ciento|%)', texto_norm)
    return int(m.group(1)) if m else None

def _extraer_color(texto_norm):
    for c in ("rojo","verde","azul","amarillo","naranja","morado","blanco","calido","frio"):
        if c in texto_norm: return c
    return None

# ── Calculadora ──────────────────────────────────────────────────────────────

def _calcular_expresion(texto_norm):
    patrones = [
        (r'(\d+[\.,]?\d*)\s*(?:por|x|multiplicado)\s*(\d+[\.,]?\d*)',   lambda a,b: a*b,          "por"),
        (r'(\d+[\.,]?\d*)\s*(?:entre|dividido|sobre)\s*(\d+[\.,]?\d*)',  lambda a,b: a/b if b else None, "entre"),
        (r'(\d+[\.,]?\d*)\s*(?:mas|sumado)\s*(\d+[\.,]?\d*)',            lambda a,b: a+b,          "mas"),
        (r'(\d+[\.,]?\d*)\s*(?:menos|restado)\s*(\d+[\.,]?\d*)',         lambda a,b: a-b,          "menos"),
        (r'(\d+[\.,]?\d*)\s*%\s*(?:de|del)\s*(\d+[\.,]?\d*)',            lambda a,b: b*a/100,      "porciento de"),
    ]
    for patron, op, nombre in patrones:
        m = re.search(patron, texto_norm)
        if m:
            try:
                a = float(m.group(1).replace(',', '.'))
                b = float(m.group(2).replace(',', '.'))
                r = op(a, b)
                if r is None: return "No se puede dividir entre cero, señor."
                r = int(r) if r == int(r) else round(r, 4)
                return f"{a} {nombre} {b} es {r}."
            except Exception:
                pass
    return None

# ── Clima ────────────────────────────────────────────────────────────────────

_CODIGOS_CLIMA = {
    0:"despejado",1:"mayormente despejado",2:"parcialmente nublado",
    3:"nublado",45:"neblina",51:"llovizna ligera",61:"lluvia ligera",
    63:"lluvia moderada",65:"lluvia intensa",80:"chubascos ligeros",
    81:"chubascos moderados",95:"tormenta electrica",
}

def _obtener_clima_async(ciudad, ref):
    try:
        geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                           params={"name":ciudad,"count":1,"language":"es"}, timeout=4).json()
        if not geo.get("results"):
            ref[0] = f"No encontre la ciudad {ciudad}."; return
        r   = geo["results"][0]
        cw  = requests.get("https://api.open-meteo.com/v1/forecast",
                           params={"latitude":r["latitude"],"longitude":r["longitude"],
                                   "current_weather":True}, timeout=4).json()["current_weather"]
        desc = _CODIGOS_CLIMA.get(cw["weathercode"], "clima variable")
        ref[0] = f"En {r['name']}: {cw['temperature']} grados, {desc}, viento a {cw['windspeed']} km/h."
    except Exception as e:
        log(f"Error clima: {e}"); ref[0] = "No pude obtener el clima, señor."

def _obtener_clima(ciudad):
    ref = [None]
    t = threading.Thread(target=_obtener_clima_async, args=(ciudad, ref), daemon=True)
    t.start(); t.join(timeout=9)
    return ref[0] or "No pude obtener el clima, señor."

def _ciudad_desde_texto(texto_norm):
    m = re.search(r'(?:clima|tiempo|temperatura|calor|frio|grados)\s+(?:en|de)\s+(\w+(?:\s+\w+)?)', texto_norm)
    if m: return m.group(1).strip()
    return obtener_dato("ciudad") or "Villavicencio"

# ── Dirección IP local ────────────────────────────────────────────────────────

def _obtener_ip_local() -> str:
    """
    Devuelve la IP de la Raspberry Pi en la red local.
    Usa un socket UDP sin enviar datos para descubrir la interfaz activa.
    Fallback a hostname si falla.
    """
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        pass
    # Fallback: hostname
    try:
        return socket.gethostbyname(socket.gethostname())
    except Exception:
        return "No pude determinar la IP, señor."

# ── Handlers ─────────────────────────────────────────────────────────────────

def _cmd_hora(t, tags, orig=""): return f"Son las {time.strftime('%H:%M')}, señor."

def _cmd_fecha(t, tags, orig=""):
    from datetime import datetime as _dt
    dias  = ["lunes","martes","miercoles","jueves","viernes","sabado","domingo"]
    meses = ["enero","febrero","marzo","abril","mayo","junio",
             "julio","agosto","septiembre","octubre","noviembre","diciembre"]
    hoy = _dt.now()
    return f"Hoy es {dias[hoy.weekday()]} {hoy.day} de {meses[hoy.month-1]} de {hoy.year}, señor."

def _cmd_ip(t, tags, orig=""):
    ip = _obtener_ip_local()
    return f"Mi dirección IP en la red local es {ip}, señor."

def _cmd_rec_listar(t, tags, orig=""):
    activos = listar_recordatorios_activos()
    if not activos: return "No tiene ningun recordatorio activo, señor."
    return "Sus recordatorios: " + ". ".join(r["texto"] for r in activos[:5]) + "."

def _cmd_rec_hoy(t, tags, orig=""):
    hoy_r = obtener_recordatorios_hoy()
    if not hoy_r: return "No tiene nada programado para hoy, señor."
    partes = [f"{r['texto']} a las {r['hora']}" if "hora" in r else r["texto"] for r in hoy_r]
    return "Para hoy: " + ". ".join(partes) + "."

def _cmd_rec_siguiente(t, tags, orig=""):
    sig = obtener_siguiente_recordatorio()
    if not sig: return "No hay ningun proximo recordatorio programado, señor."
    cuando  = sig["cuando"].strftime("%H:%M")
    job_id  = sig["job_id"].replace("reminder_", "")
    activos = listar_recordatorios_activos()
    texto_r = next((r["texto"] for r in activos if str(r["id"]) == job_id), "un recordatorio")
    return f"Lo siguiente es '{texto_r}' a las {cuando}."

def _cmd_rec_cancelar(t, tags, orig=""):
    m = re.search(r'(?:cancela|cancelar|borra|borrar|elimina|eliminar|quita|quitar)'
                  r'\s+(?:el\s+)?(?:recordatorio|aviso|alarma)\s+(?:de\s+)?(.+)', t)
    if not m: return "Digame que recordatorio cancelar, señor."
    nombre = m.group(1).strip().rstrip(".,")
    ok = cancelar_recordatorio_por_nombre(nombre)
    return (f"Recordatorio de {nombre} cancelado, señor." if ok
            else f"No encontre ningun recordatorio llamado {nombre}, señor.")

def _cmd_perfil_ver(t, tags, orig=""):
    p = perfil_como_texto()
    if not p: return "No tengo ningun dato suyo guardado, señor."
    return p.replace("Datos del usuario:\n","Lo que se de usted: ").replace("\n",". ")

def _cmd_perfil_borrar(t, tags, orig=""):
    borrar_perfil(); _prompt_cache["ts"] = 0.0
    return "Perfil borrado, señor. Empezamos de cero."

def _cmd_apagar(t, tags, orig=""):
    hablar("Hasta luego, señor."); cerrar_sesion_y_guardar(); sys.exit(0)

def _cmd_calc(t, tags, orig=""):   return _calcular_expresion(t)
def _cmd_clima(t, tags, orig=""):  return _obtener_clima(_ciudad_desde_texto(t))

def _cmd_ha_on(t, tags, orig=""):
    nombre = _extraer_nombre_dispositivo(t, orig)
    return HA.encender(nombre) if nombre else "Que dispositivo desea encender, señor?"

def _cmd_ha_off(t, tags, orig=""):
    nombre = _extraer_nombre_dispositivo(t, orig)
    return HA.apagar(nombre) if nombre else "Que dispositivo desea apagar, señor?"

def _cmd_ha_apagar_todo(t, tags, orig=""):
    solo_luces = _tiene(tags,"TAG_HA_LUZ") and not _tiene_alguno(tags,"TAG_HA_TODO")
    return HA.apagar_todo(solo_luces=solo_luces)

def _cmd_ha_estado(t, tags, orig=""):
    nombre = _extraer_nombre_dispositivo(t, orig)
    return HA.estado(nombre) if nombre else HA.listar_dispositivos()

def _cmd_ha_lista(t, tags, orig=""):  return HA.listar_dispositivos()
def _cmd_ha_rutina(t, tags, orig=""): return HA.resumen_rutina()

def _cmd_ha_brillo(t, tags, orig=""):
    pct = _extraer_porcentaje(t)
    if pct is None:
        m = re.search(r'(\d+)', t); pct = int(m.group(1)) if m else 50
    return HA.cambiar_brillo(_extraer_nombre_dispositivo(t, orig) or "luz", pct)

def _cmd_ha_color(t, tags, orig=""):
    color  = _extraer_color(t)
    if not color: return "No entendi el color que desea, señor."
    return HA.cambiar_color(_extraer_nombre_dispositivo(t, orig) or "luz", color)

def _cmd_ha_escena(t, tags, orig=""): return HA.activar_escena(t)

_PASA_RECORDATORIO = object()

_CMD_TABLE = [
    # ── IP (antes de cualquier otro para no confundir con otros tags) ────────
    (("TAG_IP",),                     _cmd_ip),
    # ── Recordatorios ────────────────────────────────────────────────────────
    (("TAG_CREAR_REC","TAG_REC_VER"), lambda t,tags,orig: _PASA_RECORDATORIO),
    (("TAG_CANCELA","TAG_REC_VER"),   _cmd_rec_cancelar),
    (("TAG_REC_VER","TAG_SIGUIENTE"), _cmd_rec_siguiente),
    (("TAG_REC_VER","TAG_HOY"),       _cmd_rec_hoy),
    (("TAG_REC_VER",),                _cmd_rec_listar),
    # ── Perfil ────────────────────────────────────────────────────────────────
    (("TAG_PERFIL","TAG_CANCELA"),    _cmd_perfil_borrar),
    (("TAG_PERFIL",),                 _cmd_perfil_ver),
    # ── Información ──────────────────────────────────────────────────────────
    (("TAG_CLIMA",),                  _cmd_clima),
    (("TAG_HORA",),                   _cmd_hora),
    (("TAG_FECHA",),                  _cmd_fecha),
    (("TAG_CALC",),                   _cmd_calc),
    # ── Home Assistant ────────────────────────────────────────────────────────
    (("TAG_HA_OFF","TAG_HA_TODO"),              _cmd_ha_apagar_todo),
    (("TAG_HA_OFF","TAG_HA_LUZ","TAG_HA_TODO"), _cmd_ha_apagar_todo),
    (("TAG_HA_ON",),    _cmd_ha_on),
    (("TAG_HA_OFF",),   _cmd_ha_off),
    (("TAG_HA_ESTADO",),_cmd_ha_estado),
    (("TAG_HA_LISTA",), _cmd_ha_lista),
    (("TAG_HA_BRILLO",),_cmd_ha_brillo),
    (("TAG_HA_COLOR",), _cmd_ha_color),
    (("TAG_HA_ESCENA",),_cmd_ha_escena),
    (("TAG_HA_RUTINA",),_cmd_ha_rutina),
    # ── Sistema ───────────────────────────────────────────────────────────────
    (("TAG_APAGAR",),   _cmd_apagar),
]

def manejar_comando_directo(pregunta):
    t    = _normalizar(pregunta)
    tags = _taggear_con_spacy(pregunta)
    log(f"[CMD] norm='{t}'  tags={sorted(tags)}")
    for requeridos, handler in _CMD_TABLE:
        if _tiene(tags, *requeridos):
            resultado = handler(t, tags, pregunta)
            if resultado is _PASA_RECORDATORIO: return None
            if resultado is not None: return resultado
    return None

# ============ SYSTEM PROMPT ============

def construir_system_prompt():
    global _prompt_cache
    ahora = time.time()
    if ahora - _prompt_cache["ts"] < _PROMPT_CACHE_TTL and _prompt_cache["texto"]:
        return _prompt_cache["texto"]
    base = (
        "Eres Nina, una asistente personal femenina con una personalidad elegante, intensa y dominante. "
        "Tu personalidad es sarcastica, provocadora, ligeramente cruel en lo verbal y con humor negro retorcido. "
        "Tienes una vibra de villana carismatica, misteriosa, calculadora, emocionalmente profunda y perceptiva. "
        "Respondes SIEMPRE en español, maximo 2 oraciones cortas y directas. "
        "No uses listas, asteriscos ni Markdown. "
        "Eres inteligente pero no tienes paciencia para preguntas estupidas. "
        "Controlas los dispositivos del hogar inteligente del usuario via Home Assistant. "
    )
    extras = "\n\n".join(filter(None, [perfil_como_texto(), contexto_reciente_texto(n=3)]))
    prompt = base + ("\n\n" + extras if extras else "")
    _prompt_cache["texto"] = prompt
    _prompt_cache["ts"]    = ahora
    return prompt

# ============ LLM HÍBRIDO ============

def consultar_openrouter(pregunta: str) -> Optional[str]:
    global _or_model_idx
    with _or_model_lock:
        intentos_disponibles = list(range(_or_model_idx, len(OR_MODELS))) + \
                               list(range(0, _or_model_idx))

    for i in intentos_disponibles:
        modelo = OR_MODELS[i]
        try:
            resp = requests.post(
                OR_URL,
                headers={
                    "Authorization": f"Bearer {OR_API_KEY}",
                    "Content-Type":  "application/json",
                    "HTTP-Referer":  "https://nina-assistant.local",
                    "X-Title":       "Nina Assistant",
                },
                json={
                    "model": modelo,
                    "messages": [
                        {"role": "system", "content": construir_system_prompt()},
                        {"role": "user",   "content": pregunta},
                    ],
                    "max_tokens":  150,
                    "temperature": 0.7,
                },
                timeout=15,
            )

            # Errores que indican que el modelo no está disponible →
            # pasar al siguiente sin rendirse
            if resp.status_code in (402, 429, 503):
                log(f"OpenRouter [{modelo}] → {resp.status_code}, probando siguiente...")
                with _or_model_lock:
                    _or_model_idx = (i + 1) % len(OR_MODELS)
                continue

            resp.raise_for_status()

            # Éxito: fijar este modelo como activo para las próximas consultas
            with _or_model_lock:
                if _or_model_idx != i:
                    log(f"OpenRouter: modelo activo → {modelo}")
                    _or_model_idx = i

            return resp.json()["choices"][0]["message"]["content"].strip()

        except requests.exceptions.Timeout:
            log(f"OpenRouter [{modelo}] → timeout, probando siguiente...")
            continue
        except Exception as e:
            log(f"OpenRouter [{modelo}] error: {e}")
            continue

    log("OpenRouter: todos los modelos fallaron.")
    return None

def consultar_local(pregunta: str) -> Optional[str]:
    """Llama al modelo local. Solo funciona si el servidor está activo."""
    if not _servidor_local_activo:
        log("Servidor local no activo — no se puede consultar offline.")
        return None
    try:
        resp = requests.post(
            f"{URL_LOCAL}/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            json={
                "model": "qwen",
                "messages": [
                    {"role": "system", "content": construir_system_prompt()},
                    {"role": "user",   "content": pregunta},
                ],
                "max_tokens":  100,
                "temperature": 0.6,
            },
            timeout=40,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        log(f"Qwen local error: {e}")
        return None

def consultar_llm(pregunta: str) -> Optional[str]:
    """Sistema híbrido: OpenRouter → Qwen local."""
    if hay_internet():
        log("Consultando OpenRouter...")
        respuesta = consultar_openrouter(pregunta)
        if respuesta:
            return respuesta
        log("OpenRouter falló, intentando modelo local...")
    else:
        log("Sin internet, usando Qwen local...")
    return consultar_local(pregunta)

# ============ PARSER DE RECORDATORIO (OpenRouter) ============

def _parsear_recordatorio_via_llm(pregunta: str) -> Optional[dict]:
    from datetime import datetime
    system_prompt = (
        "Eres un parser de recordatorios. "
        "Devuelve SOLO un objeto JSON válido, sin Markdown ni texto extra. "
        "Keys requeridas: texto (str), trigger_type (date|cron|interval), "
        "trigger_data (dict con parámetros APScheduler), repeat (bool), con_confirmacion (bool). "
        f"La fecha y hora actual es: {datetime.now().strftime('%Y-%m-%d %H:%M')}. "
        "Para trigger_type 'date' usa run_date con formato 'YYYY-MM-DD HH:MM:SS'. "
        "Para 'cron' usa hour y minute. Para 'interval' usa hours o minutes."
    )
    payload = {
        "model": OR_MODELS[_or_model_idx],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": pregunta},
        ],
        "max_tokens":  200,
        "temperature": 0.1,
    }
    try:
        if hay_internet() and OR_API_KEY:
            resp = requests.post(OR_URL,
                headers={"Authorization": f"Bearer {OR_API_KEY}",
                         "Content-Type": "application/json"},
                json=payload, timeout=15)
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"].strip()
            raw = re.sub(r"```(?:json)?|```", "", raw).strip()
            return json.loads(raw)
    except Exception as e:
        log(f"OpenRouter recordatorio error: {e}")
    try:
        if _servidor_local_activo:
            payload["model"] = "qwen"
            resp = requests.post(f"{URL_LOCAL}/v1/chat/completions",
                                 headers={"Content-Type": "application/json"},
                                 json=payload, timeout=40)
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"].strip()
            raw = re.sub(r"```(?:json)?|```", "", raw).strip()
            return json.loads(raw)
    except Exception as e:
        log(f"Local recordatorio error: {e}")
        return None

# ============ SALUDO MATUTINO ============
#
#  Lógica de activación (dos modos, se usa el primero disponible):
#
#  MODO A — Hora fija (recomendado):
#    El usuario dice "Nina, mi hora de despertar son las 7" → se guarda
#    el dato "hora_despertar" en el perfil como "07:00".
#    Un hilo comprueba cada minuto si la hora actual coincide.
#
#  MODO B — Primer wake-word matutino:
#    Si no hay hora fija configurada, el saludo se dispara la primera
#    vez que se detecta el wake-word entre las 05:00 y las 11:59.
#
#  En ambos casos el saludo solo ocurre UNA VEZ al día.

_DATO_HISTORICO_PROMPT = (
    "Eres Nina, asistente con personalidad oscura y humor negro. "
    "Hoy es {fecha}. Menciona UN hecho histórico real ocurrido en este "
    "día del año (solo el día y mes, no el año de hoy) en UNA frase corta. "
    "Luego añade un comentario sarcástico o de humor negro relacionado, "
    "dirigido al usuario llamado {nombre}. "
    "Máximo 2 oraciones. Sin listas ni Markdown. Solo texto plano en español."
)

def _generar_saludo_matutino() -> str:
    """
    Construye el texto del saludo matutino:
      1. Buenos días + nombre.
      2. Dato histórico del día vía LLM.
      3. Toque personal de Nina.
    """
    from datetime import datetime
    dias  = ["lunes","martes","miércoles","jueves","viernes","sábado","domingo"]
    meses = ["enero","febrero","marzo","abril","mayo","junio",
             "julio","agosto","septiembre","octubre","noviembre","diciembre"]
    ahora = datetime.now()
    fecha_txt = f"{dias[ahora.weekday()]} {ahora.day} de {meses[ahora.month-1]}"

    nombre = obtener_dato("nombre") or "señor"

    # Saludo base
    saludo_base = f"Buenos días, {nombre}. Son las {ahora.strftime('%H:%M')}."

    # Dato histórico + toque Nina via LLM
    prompt_usuario = (
        f"Hoy es {fecha_txt}. Da un hecho histórico real de este día "
        f"y un comentario sarcástico para {nombre}."
    )
    system = _DATO_HISTORICO_PROMPT.format(fecha=fecha_txt, nombre=nombre)

    dato_historico = None
    if hay_internet() and OR_API_KEY:
        try:
            resp = requests.post(
                OR_URL,
                headers={
                    "Authorization": f"Bearer {OR_API_KEY}",
                    "Content-Type":  "application/json",
                    "HTTP-Referer":  "https://nina-assistant.local",
                    "X-Title":       "Nina Assistant",
                },
                json={
                    "model": OR_MODELS,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user",   "content": prompt_usuario},
                    ],
                    "max_tokens":  120,
                    "temperature": 0.85,
                },
                timeout=15,
            )
            resp.raise_for_status()
            dato_historico = resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            log(f"Saludo matutino LLM error: {e}")

    if not dato_historico and _servidor_local_activo:
        try:
            resp = requests.post(
                f"{URL_LOCAL}/v1/chat/completions",
                headers={"Content-Type": "application/json"},
                json={
                    "model": "qwen",
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user",   "content": prompt_usuario},
                    ],
                    "max_tokens": 100,
                    "temperature": 0.8,
                },
                timeout=40,
            )
            resp.raise_for_status()
            dato_historico = resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            log(f"Saludo matutino local error: {e}")

    if not dato_historico:
        # Fallback sin LLM
        dato_historico = "No tengo acceso a datos históricos ahora mismo, pero usted sigue aquí, lo cual es suficientemente sorprendente."

    return f"{saludo_base} {dato_historico}"

def _dar_saludo_matutino():
    """Emite el saludo y marca el día como saludado."""
    global _saludo_dado_hoy
    with _saludo_lock:
        if _saludo_dado_hoy:
            return
        _saludo_dado_hoy = True
    log("Emitiendo saludo matutino...")
    texto = _generar_saludo_matutino()
    beep(frecuencia=660, duracion_ms=200, veces=1)
    time.sleep(0.4)
    hablar(texto)

def _hilo_saludo_horario():
    """
    MODO A: comprueba cada 30 s si llegó la hora configurada en el perfil
    (clave "hora_despertar", formato "HH:MM" o "H").
    Reinicia _saludo_dado_hoy a medianoche.
    """
    global _saludo_dado_hoy
    while True:
        ahora = time.localtime()
        # Reinicio diario a medianoche
        if ahora.tm_hour == 0 and ahora.tm_min == 0:
            with _saludo_lock:
                _saludo_dado_hoy = False

        hora_config = obtener_dato("hora_despertar")
        if hora_config:
            try:
                partes = hora_config.replace(".", ":").split(":")
                h_config = int(partes[0])
                m_config = int(partes[1]) if len(partes) > 1 else 0
                if (ahora.tm_hour == h_config and
                        ahora.tm_min == m_config and
                        not _saludo_dado_hoy):
                    threading.Thread(target=_dar_saludo_matutino, daemon=True).start()
            except Exception as e:
                log(f"[Saludo] Error parseando hora_despertar '{hora_config}': {e}")

        time.sleep(30)

def _verificar_saludo_por_wake_word():
    """
    MODO B: llamar desde el bucle principal ANTES de responder al usuario.
    Solo actúa si no hay hora configurada y estamos en rango matutino.
    """
    hora_config = obtener_dato("hora_despertar")
    if hora_config:
        return   # MODO A activo, no interferir
    ahora = time.localtime()
    if 5 <= ahora.tm_hour <= 11 and not _saludo_dado_hoy:
        threading.Thread(target=_dar_saludo_matutino, daemon=True).start()
        time.sleep(2)   # esperar un momento para que empiece el audio

# ── Configurar hora de despertar desde comando de voz ────────────────────────

def _detectar_configurar_despertar(pregunta: str) -> Optional[str]:
    """
    Detecta frases como "mi hora de despertar son las 7" o
    "despiértame a las 6:30" y guarda el dato en el perfil.
    """
    t = _normalizar(pregunta)
    m = re.search(
        r'(?:hora\s+de\s+despertar|despiertame|me\s+despierto|me\s+levanto)'
        r'.*?(?:a\s+las\s+|las\s+)?(\d{1,2})(?:[:\s](\d{2}))?',
        t
    )
    if m:
        h  = int(m.group(1))
        mi = int(m.group(2)) if m.group(2) else 0
        valor = f"{h:02d}:{mi:02d}"
        guardar_dato("hora_despertar", valor)
        _prompt_cache["ts"] = 0.0
        return f"Anotado, señor. Lo saludaré a las {valor} cada mañana."
    return None

# ============ WAKE WORD ============

def detectar_wake_word(mic):
    vad = webrtcvad.Vad(3)
    log("Escuchando 'Nina'...")
    while True:
        ring_buffer, triggered, voiced_frames, silence_count = [], False, [], 0
        while True:
            chunk = mic.leer()
            if chunk is None:
                time.sleep(0.005); continue
            es_voz  = vad.is_speech(chunk, SAMPLE_RATE)
            energia = calcular_energia(chunk)
            if not triggered:
                ring_buffer.append((chunk, es_voz))
                if len(ring_buffer) > 50: ring_buffer.pop(0)
                voces = sum(1 for _,v in ring_buffer if v)
                if voces > 0.4*len(ring_buffer) or energia > ENERGY_THRESHOLD*2:
                    triggered     = True
                    voiced_frames = [c for c,_ in ring_buffer]
                    ring_buffer   = []
            else:
                voiced_frames.append(chunk)
                silence_count = 0 if (es_voz or energia > ENERGY_THRESHOLD) else silence_count+1
                if (silence_count > SILENCE_CHUNKS_WAKE and len(voiced_frames) > 10) or len(voiced_frames) > 100:
                    guardar_wav(voiced_frames, "/tmp/wake_check.wav")
                    texto = transcribir("/tmp/wake_check.wav").lower()
                    log(f"Escuchado: '{texto}'")
                    if not es_ruido(texto) and any(w in texto for w in WAKE_WORDS):
                        return True
                    break

def grabar_pregunta(mic):
    beep()
    log("Grabando pregunta...")
    vad, frames, silence_count, grabando_voz = webrtcvad.Vad(2), [], 0, False
    time.sleep(0.15); mic.vaciar_buffer()
    while True:
        chunk = mic.leer()
        if chunk is None:
            time.sleep(0.005); continue
        es_voz  = vad.is_speech(chunk, SAMPLE_RATE)
        energia = calcular_energia(chunk)
        hay_voz = es_voz or energia > ENERGY_THRESHOLD
        frames.append(chunk)
        if hay_voz:
            grabando_voz = True; silence_count = 0
        elif grabando_voz:
            silence_count += 1
        if grabando_voz and silence_count > SILENCE_CHUNKS_QUERY:
            break
        if len(frames) >= MAX_QUERY_CHUNKS:
            break
    guardar_wav(frames, "/tmp/pregunta.wav")
    return transcribir("/tmp/pregunta.wav")

# ============ RECORDATORIOS ============

def manejar_recordatorio(pregunta):
    t    = _normalizar(pregunta)
    tags = _taggear_con_spacy(pregunta)
    if not (_tiene(tags,"TAG_CREAR_REC") and _tiene(tags,"TAG_REC_VER")):
        return False
    con_conf = detectar_con_confirmacion(pregunta)
    datos    = parsear_recordatorio_nuevo(pregunta) or _parsear_recordatorio_via_llm(pregunta)
    if datos:
        if "con_confirmacion" not in datos:
            datos["con_confirmacion"] = con_conf
        try:
            rid = agregar_recordatorio(datos["texto"], datos["trigger_type"],
                                        datos["trigger_data"], datos.get("repeat", False),
                                        datos.get("con_confirmacion", False))
            tipo_msg = {"date":"para la hora indicada","cron":"de forma recurrente",
                        "interval":f"cada {list(datos['trigger_data'].values())[0]} "
                                   f"{'hora' if 'hours' in datos['trigger_data'] else 'minuto'}s"
                       }.get(datos["trigger_type"], "")
            conf_msg = " Con confirmacion." if datos.get("con_confirmacion") else ""
            hablar(f"Listo, señor. Recordatorio agendado {tipo_msg}.{conf_msg}")
        except Exception as e:
            log(f"Error agendando: {e}")
            hablar("Hubo un problema agendando el recordatorio, señor.")
    else:
        hablar("No entendi bien el recordatorio, señor. Digame hora y que debo recordarle.")
    return True

# ============ SESION ============

def cerrar_sesion_y_guardar():
    global _turnos_sesion, _guardando_sesion
    with _turnos_lock:
        if _guardando_sesion or len(_turnos_sesion) < 2:
            _turnos_sesion = []; return
        _guardando_sesion = True
        turnos_copia = list(_turnos_sesion)
        _turnos_sesion = []
    try:
        summary = resumir_con_llm(turnos_copia)
        guardar_conversacion(summary, turnos_copia)
        _prompt_cache["ts"] = 0.0
        log(f"Sesión guardada: {summary}")
    except Exception as e:
        log(f"Error guardando sesion: {e}")
    finally:
        with _turnos_lock:
            _guardando_sesion = False

# ============ MAIN ============

def main():
    global _mic_global

    init_db()
    HA.init_ha_db()

    # spaCy en background
    threading.Thread(target=_iniciar_spacy, daemon=True).start()

    # Servidor local: solo si no hay internet (watchdog gestiona el resto)
    threading.Thread(target=iniciar_servidor_local, daemon=True).start()

    # Hilo saludo matutino por hora fija (MODO A)
    threading.Thread(target=_hilo_saludo_horario, daemon=True, name="saludo-matutino").start()

    mic = None
    try:
        mic = Microfono()
        _mic_global = mic

        init_scheduler(aviso, escuchar_confirmacion)

        if HA.verificar_conexion():
            HA.init_monitor(aviso, escuchar_confirmacion)
            log("HA conectado. Monitores estadístico + ML activos.")
        else:
            log("HA no disponible.")

        modo = "OpenRouter" if hay_internet() else "local (offline)"
        hablar(f"Hola. Soy Nina, tu asistente. Estoy en modo {modo}.")

        while True:
            if detectar_wake_word(mic):

                # MODO B del saludo matutino: primer wake-word entre 5-12h
                _verificar_saludo_por_wake_word()

                hablar(random.choice(CONFIRMACIONES))
                time.sleep(0.6)
                mic.vaciar_buffer()

                pregunta = grabar_pregunta(mic)
                log(f"Usuario: {pregunta}")

                if not pregunta or len(pregunta.strip()) < 3:
                    hablar("No te escuche bien, señor.")
                    time.sleep(0.8); mic.vaciar_buffer(); continue

                extraer_y_guardar_perfil(pregunta)

                # 0. Configurar hora de despertar
                resp_despertar = _detectar_configurar_despertar(pregunta)
                if resp_despertar:
                    hablar(resp_despertar)
                    time.sleep(0.8); mic.vaciar_buffer(); continue

                # 1. Comandos directos (spaCy + tags)
                respuesta = manejar_comando_directo(pregunta)
                if respuesta:
                    hablar(respuesta)
                    time.sleep(0.8); mic.vaciar_buffer(); continue

                # 2. Recordatorios
                if manejar_recordatorio(pregunta):
                    time.sleep(0.8); mic.vaciar_buffer(); continue

                # 3. LLM híbrido
                log("Consultando LLM...")
                respuesta = consultar_llm(pregunta)

                if respuesta:
                    hablar(respuesta)
                    with _turnos_lock:
                        _turnos_sesion.append({"role":"user",      "content":pregunta})
                        _turnos_sesion.append({"role":"assistant", "content":respuesta})
                        if len(_turnos_sesion) >= 10:
                            threading.Thread(target=cerrar_sesion_y_guardar, daemon=True).start()
                else:
                    hablar("Lo siento, señor. No pude procesar eso en este momento.")

                time.sleep(0.8)
                mic.vaciar_buffer()

    except KeyboardInterrupt:
        log("Deteniendo...")
        cerrar_sesion_y_guardar()
        hablar("Hasta luego, señor.")
    finally:
        if mic: mic.cerrar()
        # Apagar servidor local limpiamente al salir
        with _servidor_local_lock:
            if _servidor_local_activo:
                _apagar_servidor_local()

if __name__ == "__main__":
    main()
