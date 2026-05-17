#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Asistente Nina — Raspberry Pi 5 (4GB)  v4
# Cambios:
#   - Sistema híbrido: OpenRouter (Llama 3.1 8B) como principal
#   - Qwen 0.5B local como fallback sin internet
#   - spaCy para reconocimiento de intenciones más natural
#   - ml_rutinas.py con variables 100% numéricas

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
)
import homeassistant as HA

# ============ CONFIGURACION ============
# Modelos locales
MODELO_LOCAL  = os.path.expanduser("~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
MODELO_BACKUP = os.path.expanduser("~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
URL_LOCAL     = "http://127.0.0.1:8080"

# OpenRouter
OR_API_KEY = os.environ.get("OR_API_KEY", "")   # cargado desde ~/.env_nina
OR_URL     = "https://openrouter.ai/api/v1/chat/completions"
OR_MODEL   = "meta-llama/llama-3.1-8b-instruct:free"

# Whisper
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
# spaCy permite reconocimiento más natural y flexible que regex puro.
# Si no está instalado, cae al sistema de tags original como fallback.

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

# Mapa de intenciones spaCy — lemmas clave → intención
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
}

def _detectar_intencion_spacy(texto: str) -> set[str]:
    """
    Usa spaCy para detectar intenciones por lematización.
    Más robusto que comparar strings exactos — "encendí", "enciéndelo",
    "prendiste" → todos llevan al lemma "encender".
    """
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
    """Extrae el nombre del dispositivo usando entidades de spaCy."""
    if not _spacy_disponible or _nlp is None:
        return ""
    doc = _nlp(texto)
    # Preferir entidades nombradas (lugares, objetos)
    for ent in doc.ents:
        if ent.label_ in ("MISC", "LOC", "ORG", "PRODUCT"):
            return ent.text.lower()
    # Fallback: sustantivos que no son stopwords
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
    """
    Activa el micrófono y graba la respuesta del usuario.
    Callback compartido por: memoria.py, homeassistant.py, ml_rutinas.py
    """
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
    """
    Combina tags clásicos + intenciones spaCy.
    spaCy aporta robustez para variaciones morfológicas.
    """
    t_norm = _normalizar(texto)
    tags   = set(_taggear(t_norm))

    if _spacy_disponible:
        resultado = _detectar_intencion_spacy(texto)
        intenciones = resultado[0] if isinstance(resultado, tuple) else resultado
        # Mapear intenciones spaCy → tags del sistema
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
        }
        for intencion, tag in mapa.items():
            if intencion in intenciones:
                tags.add(tag)

    return frozenset(tags)

def _tiene(tags, *req): return all(t in tags for t in req)
def _tiene_alguno(tags, *ops): return any(t in tags for t in ops)

def _extraer_nombre_dispositivo(texto_norm, texto_original=""):
    # Intentar con spaCy primero
    if _spacy_disponible and texto_original:
        nombre_spacy = _extraer_dispositivo_spacy(texto_original)
        if nombre_spacy:
            return nombre_spacy
    # Fallback: filtrar stopwords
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
                if r is None: return "No se puede dividir entre cero, senor."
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
        log(f"Error clima: {e}"); ref[0] = "No pude obtener el clima, senor."

def _obtener_clima(ciudad):
    ref = [None]
    t = threading.Thread(target=_obtener_clima_async, args=(ciudad, ref), daemon=True)
    t.start(); t.join(timeout=9)
    return ref[0] or "No pude obtener el clima, señor."

def _ciudad_desde_texto(texto_norm):
    m = re.search(r'(?:clima|tiempo|temperatura|calor|frio|grados)\s+(?:en|de)\s+(\w+(?:\s+\w+)?)', texto_norm)
    if m: return m.group(1).strip()
    return obtener_dato("ciudad") or "Villavicencio"

# ── Handlers ─────────────────────────────────────────────────────────────────

def _cmd_hora(t, tags, orig=""): return f"Son las {time.strftime('%H:%M')}, señor."

def _cmd_fecha(t, tags, orig=""):
    from datetime import datetime as _dt
    dias  = ["lunes","martes","miercoles","jueves","viernes","sabado","domingo"]
    meses = ["enero","febrero","marzo","abril","mayo","junio",
             "julio","agosto","septiembre","octubre","noviembre","diciembre"]
    hoy = _dt.now()
    return f"Hoy es {dias[hoy.weekday()]} {hoy.day} de {meses[hoy.month-1]} de {hoy.year}, senor."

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
    return (f"Recordatorio de {nombre} cancelado, senor." if ok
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
    (("TAG_CREAR_REC","TAG_REC_VER"), lambda t,tags,orig: _PASA_RECORDATORIO),
    (("TAG_CANCELA","TAG_REC_VER"),   _cmd_rec_cancelar),
    (("TAG_REC_VER","TAG_SIGUIENTE"), _cmd_rec_siguiente),
    (("TAG_REC_VER","TAG_HOY"),       _cmd_rec_hoy),
    (("TAG_REC_VER",),                _cmd_rec_listar),
    (("TAG_PERFIL","TAG_CANCELA"),    _cmd_perfil_borrar),
    (("TAG_PERFIL",),                 _cmd_perfil_ver),
    (("TAG_CLIMA",),                  _cmd_clima),
    (("TAG_HORA",),                   _cmd_hora),
    (("TAG_FECHA",),                  _cmd_fecha),
    (("TAG_CALC",),                   _cmd_calc),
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
    (("TAG_APAGAR",),   _cmd_apagar),
]

def manejar_comando_directo(pregunta):
    t    = _normalizar(pregunta)
    tags = _taggear_con_spacy(pregunta)   # spaCy + tags clásicos combinados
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
        "Respondes SIEMPRE en espanol, maximo 2 oraciones cortas y directas. "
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
    """Llama a OpenRouter con Llama 3.1 8B. Modelo principal."""
    if not OR_API_KEY:
        log("OR_API_KEY no configurado.")
        return None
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
                "model": OR_MODEL,
                "messages": [
                    {"role": "system", "content": construir_system_prompt()},
                    {"role": "user",   "content": pregunta},
                ],
                "max_tokens":  150,
                "temperature": 0.7,
            },
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        log(f"OpenRouter error: {e}")
        return None

def consultar_local(pregunta: str) -> Optional[str]:
    """Llama al modelo local (Qwen 0.5B). Fallback sin internet."""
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
    """
    Sistema híbrido:
      1. Con internet → OpenRouter (Llama 3.1 8B)
      2. Sin internet o fallo → Qwen 0.5B local
    """
    if hay_internet():
        log("Consultando OpenRouter (Llama 3.1 8B)...")
        respuesta = consultar_openrouter(pregunta)
        if respuesta:
            return respuesta
        log("OpenRouter falló, usando modelo local...")
    else:
        log("Sin internet, usando Qwen local...")
    return consultar_local(pregunta)

# ============ PARSER DE RECORDATORIO (OpenRouter) ============

def _parsear_recordatorio_via_llm(pregunta: str) -> Optional[dict]:
    """
    Usa OpenRouter para parsear recordatorios en lenguaje natural → JSON.
    Fallback al modelo local si no hay internet.
    """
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
        "model": OR_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": pregunta},
        ],
        "max_tokens":  200,
        "temperature": 0.1,
    }
    # Intentar con OpenRouter primero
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

    # Fallback local
    try:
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

# ============ SERVIDOR LOCAL (solo para fallback) ============

def _modelo_local_disponible():
    """Verifica qué modelo local usar como fallback."""
    if os.path.exists(MODELO_LOCAL):
        return MODELO_LOCAL
    if os.path.exists(MODELO_BACKUP):
        return MODELO_BACKUP
    return None

def iniciar_servidor_local():
    """Inicia llama-server con el modelo disponible (solo para fallback offline)."""
    try:
        if requests.get(f"{URL_LOCAL}/health", timeout=2).status_code == 200:
            log("Servidor local ya activo.")
            return True
    except Exception:
        pass

    modelo = _modelo_local_disponible()
    if not modelo:
        log("ADVERTENCIA: No hay modelo local disponible para fallback offline.")
        log(f"Descarga Qwen 0.5B en: {MODELO_LOCAL}")
        return False

    log(f"Iniciando servidor local: {os.path.basename(modelo)}...")
    subprocess.Popen(
        ["nice", "-n", "5", "llama-server", "-m", modelo,
         "--host", "127.0.0.1", "--port", "8080",
         "-n", "100", "--ctx-size", "512",
         "-b", "16", "--threads", "3", "--mlock"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for i in range(30):
        time.sleep(1)
        try:
            if requests.get(f"{URL_LOCAL}/health", timeout=2).status_code == 200:
                log("Servidor local listo.")
                return True
        except Exception:
            pass
    log("Servidor local no respondió — Nina funcionará solo con internet.")
    return False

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
            hablar(f"Listo, senor. Recordatorio agendado {tipo_msg}.{conf_msg}")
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
    HA.init_ha_db()   # también inicializa tablas ML

    # Iniciar spaCy en background para no bloquear el arranque
    threading.Thread(target=_iniciar_spacy, daemon=True).start()

    # Iniciar servidor local (fallback offline) en background
    threading.Thread(target=iniciar_servidor_local, daemon=True).start()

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
                hablar(random.choice(CONFIRMACIONES))
                time.sleep(0.6)
                mic.vaciar_buffer()

                pregunta = grabar_pregunta(mic)
                log(f"Usuario: {pregunta}")

                if not pregunta or len(pregunta.strip()) < 3:
                    hablar("No te escuche bien, señor.")
                    time.sleep(0.8); mic.vaciar_buffer(); continue

                extraer_y_guardar_perfil(pregunta)

                # 1. Comandos directos (spaCy + tags)
                respuesta = manejar_comando_directo(pregunta)
                if respuesta:
                    hablar(respuesta)
                    time.sleep(0.8); mic.vaciar_buffer(); continue

                # 2. Recordatorios (parser regex + OpenRouter/local)
                if manejar_recordatorio(pregunta):
                    time.sleep(0.8); mic.vaciar_buffer(); continue

                # 3. LLM híbrido (OpenRouter → local)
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
                    hablar("Lo siento, senor. No pude procesar eso en este momento.")

                time.sleep(0.8)
                mic.vaciar_buffer()

    except KeyboardInterrupt:
        log("Deteniendo...")
        cerrar_sesion_y_guardar()
        hablar("Hasta luego, señor.")
    finally:
        if mic: mic.cerrar()

if __name__ == "__main__":
    main()
