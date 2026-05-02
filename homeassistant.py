#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
homeassistant.py — Control de dispositivos via Home Assistant REST API para Nina.

Configuración en ~/.env_nina:
    HA_TOKEN=tu_token_aqui
    HA_URL=http://192.168.20.21:8123        ← opcional, este es el default

Comandos de voz que Nina entiende:
    "enciende la luz de la sala"
    "apaga el enchufe del cuarto"
    "apaga todo"
    "apaga todas las luces"
    "pon el brillo al 70 por ciento"
    "cambia el color a azul"
    "estado de la sala"
    "qué dispositivos tienes"
    "activa la escena cine"
"""

import os
import re
import unicodedata
import threading
import requests
from typing import Optional

# ─── Configuración ────────────────────────────────────────────────────────────

def _leer_env() -> dict:
    path = os.path.expanduser("~/.env_nina")
    env  = {}
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env

_ENV     = _leer_env()
def _detectar_url_ha() -> str:
    """
    Detecta la URL de HA en este orden:
    1. ~/.env_nina → HA_URL
    2. localhost (el contenedor usa --network=host, misma IP que la Pi)
    """
    url = _ENV.get("HA_URL", "").rstrip("/")
    return url if url else "http://localhost:8123"


HA_URL   = _detectar_url_ha()
HA_TOKEN = _ENV.get("HA_TOKEN", "")

_HEADERS = {
    "Authorization": f"Bearer {HA_TOKEN}",
    "Content-Type":  "application/json",
}

TIMEOUT = 5   # segundos por petición


# ─── Normalización ────────────────────────────────────────────────────────────

# Mapa de transcripciones fonéticas de Whisper tiny → nombre real
# Whisper en español convierte siglas en inglés a como suenan
_FONETICO = {
    "pese":    "pc",
    "pe":      "pc",
    "waifai":  "wifi",
    "guaifi":  "wifi",
    "wafi":    "wifi",
    "tebe":    "tv",
    "doble u": "wifi",
}

def _norm(texto: str) -> str:
    nfkd = unicodedata.normalize("NFD", texto.lower())
    s = "".join(c for c in nfkd if unicodedata.category(c) != "Mn")
    for ch in "¿?¡!.,;:\"'()[]{}–—-":
        s = s.replace(ch, " ")
    s = " ".join(s.split())
    # Reemplazar variantes fonéticas → nombre canónico
    palabras = s.split()
    palabras = [_FONETICO.get(p, p) for p in palabras]
    return " ".join(palabras)


# ─── Cache de entidades ───────────────────────────────────────────────────────
# Se carga una vez al inicio y se refresca cada 5 minutos

_cache_entidades: list[dict] = []
_cache_ts: float = 0.0
_cache_lock = threading.Lock()
_CACHE_TTL  = 300.0   # segundos


def _get(endpoint: str) -> Optional[dict | list]:
    try:
        r = requests.get(f"{HA_URL}/api/{endpoint}",
                         headers=_HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[HA] GET /{endpoint} error: {e}")
        return None


def _post(endpoint: str, payload: dict) -> Optional[dict]:
    try:
        r = requests.post(f"{HA_URL}/api/{endpoint}",
                          headers=_HEADERS, json=payload, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[HA] POST /{endpoint} error: {e}")
        return None


def _cargar_entidades(forzar: bool = False) -> list[dict]:
    import time
    global _cache_entidades, _cache_ts
    with _cache_lock:
        if not forzar and time.time() - _cache_ts < _CACHE_TTL and _cache_entidades:
            return _cache_entidades
        data = _get("states")
        if data:
            # Solo luces, enchufes y escenas
            _cache_entidades = [
                e for e in data
                if e["entity_id"].startswith(("light.", "switch.", "scene.", "input_boolean."))
            ]
            _cache_ts = time.time()
        return _cache_entidades


# ─── Búsqueda de entidades ────────────────────────────────────────────────────

def _buscar_entidades(texto_norm: str, dominios: tuple = ("light.", "switch.")) -> list[dict]:
    """
    Busca entidades por nombre friendly o área.
    Usa scoring: más palabras coincidentes = mejor match.
    Solo retorna entidades con score >= umbral para evitar falsos positivos.
    """
    entidades = _cargar_entidades()

    # Palabras genéricas que no deben usarse como discriminador único
    PALABRAS_IGNORAR = {"switch", "light", "relay", "plug", "socket", "the", "el",
                        "la", "de", "un", "una", "1", "2", "3", "4", "5"}

    palabras_busqueda = set(texto_norm.split()) - PALABRAS_IGNORAR
    todas_palabras    = set(texto_norm.split())

    # DEBUG temporal — quitar cuando funcione
    import sys
    print(f"[HA DEBUG] texto='{texto_norm}' busqueda={palabras_busqueda}", file=sys.stderr)

    scored = []

    for e in entidades:
        if not any(e["entity_id"].startswith(d) for d in dominios):
            continue

        attrs        = e.get("attributes", {})
        friendly     = _norm(attrs.get("friendly_name", ""))
        area         = _norm(attrs.get("area_id", attrs.get("area", "")))
        entity_norm  = _norm(e["entity_id"].replace("_", " ").split(".")[-1])
        candidato    = f"{friendly} {area} {entity_norm}"
        palabras_dev = set(candidato.split()) - PALABRAS_IGNORAR

        score_sig  = len(palabras_busqueda & palabras_dev)
        score_gen  = len(todas_palabras & set(candidato.split())) * 0.3
        score      = score_sig + score_gen

        print(f"[HA DEBUG]   dev='{friendly}' candidato='{candidato}' score={score}", file=sys.stderr)

        if score > 0:
            scored.append((score, e))

    if not scored:
        return []

    # Ordenar por score descendente
    scored.sort(key=lambda x: x[0], reverse=True)
    score_max = scored[0][0]

    # Solo retornar entidades con score >= 70% del mejor match
    # Esto evita que "apaga PC Switch 1" también apague "WIFI Switch 1"
    umbral = score_max * 0.7
    return [e for score, e in scored if score >= umbral]


def _todas_las_entidades(dominios: tuple = ("light.", "switch.")) -> list[dict]:
    return [e for e in _cargar_entidades()
            if any(e["entity_id"].startswith(d) for d in dominios)]


# ─── Acciones ─────────────────────────────────────────────────────────────────

def _llamar_servicio(dominio: str, servicio: str, entity_id: str, extras: dict = {}) -> bool:
    payload = {"entity_id": entity_id, **extras}
    resultado = _post(f"services/{dominio}/{servicio}", payload)
    return resultado is not None


def _respuesta(accion: str, ok: list, fail: list) -> str:
    partes = []
    if ok:
        partes.append(f"{', '.join(ok)} {accion}")
    if fail:
        partes.append(f"no pude con {', '.join(fail)}")
    return ". ".join(partes) + ", senor." if partes else "Sin cambios, senor."


def _nombre(entidad: dict) -> str:
    return entidad.get("attributes", {}).get("friendly_name", entidad["entity_id"])


# ─── API pública ──────────────────────────────────────────────────────────────

def encender(texto_norm: str) -> str:
    devs = _buscar_entidades(texto_norm)
    if not devs:
        return "No encontre ese dispositivo, senor."
    ok, fail = [], []
    for e in devs:
        dominio = e["entity_id"].split(".")[0]
        exito   = _llamar_servicio(dominio, "turn_on", e["entity_id"])
        (ok if exito else fail).append(_nombre(e))
    return _respuesta("encendido", ok, fail)


def apagar(texto_norm: str) -> str:
    devs = _buscar_entidades(texto_norm)
    if not devs:
        return "No encontre ese dispositivo, senor."
    ok, fail = [], []
    for e in devs:
        dominio = e["entity_id"].split(".")[0]
        exito   = _llamar_servicio(dominio, "turn_off", e["entity_id"])
        (ok if exito else fail).append(_nombre(e))
    return _respuesta("apagado", ok, fail)


def apagar_todo(solo_luces: bool = False) -> str:
    """Apaga todos los dispositivos, o solo luces si solo_luces=True."""
    dominios = ("light.",) if solo_luces else ("light.", "switch.")
    devs = _todas_las_entidades(dominios)
    if not devs:
        return "No hay dispositivos registrados, senor."
    ok, fail = [], []
    for e in devs:
        dominio = e["entity_id"].split(".")[0]
        exito   = _llamar_servicio(dominio, "turn_off", e["entity_id"])
        (ok if exito else fail).append(_nombre(e))
    return _respuesta("apagado", ok, fail)


def estado(texto_norm: str) -> str:
    devs = _buscar_entidades(texto_norm)
    if not devs:
        return "No encontre ese dispositivo, senor."
    partes = []
    for e in devs:
        nombre  = _nombre(e)
        est     = "encendido" if e["state"] == "on" else "apagado"
        attrs   = e.get("attributes", {})
        extra   = ""
        if e["entity_id"].startswith("light.") and e["state"] == "on":
            brillo = attrs.get("brightness")
            if brillo:
                pct   = round(brillo / 255 * 100)
                extra = f" al {pct} por ciento"
        partes.append(f"{nombre} {est}{extra}")
    return ". ".join(partes) + "."


def listar_dispositivos() -> str:
    devs = _todas_las_entidades()
    if not devs:
        return "No hay dispositivos en Home Assistant, senor."
    nombres = [_nombre(e) for e in devs]
    if len(nombres) == 1:
        return f"Tengo: {nombres[0]}."
    return "Tengo: " + ", ".join(nombres[:-1]) + " y " + nombres[-1] + "."


def cambiar_brillo(texto_norm: str, valor: int) -> str:
    """valor: 0-100"""
    devs = _buscar_entidades(texto_norm, dominios=("light.",))
    if not devs:
        return "No encontre una luz con ese nombre, senor."
    brightness = max(1, min(255, round(valor * 255 / 100)))
    ok, fail = [], []
    for e in devs:
        exito = _llamar_servicio("light", "turn_on", e["entity_id"],
                                 {"brightness": brightness})
        (ok if exito else fail).append(_nombre(e))
    return _respuesta(f"al {valor} por ciento", ok, fail)


def cambiar_color(texto_norm: str, color: str) -> str:
    colores_hs = {
        "rojo":     (0,   100),
        "verde":    (120, 100),
        "azul":     (240, 100),
        "amarillo": (60,  100),
        "naranja":  (30,  100),
        "morado":   (270, 100),
        "blanco":   None,          # usa color_temp en vez de hs
        "calido":   None,
    }
    devs = _buscar_entidades(texto_norm, dominios=("light.",))
    if not devs:
        return "No encontre una luz con ese nombre, senor."
    ok, fail = [], []
    hs = colores_hs.get(color)
    for e in devs:
        if hs:
            extras = {"hs_color": list(hs)}
        else:
            extras = {"color_temp": 370 if color == "calido" else 250}
        exito = _llamar_servicio("light", "turn_on", e["entity_id"], extras)
        (ok if exito else fail).append(_nombre(e))
    return _respuesta(f"en {color}", ok, fail)


def activar_escena(texto_norm: str) -> str:
    escenas = _buscar_entidades(texto_norm, dominios=("scene.",))
    if not escenas:
        return "No encontre esa escena, senor."
    ok, fail = [], []
    for e in escenas:
        exito = _llamar_servicio("scene", "turn_on", e["entity_id"])
        (ok if exito else fail).append(_nombre(e))
    return _respuesta("activada", ok, fail)


def verificar_conexion() -> bool:
    """Verifica que HA esté accesible."""
    data = _get("config")
    if data is not None and "location_name" in data:
        print(f"[HA] Conectado en {HA_URL}")
        return True
    return False
