#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dashboard.py — Dashboard web de Nina
Ejecutar: uvicorn dashboard:app --host 0.0.0.0 --port 8000

Instalar dependencias:
    pip install fastapi uvicorn python-multipart --break-system-packages

Configuración de usuario/contraseña en ~/.env_nina:
    DASHBOARD_USER=admin
    DASHBOARD_PASS=tu_contraseña
"""

import os
import json
import sqlite3
import subprocess
import hashlib
import secrets
import time
from datetime import datetime, timedelta
from typing import Optional
from pathlib import Path

from fastapi import FastAPI, Request, Response, HTTPException, Depends
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

# ─── Configuración ────────────────────────────────────────────────────────────

DB_PATH  = "/home/juan/nina_memoria.db"
ENV_PATH = os.path.expanduser("~/.env_nina")

def _leer_env() -> dict:
    env = {}
    if os.path.exists(ENV_PATH):
        for line in open(ENV_PATH):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env

def _escribir_env(env: dict):
    lines = [f"{k}={v}" for k, v in env.items()]
    with open(ENV_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")

_ENV = _leer_env()
DASHBOARD_USER = _ENV.get("DASHBOARD_USER", "admin")
DASHBOARD_PASS = _ENV.get("DASHBOARD_PASS", "nina1234")

# ─── Sesiones simples en memoria ──────────────────────────────────────────────

_sesiones: dict[str, float] = {}   # token → timestamp
_SESSION_TTL = 3600 * 8            # 8 horas

def _crear_sesion() -> str:
    token = secrets.token_hex(32)
    _sesiones[token] = time.time()
    return token

def _sesion_valida(token: str) -> bool:
    ts = _sesiones.get(token)
    if ts is None:
        return False
    if time.time() - ts > _SESSION_TTL:
        del _sesiones[token]
        return False
    _sesiones[token] = time.time()   # renovar
    return True

def _verificar_sesion(request: Request):
    token = request.cookies.get("nina_session")
    if not token or not _sesion_valida(token):
        raise HTTPException(status_code=401, detail="No autorizado")
    return token

# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(title="Nina Dashboard", docs_url=None, redoc_url=None)

# ─── Auth ─────────────────────────────────────────────────────────────────────

@app.get("/login", response_class=HTMLResponse)
async def login_page():
    return HTMLResponse(_LOGIN_HTML)

@app.post("/login")
async def login(request: Request):
    form = await request.form()
    user = form.get("username", "")
    pwd  = form.get("password", "")
    env  = _leer_env()
    ok_user = secrets.compare_digest(user, env.get("DASHBOARD_USER", DASHBOARD_USER))
    ok_pass = secrets.compare_digest(pwd,  env.get("DASHBOARD_PASS", DASHBOARD_PASS))
    if ok_user and ok_pass:
        token = _crear_sesion()
        resp  = RedirectResponse("/", status_code=302)
        resp.set_cookie("nina_session", token, httponly=True, samesite="lax", max_age=_SESSION_TTL)
        return resp
    return HTMLResponse(_LOGIN_HTML.replace("<!--ERROR-->",
        '<p style="color:#ff6b6b;margin-top:12px">Usuario o contraseña incorrectos</p>'))

@app.post("/logout")
async def logout(request: Request):
    token = request.cookies.get("nina_session")
    if token and token in _sesiones:
        del _sesiones[token]
    resp = RedirectResponse("/login", status_code=302)
    resp.delete_cookie("nina_session")
    return resp

@app.get("/", response_class=HTMLResponse)
async def index(token: str = Depends(_verificar_sesion)):
    return HTMLResponse(_DASHBOARD_HTML)

# ─── API: Estado del sistema ──────────────────────────────────────────────────

@app.get("/api/estado")
async def api_estado(token: str = Depends(_verificar_sesion)):
    # Nina corriendo
    nina_pid = None
    try:
        r = subprocess.run(["pgrep", "-f", "nina.py"], capture_output=True, text=True)
        nina_pid = r.stdout.strip() or None
    except Exception:
        pass

    # Qwen corriendo
    qwen_activo = False
    try:
        r = subprocess.run(["pgrep", "-f", "llama-server"], capture_output=True, text=True)
        qwen_activo = bool(r.stdout.strip())
    except Exception:
        pass

    # Internet
    import socket
    internet = False
    try:
        socket.setdefaulttimeout(2)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("8.8.8.8", 53))
        internet = True
    except Exception:
        pass

    # IP local
    ip_local = "desconocida"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip_local = s.getsockname()[0]
        s.close()
    except Exception:
        pass

    # Modelo activo
    env = _leer_env()
    modo = "online (OpenRouter)" if internet else "offline (Qwen local)"

    return {
        "nina_corriendo": nina_pid is not None,
        "nina_pid":       nina_pid,
        "qwen_activo":    qwen_activo,
        "internet":       internet,
        "modo":           modo,
        "ip_local":       ip_local,
        "hora":           datetime.now().strftime("%H:%M:%S"),
        "fecha":          datetime.now().strftime("%d/%m/%Y"),
    }

# ─── API: Configuración ───────────────────────────────────────────────────────

@app.get("/api/config")
async def api_config_get(token: str = Depends(_verificar_sesion)):
    env = _leer_env()
    # No exponer contraseñas completas
    return {
        "OR_API_KEY":           _mask(env.get("OR_API_KEY", "")),
        "HA_URL":               env.get("HA_URL", ""),
        "HA_TOKEN":             _mask(env.get("HA_TOKEN", "")),
        "HA_MONITOR_INTERVAL":  env.get("HA_MONITOR_INTERVAL", "10"),
        "HA_ANOMALY_TOLERANCE": env.get("HA_ANOMALY_TOLERANCE", "45"),
        "HA_MIN_DIAS":          env.get("HA_MIN_DIAS", "3"),
        "HA_POLLING_INTERVAL":  env.get("HA_POLLING_INTERVAL", "300"),
        "DASHBOARD_USER":       env.get("DASHBOARD_USER", "admin"),
    }

@app.post("/api/config")
async def api_config_set(request: Request, token: str = Depends(_verificar_sesion)):
    data = await request.json()
    env  = _leer_env()
    campos_permitidos = {
        "OR_API_KEY", "HA_URL", "HA_TOKEN",
        "HA_MONITOR_INTERVAL", "HA_ANOMALY_TOLERANCE",
        "HA_MIN_DIAS", "HA_POLLING_INTERVAL",
        "DASHBOARD_USER", "DASHBOARD_PASS",
    }
    for k, v in data.items():
        if k in campos_permitidos and v and not v.startswith("***"):
            env[k] = str(v).strip()
    _escribir_env(env)
    return {"ok": True, "mensaje": "Configuración guardada. Reinicia Nina para aplicar cambios."}

def _mask(valor: str) -> str:
    if len(valor) <= 8:
        return "***"
    return valor[:4] + "***" + valor[-4:]

# ─── API: Perfil ──────────────────────────────────────────────────────────────

@app.get("/api/perfil")
async def api_perfil_get(token: str = Depends(_verificar_sesion)):
    con  = sqlite3.connect(DB_PATH)
    rows = con.execute("SELECT key, value, updated_at FROM user_profile ORDER BY key").fetchall()
    con.close()
    return [{"key": r[0], "value": r[1], "updated_at": r[2]} for r in rows]

@app.post("/api/perfil")
async def api_perfil_set(request: Request, token: str = Depends(_verificar_sesion)):
    data = await request.json()
    key  = data.get("key", "").strip().lower()
    val  = data.get("value", "").strip()
    if not key or not val:
        raise HTTPException(400, "key y value requeridos")
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        INSERT INTO user_profile (key, value, updated_at)
        VALUES (?, ?, datetime('now'))
        ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
    """, (key, val))
    con.commit(); con.close()
    return {"ok": True}

@app.delete("/api/perfil/{key}")
async def api_perfil_delete(key: str, token: str = Depends(_verificar_sesion)):
    con = sqlite3.connect(DB_PATH)
    con.execute("DELETE FROM user_profile WHERE key=?", (key,))
    con.commit(); con.close()
    return {"ok": True}

# ─── API: Recordatorios ───────────────────────────────────────────────────────

@app.get("/api/recordatorios")
async def api_recordatorios(token: str = Depends(_verificar_sesion)):
    con  = sqlite3.connect(DB_PATH)
    rows = con.execute("""
        SELECT id, texto, trigger_type, trigger_data, repeat,
               active, con_confirmacion, intentos, cumplido, created_at
        FROM reminders ORDER BY id DESC
    """).fetchall()
    con.close()
    cols = ["id","texto","trigger_type","trigger_data","repeat",
            "active","con_confirmacion","intentos","cumplido","created_at"]
    return [dict(zip(cols, r)) for r in rows]

@app.delete("/api/recordatorios/{rid}")
async def api_recordatorio_delete(rid: int, token: str = Depends(_verificar_sesion)):
    con = sqlite3.connect(DB_PATH)
    con.execute("UPDATE reminders SET active=0 WHERE id=?", (rid,))
    con.commit(); con.close()
    return {"ok": True}

# ─── API: Conversaciones ──────────────────────────────────────────────────────

@app.get("/api/conversaciones")
async def api_conversaciones(token: str = Depends(_verificar_sesion)):
    con  = sqlite3.connect(DB_PATH)
    rows = con.execute("""
        SELECT id, summary, created_at FROM conversations ORDER BY id DESC LIMIT 50
    """).fetchall()
    con.close()
    return [{"id": r[0], "summary": r[1], "created_at": r[2]} for r in rows]

# ─── API: Dispositivos y rutinas ──────────────────────────────────────────────

@app.get("/api/dispositivos")
async def api_dispositivos(token: str = Depends(_verificar_sesion)):
    con  = sqlite3.connect(DB_PATH)
    rows = con.execute("""
        SELECT dc.id, dc.name, dc.entity_id,
               COUNT(ds.id)                              AS total_sesiones,
               COUNT(ds.duracion_min)                    AS sesiones_completas,
               ROUND(AVG(ds.hora_inicio), 2)             AS hora_promedio,
               ROUND(AVG(ds.duracion_min), 1)            AS duracion_promedio,
               MAX(ds.ts_inicio)                         AS ultimo_uso
        FROM device_catalog dc
        LEFT JOIN device_sessions ds ON dc.id = ds.device_id
        GROUP BY dc.id ORDER BY total_sesiones DESC
    """).fetchall()
    con.close()
    cols = ["id","name","entity_id","total_sesiones","sesiones_completas",
            "hora_promedio","duracion_promedio","ultimo_uso"]
    return [dict(zip(cols, r)) for r in rows]

@app.get("/api/dispositivos/{device_id}/sesiones")
async def api_sesiones(device_id: int, token: str = Depends(_verificar_sesion)):
    con  = sqlite3.connect(DB_PATH)
    rows = con.execute("""
        SELECT id, state, ts_inicio, ts_fin, duracion_min,
               hora_inicio, dia_semana, es_finde, es_excepcion
        FROM device_sessions WHERE device_id=?
        ORDER BY id DESC LIMIT 100
    """, (device_id,)).fetchall()
    con.close()
    cols = ["id","state","ts_inicio","ts_fin","duracion_min",
            "hora_inicio","dia_semana","es_finde","es_excepcion"]
    return [dict(zip(cols, r)) for r in rows]

@app.get("/api/anomalias")
async def api_anomalias(token: str = Depends(_verificar_sesion)):
    con  = sqlite3.connect(DB_PATH)
    rows = con.execute("""
        SELECT a.id, dc.name, a.tipo, a.exceso_min, a.resolucion, a.ts
        FROM ml_anomalias a
        JOIN device_catalog dc ON a.device_id = dc.id
        ORDER BY a.id DESC LIMIT 50
    """).fetchall()
    con.close()
    cols = ["id","dispositivo","tipo","exceso_min","resolucion","ts"]
    return [dict(zip(cols, r)) for r in rows]

# ─── API: Control Nina ────────────────────────────────────────────────────────

@app.post("/api/nina/reiniciar")
async def api_reiniciar(token: str = Depends(_verificar_sesion)):
    try:
        subprocess.run(["systemctl", "restart", "nina"], check=True)
        return {"ok": True, "mensaje": "Nina reiniciada"}
    except Exception as e:
        return {"ok": False, "mensaje": str(e)}

# ─── HTML ─────────────────────────────────────────────────────────────────────

_LOGIN_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nina — Login</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600&display=swap');
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#0a0a0f;color:#c8c8d4;font-family:'Rajdhani',sans-serif;
       min-height:100vh;display:flex;align-items:center;justify-content:center}
  .card{background:#111118;border:1px solid #2a2a3a;padding:48px 40px;width:360px;
        box-shadow:0 0 40px rgba(120,80,255,0.08)}
  h1{font-family:'Share Tech Mono',monospace;font-size:28px;color:#a78bfa;
     letter-spacing:4px;margin-bottom:8px}
  p.sub{font-size:13px;color:#555;margin-bottom:32px;letter-spacing:1px}
  label{display:block;font-size:12px;letter-spacing:2px;color:#666;margin-bottom:6px;margin-top:20px}
  input{width:100%;background:#0d0d14;border:1px solid #2a2a3a;color:#c8c8d4;
        padding:12px 14px;font-family:'Share Tech Mono',monospace;font-size:14px;outline:none}
  input:focus{border-color:#7c3aed}
  button{width:100%;margin-top:28px;background:#7c3aed;color:#fff;border:none;
         padding:14px;font-family:'Rajdhani',sans-serif;font-size:16px;
         font-weight:600;letter-spacing:2px;cursor:pointer}
  button:hover{background:#6d28d9}
</style>
</head>
<body>
<div class="card">
  <h1>NINA</h1>
  <p class="sub">PANEL DE CONTROL</p>
  <form method="post" action="/login">
    <label>USUARIO</label>
    <input type="text" name="username" autocomplete="username">
    <label>CONTRASEÑA</label>
    <input type="password" name="password" autocomplete="current-password">
    <button type="submit">ENTRAR</button>
  </form>
  <!--ERROR-->
</div>
</body>
</html>"""

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nina — Dashboard</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;500;600;700&display=swap');
  *{box-sizing:border-box;margin:0;padding:0}
  :root{
    --bg:#0a0a0f; --bg2:#111118; --bg3:#16161f;
    --border:#2a2a3a; --accent:#7c3aed; --accent2:#a78bfa;
    --green:#22c55e; --red:#ef4444; --yellow:#eab308;
    --text:#c8c8d4; --muted:#555;
  }
  body{background:var(--bg);color:var(--text);font-family:'Rajdhani',sans-serif;min-height:100vh}
  /* Layout */
  .topbar{background:var(--bg2);border-bottom:1px solid var(--border);
          padding:0 24px;height:56px;display:flex;align-items:center;justify-content:space-between}
  .topbar h1{font-family:'Share Tech Mono',monospace;font-size:20px;color:var(--accent2);letter-spacing:4px}
  .topbar .right{display:flex;align-items:center;gap:16px}
  .topbar .hora{font-family:'Share Tech Mono',monospace;font-size:13px;color:var(--muted)}
  .logout-btn{background:none;border:1px solid var(--border);color:var(--muted);
              padding:6px 14px;cursor:pointer;font-family:'Rajdhani',sans-serif;font-size:13px;
              letter-spacing:1px}
  .logout-btn:hover{border-color:var(--accent);color:var(--accent2)}
  .container{max-width:1400px;margin:0 auto;padding:24px}
  /* Tabs */
  .tabs{display:flex;gap:2px;margin-bottom:24px;border-bottom:1px solid var(--border)}
  .tab{padding:10px 20px;background:none;border:none;color:var(--muted);cursor:pointer;
       font-family:'Rajdhani',sans-serif;font-size:15px;font-weight:600;letter-spacing:1px;
       border-bottom:2px solid transparent;margin-bottom:-1px}
  .tab:hover{color:var(--text)}
  .tab.active{color:var(--accent2);border-bottom-color:var(--accent)}
  .panel{display:none}.panel.active{display:block}
  /* Cards */
  .cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:16px;margin-bottom:24px}
  .card{background:var(--bg2);border:1px solid var(--border);padding:20px}
  .card .label{font-size:11px;letter-spacing:2px;color:var(--muted);margin-bottom:8px}
  .card .value{font-family:'Share Tech Mono',monospace;font-size:22px;color:var(--text)}
  .card .value.ok{color:var(--green)}
  .card .value.err{color:var(--red)}
  .card .value.warn{color:var(--yellow)}
  /* Tablas */
  .section{background:var(--bg2);border:1px solid var(--border);margin-bottom:20px}
  .section-header{padding:14px 20px;border-bottom:1px solid var(--border);
                  display:flex;align-items:center;justify-content:space-between}
  .section-header h2{font-size:14px;letter-spacing:2px;color:var(--accent2);font-weight:600}
  .section-body{padding:20px}
  table{width:100%;border-collapse:collapse;font-size:14px}
  th{text-align:left;font-size:11px;letter-spacing:2px;color:var(--muted);
     padding:8px 12px;border-bottom:1px solid var(--border);font-weight:400}
  td{padding:10px 12px;border-bottom:1px solid #1a1a24;vertical-align:top}
  tr:last-child td{border-bottom:none}
  tr:hover td{background:#13131c}
  .badge{display:inline-block;padding:2px 8px;font-size:11px;letter-spacing:1px;font-weight:600}
  .badge.on{background:#14532d;color:var(--green)}
  .badge.off{background:#1f1f2e;color:var(--muted)}
  .badge.activo{background:#2e1065;color:var(--accent2)}
  .badge.cumplido{background:#14532d;color:var(--green)}
  .badge.cancelado{background:#3f1f1f;color:var(--red)}
  /* Formularios */
  .form-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
  .form-group{display:flex;flex-direction:column;gap:6px}
  .form-group label{font-size:11px;letter-spacing:2px;color:var(--muted)}
  .form-group input{background:var(--bg3);border:1px solid var(--border);color:var(--text);
                    padding:10px 12px;font-family:'Share Tech Mono',monospace;font-size:13px;outline:none}
  .form-group input:focus{border-color:var(--accent)}
  .form-group .hint{font-size:11px;color:var(--muted);font-style:italic}
  .btn{padding:10px 20px;border:none;cursor:pointer;font-family:'Rajdhani',sans-serif;
       font-size:14px;font-weight:600;letter-spacing:1px}
  .btn-primary{background:var(--accent);color:#fff}
  .btn-primary:hover{background:#6d28d9}
  .btn-danger{background:#7f1d1d;color:#fca5a5}
  .btn-danger:hover{background:#991b1b}
  .btn-sm{padding:5px 12px;font-size:12px}
  .msg{padding:10px 14px;margin-top:12px;font-size:13px;font-family:'Share Tech Mono',monospace}
  .msg.ok{background:#14532d;color:var(--green)}
  .msg.err{background:#3f1f1f;color:var(--red)}
  /* Perfil */
  .perfil-item{display:flex;align-items:center;gap:12px;padding:10px 0;
               border-bottom:1px solid #1a1a24}
  .perfil-key{font-family:'Share Tech Mono',monospace;font-size:13px;
              color:var(--accent2);min-width:160px}
  .perfil-val{flex:1;font-size:14px}
  .perfil-edit{background:var(--bg3);border:1px solid var(--border);color:var(--text);
               padding:6px 10px;font-family:'Share Tech Mono',monospace;font-size:13px;
               flex:1;outline:none}
  /* Add perfil */
  .add-row{display:flex;gap:10px;margin-top:16px}
  .add-row input{background:var(--bg3);border:1px solid var(--border);color:var(--text);
                 padding:9px 12px;font-family:'Share Tech Mono',monospace;font-size:13px;outline:none}
  .add-row input:focus{border-color:var(--accent)}
  /* Gráfica simple */
  .mini-bar{height:6px;background:var(--accent);display:inline-block;
            vertical-align:middle;opacity:0.8;min-width:2px}
  /* Spinner */
  .loading{color:var(--muted);font-family:'Share Tech Mono',monospace;
           font-size:13px;padding:20px;text-align:center}
  /* Responsive */
  @media(max-width:768px){
    .form-grid{grid-template-columns:1fr}
    .cards{grid-template-columns:1fr 1fr}
  }
</style>
</head>
<body>

<div class="topbar">
  <h1>NINA</h1>
  <div class="right">
    <span class="hora" id="reloj">--:--:--</span>
    <form method="post" action="/logout" style="display:inline">
      <button class="logout-btn" type="submit">SALIR</button>
    </form>
  </div>
</div>

<div class="container">
  <div class="tabs">
    <button class="tab active" onclick="cambiarTab('estado')">ESTADO</button>
    <button class="tab" onclick="cambiarTab('config')">CONFIGURACIÓN</button>
    <button class="tab" onclick="cambiarTab('perfil')">PERFIL</button>
    <button class="tab" onclick="cambiarTab('dispositivos')">DISPOSITIVOS</button>
    <button class="tab" onclick="cambiarTab('recordatorios')">RECORDATORIOS</button>
    <button class="tab" onclick="cambiarTab('conversaciones')">CONVERSACIONES</button>
    <button class="tab" onclick="cambiarTab('anomalias')">ANOMALÍAS</button>
  </div>

  <!-- ── ESTADO ── -->
  <div id="panel-estado" class="panel active">
    <div class="cards" id="cards-estado">
      <div class="card"><div class="label">CARGANDO...</div></div>
    </div>
    <div class="section">
      <div class="section-header">
        <h2>CONTROL</h2>
      </div>
      <div class="section-body" style="display:flex;gap:12px;flex-wrap:wrap">
        <button class="btn btn-primary" onclick="reiniciarNina()">REINICIAR NINA</button>
      </div>
      <div id="msg-control"></div>
    </div>
  </div>

  <!-- ── CONFIGURACIÓN ── -->
  <div id="panel-config" class="panel">
    <div class="section">
      <div class="section-header"><h2>API Y CONEXIONES</h2></div>
      <div class="section-body">
        <div class="form-grid" id="form-config">
          <div class="loading">Cargando...</div>
        </div>
        <div style="margin-top:20px">
          <button class="btn btn-primary" onclick="guardarConfig()">GUARDAR CAMBIOS</button>
        </div>
        <div id="msg-config"></div>
      </div>
    </div>
  </div>

  <!-- ── PERFIL ── -->
  <div id="panel-perfil" class="panel">
    <div class="section">
      <div class="section-header"><h2>DATOS DEL USUARIO</h2></div>
      <div class="section-body">
        <div id="lista-perfil"><div class="loading">Cargando...</div></div>
        <div class="add-row">
          <input id="new-key" placeholder="clave" style="width:150px">
          <input id="new-val" placeholder="valor" style="flex:1">
          <button class="btn btn-primary btn-sm" onclick="agregarPerfil()">AGREGAR</button>
        </div>
        <div id="msg-perfil"></div>
      </div>
    </div>
  </div>

  <!-- ── DISPOSITIVOS ── -->
  <div id="panel-dispositivos" class="panel">
    <div class="section">
      <div class="section-header"><h2>DISPOSITIVOS REGISTRADOS</h2></div>
      <div class="section-body">
        <div id="tabla-dispositivos"><div class="loading">Cargando...</div></div>
      </div>
    </div>
    <div class="section" id="seccion-sesiones" style="display:none">
      <div class="section-header">
        <h2 id="titulo-sesiones">SESIONES</h2>
        <button class="btn btn-sm" onclick="cerrarSesiones()" style="background:var(--bg3);color:var(--muted);border:1px solid var(--border)">CERRAR</button>
      </div>
      <div class="section-body">
        <div id="tabla-sesiones"></div>
      </div>
    </div>
  </div>

  <!-- ── RECORDATORIOS ── -->
  <div id="panel-recordatorios" class="panel">
    <div class="section">
      <div class="section-header"><h2>RECORDATORIOS</h2></div>
      <div class="section-body">
        <div id="tabla-recordatorios"><div class="loading">Cargando...</div></div>
      </div>
    </div>
  </div>

  <!-- ── CONVERSACIONES ── -->
  <div id="panel-conversaciones" class="panel">
    <div class="section">
      <div class="section-header"><h2>HISTORIAL DE CONVERSACIONES</h2></div>
      <div class="section-body">
        <div id="tabla-conversaciones"><div class="loading">Cargando...</div></div>
      </div>
    </div>
  </div>

  <!-- ── ANOMALÍAS ── -->
  <div id="panel-anomalias" class="panel">
    <div class="section">
      <div class="section-header"><h2>ANOMALÍAS REGISTRADAS</h2></div>
      <div class="section-body">
        <div id="tabla-anomalias"><div class="loading">Cargando...</div></div>
      </div>
    </div>
  </div>
</div>

<script>
// ── Utilidades ──────────────────────────────────────────────────────────────
async function api(url, opts={}) {
  const r = await fetch(url, opts);
  if (r.status === 401) { location.href = '/login'; return null; }
  return r.json();
}

function showMsg(id, texto, tipo='ok') {
  const el = document.getElementById(id);
  if (!el) return;
  el.innerHTML = `<div class="msg ${tipo}">${texto}</div>`;
  setTimeout(() => el.innerHTML = '', 4000);
}

function hhmm(hora_float) {
  if (hora_float == null) return '—';
  const h = Math.floor(hora_float);
  const m = Math.round((hora_float % 1) * 60);
  return `${String(h).padStart(2,'0')}:${String(m).padStart(2,'0')}`;
}

function dias_nombre(d) {
  return ['Lun','Mar','Mié','Jue','Vie','Sáb','Dom'][d] || d;
}

// ── Reloj ────────────────────────────────────────────────────────────────────
function actualizarReloj() {
  const now = new Date();
  document.getElementById('reloj').textContent =
    now.toTimeString().slice(0,8);
}
setInterval(actualizarReloj, 1000);
actualizarReloj();

// ── Tabs ─────────────────────────────────────────────────────────────────────
const _cargado = {};
function cambiarTab(nombre) {
  document.querySelectorAll('.tab').forEach((t,i) => {
    const tabs = ['estado','config','perfil','dispositivos','recordatorios','conversaciones','anomalias'];
    t.classList.toggle('active', tabs[i] === nombre);
  });
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.getElementById('panel-' + nombre).classList.add('active');
  if (!_cargado[nombre]) { cargar(nombre); _cargado[nombre] = true; }
}

function cargar(nombre) {
  if (nombre === 'estado')         cargarEstado();
  if (nombre === 'config')         cargarConfig();
  if (nombre === 'perfil')         cargarPerfil();
  if (nombre === 'dispositivos')   cargarDispositivos();
  if (nombre === 'recordatorios')  cargarRecordatorios();
  if (nombre === 'conversaciones') cargarConversaciones();
  if (nombre === 'anomalias')      cargarAnomalias();
}

// Cargar estado al inicio
cargar('estado');
setInterval(() => { if (_cargado['estado']) cargarEstado(); }, 15000);

// ── Estado ───────────────────────────────────────────────────────────────────
async function cargarEstado() {
  const d = await api('/api/estado');
  if (!d) return;
  const cards = [
    { label: 'NINA',       value: d.nina_corriendo ? 'ACTIVA' : 'INACTIVA',
      cls: d.nina_corriendo ? 'ok' : 'err' },
    { label: 'MODO',       value: d.internet ? 'ONLINE' : 'OFFLINE',
      cls: d.internet ? 'ok' : 'warn' },
    { label: 'QWEN LOCAL', value: d.qwen_activo ? 'ACTIVO' : 'EN ESPERA',
      cls: d.qwen_activo ? 'warn' : 'off' },
    { label: 'IP LOCAL',   value: d.ip_local, cls: '' },
    { label: 'MODELO',     value: d.modo, cls: '' },
    { label: 'HORA PI',    value: d.hora, cls: '' },
  ];
  document.getElementById('cards-estado').innerHTML = cards.map(c =>
    `<div class="card">
       <div class="label">${c.label}</div>
       <div class="value ${c.cls}" style="font-size:${c.value.length > 12 ? '14px' : '18px'}">${c.value}</div>
     </div>`
  ).join('');
}

async function reiniciarNina() {
  if (!confirm('¿Reiniciar Nina?')) return;
  const d = await api('/api/nina/reiniciar', { method: 'POST' });
  if (!d) return;
  showMsg('msg-control', d.mensaje, d.ok ? 'ok' : 'err');
}

// ── Configuración ─────────────────────────────────────────────────────────────
const _configLabels = {
  OR_API_KEY:           'OpenRouter API Key',
  HA_URL:               'URL de Home Assistant',
  HA_TOKEN:             'Token de Home Assistant',
  HA_MONITOR_INTERVAL:  'Intervalo monitor (minutos)',
  HA_ANOMALY_TOLERANCE: 'Tolerancia anomalías (min)',
  HA_MIN_DIAS:          'Días mínimos para análisis',
  HA_POLLING_INTERVAL:  'Polling de estados (segundos)',
  DASHBOARD_USER:       'Usuario del dashboard',
  DASHBOARD_PASS:       'Contraseña del dashboard',
};
const _configHints = {
  OR_API_KEY:           'Empieza con sk-or-...',
  HA_URL:               'Ej: http://192.168.20.21:8123',
  HA_TOKEN:             'Token de larga duración de HA',
  HA_MONITOR_INTERVAL:  'Cada cuántos minutos se revisan anomalías estadísticas',
  HA_ANOMALY_TOLERANCE: 'Minutos de tolerancia antes de avisar anomalía',
  HA_MIN_DIAS:          'Días mínimos de historial para análisis estadístico',
  HA_POLLING_INTERVAL:  'Cada cuántos segundos se refresca el estado de HA (300 = 5 min)',
  DASHBOARD_USER:       '',
  DASHBOARD_PASS:       'Dejar vacío para no cambiar',
};

async function cargarConfig() {
  const d = await api('/api/config');
  if (!d) return;
  const html = Object.entries(_configLabels).map(([k, label]) => `
    <div class="form-group">
      <label>${label}</label>
      <input id="cfg-${k}" value="${d[k] || ''}" placeholder="${_configHints[k] || ''}">
      ${_configHints[k] ? `<span class="hint">${_configHints[k]}</span>` : ''}
    </div>
  `).join('');
  document.getElementById('form-config').innerHTML = html;
}

async function guardarConfig() {
  const data = {};
  Object.keys(_configLabels).forEach(k => {
    const el = document.getElementById('cfg-' + k);
    if (el) data[k] = el.value;
  });
  const d = await api('/api/config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  if (!d) return;
  showMsg('msg-config', d.mensaje, d.ok ? 'ok' : 'err');
}

// ── Perfil ────────────────────────────────────────────────────────────────────
async function cargarPerfil() {
  const d = await api('/api/perfil');
  if (!d) return;
  if (!d.length) {
    document.getElementById('lista-perfil').innerHTML =
      '<p style="color:var(--muted);font-size:13px">Sin datos guardados.</p>';
    return;
  }
  document.getElementById('lista-perfil').innerHTML = d.map(r => `
    <div class="perfil-item">
      <span class="perfil-key">${r.key}</span>
      <input class="perfil-edit" value="${r.value}" id="pval-${r.key}"
             onkeydown="if(event.key==='Enter') guardarPerfil('${r.key}')">
      <button class="btn btn-sm btn-primary" onclick="guardarPerfil('${r.key}')">✓</button>
      <button class="btn btn-sm btn-danger" onclick="borrarPerfil('${r.key}')">✕</button>
    </div>
  `).join('');
}

async function guardarPerfil(key) {
  const val = document.getElementById('pval-' + key)?.value;
  const d = await api('/api/perfil', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ key, value: val }),
  });
  if (d) showMsg('msg-perfil', `"${key}" actualizado`, 'ok');
}

async function borrarPerfil(key) {
  if (!confirm(`¿Borrar "${key}"?`)) return;
  await api(`/api/perfil/${key}`, { method: 'DELETE' });
  _cargado['perfil'] = false;
  cargarPerfil();
}

async function agregarPerfil() {
  const key = document.getElementById('new-key').value.trim();
  const val = document.getElementById('new-val').value.trim();
  if (!key || !val) return showMsg('msg-perfil', 'Completa clave y valor', 'err');
  const d = await api('/api/perfil', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ key, value: val }),
  });
  if (d) {
    document.getElementById('new-key').value = '';
    document.getElementById('new-val').value = '';
    _cargado['perfil'] = false;
    cargarPerfil();
  }
}

// ── Dispositivos ──────────────────────────────────────────────────────────────
async function cargarDispositivos() {
  const d = await api('/api/dispositivos');
  if (!d || !d.length) {
    document.getElementById('tabla-dispositivos').innerHTML =
      '<p style="color:var(--muted);font-size:13px">Sin dispositivos registrados.</p>';
    return;
  }
  const maxSes = Math.max(...d.map(x => x.total_sesiones || 0));
  document.getElementById('tabla-dispositivos').innerHTML = `
    <table>
      <tr>
        <th>DISPOSITIVO</th><th>ENTITY ID</th><th>SESIONES</th>
        <th>COMPLETAS</th><th>HORA PROM.</th><th>DURACIÓN PROM.</th>
        <th>ÚLTIMO USO</th><th></th>
      </tr>
      ${d.map(r => `
        <tr>
          <td>${r.name || '—'}</td>
          <td style="font-family:'Share Tech Mono',monospace;font-size:12px;color:var(--muted)">${r.entity_id}</td>
          <td>
            <span style="margin-right:8px">${r.total_sesiones}</span>
            <span class="mini-bar" style="width:${Math.round((r.total_sesiones/maxSes)*80)}px"></span>
          </td>
          <td>${r.sesiones_completas}</td>
          <td>${hhmm(r.hora_promedio)}</td>
          <td>${r.duracion_promedio != null ? r.duracion_promedio + ' min' : '—'}</td>
          <td style="font-size:12px;color:var(--muted)">${r.ultimo_uso ? r.ultimo_uso.slice(0,16) : '—'}</td>
          <td><button class="btn btn-sm" onclick="verSesiones(${r.id},'${r.name}')"
              style="background:var(--bg3);border:1px solid var(--border);color:var(--accent2)">SESIONES</button></td>
        </tr>
      `).join('')}
    </table>`;
}

async function verSesiones(id, nombre) {
  const d = await api(`/api/dispositivos/${id}/sesiones`);
  if (!d) return;
  document.getElementById('titulo-sesiones').textContent = `SESIONES — ${nombre}`;
  document.getElementById('seccion-sesiones').style.display = 'block';
  document.getElementById('tabla-sesiones').innerHTML = d.length ? `
    <table>
      <tr><th>INICIO</th><th>FIN</th><th>DURACIÓN</th><th>DÍA</th><th>ESTADO</th><th>EXCEP.</th></tr>
      ${d.map(r => `
        <tr>
          <td style="font-family:'Share Tech Mono',monospace;font-size:12px">${r.ts_inicio ? r.ts_inicio.slice(0,16) : '—'}</td>
          <td style="font-family:'Share Tech Mono',monospace;font-size:12px">${r.ts_fin ? r.ts_fin.slice(0,16) : '<span style="color:var(--yellow)">ABIERTA</span>'}</td>
          <td>${r.duracion_min != null ? r.duracion_min.toFixed(1) + ' min' : '—'}</td>
          <td>${dias_nombre(r.dia_semana)}</td>
          <td><span class="badge ${r.state ? 'on' : 'off'}">${r.state ? 'ON' : 'OFF'}</span></td>
          <td style="color:${r.es_excepcion ? 'var(--yellow)' : 'var(--muted)'}">${r.es_excepcion ? 'SÍ' : 'no'}</td>
        </tr>
      `).join('')}
    </table>` : '<p style="color:var(--muted);font-size:13px">Sin sesiones.</p>';
  document.getElementById('seccion-sesiones').scrollIntoView({behavior:'smooth'});
}

function cerrarSesiones() {
  document.getElementById('seccion-sesiones').style.display = 'none';
}

// ── Recordatorios ─────────────────────────────────────────────────────────────
async function cargarRecordatorios() {
  const d = await api('/api/recordatorios');
  if (!d || !d.length) {
    document.getElementById('tabla-recordatorios').innerHTML =
      '<p style="color:var(--muted);font-size:13px">Sin recordatorios.</p>';
    return;
  }
  document.getElementById('tabla-recordatorios').innerHTML = `
    <table>
      <tr><th>TEXTO</th><th>TIPO</th><th>TRIGGER</th><th>ESTADO</th><th>CONF.</th><th>INTENTOS</th><th></th></tr>
      ${d.map(r => {
        const estado = r.cumplido ? 'cumplido' : (r.active ? 'activo' : 'cancelado');
        let trigger = '—';
        try { const td = JSON.parse(r.trigger_data); trigger = JSON.stringify(td); } catch(e){}
        return `
          <tr>
            <td>${r.texto}</td>
            <td style="font-family:'Share Tech Mono',monospace;font-size:12px">${r.trigger_type}</td>
            <td style="font-family:'Share Tech Mono',monospace;font-size:11px;color:var(--muted);max-width:200px;word-break:break-all">${trigger}</td>
            <td><span class="badge ${estado}">${estado.toUpperCase()}</span></td>
            <td style="color:${r.con_confirmacion ? 'var(--accent2)' : 'var(--muted)'}">${r.con_confirmacion ? 'SÍ' : 'no'}</td>
            <td style="text-align:center">${r.intentos}</td>
            <td>${r.active && !r.cumplido
              ? `<button class="btn btn-sm btn-danger" onclick="cancelarRecordatorio(${r.id})">CANCELAR</button>`
              : ''}</td>
          </tr>`;
      }).join('')}
    </table>`;
}

async function cancelarRecordatorio(id) {
  if (!confirm('¿Cancelar este recordatorio?')) return;
  await api(`/api/recordatorios/${id}`, { method: 'DELETE' });
  _cargado['recordatorios'] = false;
  cargarRecordatorios();
}

// ── Conversaciones ────────────────────────────────────────────────────────────
async function cargarConversaciones() {
  const d = await api('/api/conversaciones');
  if (!d || !d.length) {
    document.getElementById('tabla-conversaciones').innerHTML =
      '<p style="color:var(--muted);font-size:13px">Sin conversaciones guardadas.</p>';
    return;
  }
  document.getElementById('tabla-conversaciones').innerHTML = `
    <table>
      <tr><th>#</th><th>RESUMEN</th><th>FECHA</th></tr>
      ${d.map(r => `
        <tr>
          <td style="color:var(--muted);font-family:'Share Tech Mono',monospace;font-size:12px">${r.id}</td>
          <td>${r.summary || '—'}</td>
          <td style="font-family:'Share Tech Mono',monospace;font-size:12px;color:var(--muted);white-space:nowrap">${r.created_at ? r.created_at.slice(0,16) : '—'}</td>
        </tr>
      `).join('')}
    </table>`;
}

// ── Anomalías ─────────────────────────────────────────────────────────────────
async function cargarAnomalias() {
  const d = await api('/api/anomalias');
  if (!d || !d.length) {
    document.getElementById('tabla-anomalias').innerHTML =
      '<p style="color:var(--muted);font-size:13px">Sin anomalías registradas.</p>';
    return;
  }
  const colores = { excepcion:'var(--yellow)', patron_emergente:'var(--accent2)', nuevo_patron:'var(--red)' };
  document.getElementById('tabla-anomalias').innerHTML = `
    <table>
      <tr><th>DISPOSITIVO</th><th>TIPO</th><th>EXCESO</th><th>RESOLUCIÓN</th><th>FECHA</th></tr>
      ${d.map(r => `
        <tr>
          <td>${r.dispositivo}</td>
          <td style="color:${colores[r.tipo]||'var(--text)'};font-size:13px">${r.tipo}</td>
          <td style="font-family:'Share Tech Mono',monospace">${r.exceso_min != null ? r.exceso_min.toFixed(1) + ' min' : '—'}</td>
          <td style="color:var(--muted);font-size:13px">${r.resolucion || '—'}</td>
          <td style="font-family:'Share Tech Mono',monospace;font-size:12px;color:var(--muted)">${r.ts ? r.ts.slice(0,16) : '—'}</td>
        </tr>
      `).join('')}
    </table>`;
}
</script>
</body>
</html>"""
