# virtual-assistant-Raspberry-pi-5

como primer paso es instalar las librerias:

Se usa como modelo de IA Qwen, se probo con estos modelos en especifico:

# Qwen 1.5B [qwen2.5-1.5b-instruct-q4_k_m.gguf]

El modelo Qwen 1.5B en versión cuantizada a 4 bits (Q4) ofrece un buen equilibrio entre rendimiento y consumo de recursos. Puede ejecutarse en entornos locales con aproximadamente 2–4 GB de RAM, incluso sin GPU dedicada, lo que lo hace viable para equipos modestos o dispositivos edge.
En términos de inteligencia, proporciona una capacidad media: es capaz de mantener contexto, generar texto coherente y resolver tareas moderadamente complejas como scripting, automatización o asistentes conversacionales básicos. La cuantización reduce el uso de memoria y mejora la velocidad de inferencia, con una leve pérdida de precisión.

# Qwen 0.5B [qwen2.5-0.5b-instruct-q4_k_m.gguf]

El modelo Qwen 0.5B cuantizado a 4 bits está diseñado para entornos de muy bajos recursos, pudiendo ejecutarse con alrededor de 1–2 GB de RAM. Es ideal para dispositivos embebidos o proyectos donde la eficiencia es crítica.
Su nivel de inteligencia es básico, adecuado para tareas simples como ejecución de comandos, respuestas cortas o automatización ligera. Aunque su capacidad de razonamiento y contexto es limitada frente a modelos más grandes, su bajo consumo lo convierte en una excelente opción para soluciones rápidas y ligeras en hardware restringido.


### Asistente V1 LOCAL
- [Asistente_voz.py](./V1/Asistente_voz.py)
- [memoria.py](./V1/memoria.py)
- [homeassistant.py](./V1/homeassistant.py)
- [ML_rutinas.py](./V1/ML_rutinas.py)
- [.env/nina](~/.env_nina)

### Asistente V2 HIBRIDO (openrouter) 
se debe tener estos archivos para el funcionamiento del asistente:
e debe revisar en [https://openrouter.ai] los modelos gratis disponibles, en este caso se utilizo: deepseek/deepseek-v4-flash:free
- [Asistente_voz.py](./V2_Hibrido/Asistente_voz.py)
- [memoria.py](./V2_Hibrido/memoria.py)
- [homeassistant.py](./V2_Hibrido/homeassistant.py)
- [.env/nina](~/.env_nina)
- [ML_rutinas.py](./V2_Hibrido/ML_rutinas.py)

junto con las respectivas carpetas de cada modulo:
- llama.cpp
- whisper.cpp
- asistente_env
- models [modelos de qwen 2.5]

# Resumen Tecnico del Asistente:

### Detección de voz (Speech-to-Text)

Whisper.cpp — modelo ggml-base.bin

### Detección de actividad de voz (VAD)
 
 WebRTC VAD — librería webrtcvad

### Síntesis de voz (Text-to-Speech)
 
 Pico2Wave — voz es-ES

### Modelo de lenguaje (LLM)
 
 Qwen 2.5 1.5B — archivo qwen2.5-1.5b-instruct-q4_k_m.gguf

### Pipeline de reconocimiento (sin IA)
 
 Antes de llegar al LLM, el código tiene un sistema híbrido de comandos directos que responde al instante para: hora, fecha, clima, calculadora, recordatorios, y control de dispositivos HA — sin       gastar recursos del modelo.

Los demas codigos son pruebas por separado de cada funcion
----------------------------------------------------------
para la configuracion de audio:
/etc/asound.conf
```python
# Reproduccion -> MAX98357A (parlante)
pcm.!default {
    type asym
    playback.pcm "parlante"
    capture.pcm "microfono"
}

pcm.parlante {
    type plug
    slave.pcm "hw:MAX98357A,0"
}

pcm.microfono {
    type plug
    slave.pcm "hw:Device,0"
}

ctl.!default {
    type hw
    card MAX98357A
}
```
----------------------------------------------------------
# Instalacion Home Asistent

1. Instalar Docker oficial
```python
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
newgrp docker
```
2. Crear carpeta de datos
```python
mkdir -p ~/homeassistant
```
3. Levantar HA con Docker
```python
docker run -d \
  --name homeassistant \
  --privileged \
  --restart=unless-stopped \
  -e TZ=America/Bogota \
  -v ~/homeassistant:/config \
  -v /run/dbus:/run/dbus:ro \
  --network=host \
  ghcr.io/home-assistant/home-assistant:stable
```

----------------------------------------------------------

# configurar el inicio automatico del asistente

1. Crear el archivo de servicio:
```python
sudo nano /etc/systemd/system/nina.service
```
2. Pega esto adentro
```python
[Unit]
Description=Asistente Nina
After=network.target sound.target

[Service]
Type=simple
User=juan
WorkingDirectory=/home/juan
ExecStart=/home/juan/asistente_env/bin/python /home/juan/asistente_voz.py
Restart=on-failure
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```
3. Guarda y activa el servicio:
```python
# Recargar systemd para que vea el archivo nuevo
sudo systemctl daemon-reload

# Activar para que inicie solo al encender
sudo systemctl enable nina.service

# Iniciarlo ahora mismo para probar
sudo systemctl start nina.service
```
4. Comandos útiles del día a día:
```python
# Ver si está corriendo y los últimos logs
sudo systemctl status nina.service

# Ver logs en tiempo real (útil para depurar)
journalctl -u nina.service -f

# Reiniciar manualmente
sudo systemctl restart nina.service

# Detenerlo
sudo systemctl stop nina.service

# Desactivar el inicio automático
sudo systemctl disable nina.service
```
