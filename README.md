# virtual-assistant-Raspberry-pi-5

como primer paso es instalar las librerias:

se debe tener estos 3 archivos para el funcionamiento del asistente:
- [Asistente_voz.py](./Asistente_voz.py)
- [memoria.py](./memoria.py)
- [homeassistant.py](./homeassistant.py)

Los demas codigos son pruebas por separado de cada funcion:
- [IA + TTS](./IA + TTS)
- 

----------------------------------------------------------
# Instalacion Home Asistent

# 1. Instalar Docker oficial
```python
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
newgrp docker
```
# 2. Crear carpeta de datos
```python
mkdir -p ~/homeassistant
```
# 3. Levantar HA con Docker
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
