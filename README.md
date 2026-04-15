# 🐱 Scuba Cat: AI Gesture Motion Detector

¡Conviértete en el guardaespaldas del famoso gatito boxeador! Este proyecto utiliza **Visión Artificial** y **Deep Learning** para detectar movimientos rítmicos de boxeo en tiempo real. Cuando el sistema detecta que estás imitando los ganchos del "Scuba Cat", el gatito aparece en pantalla y la música comienza a sonar.

## 🚀 Características
- **Detección de Pose en Tiempo Real:** Utiliza MediaPipe para trackear articulaciones (hombros, codos y muñecas).
- **Algoritmo FastDTW:** Comparación rítmica de secuencias temporales; no importa si lo haces lento o rápido, el sistema entiende el patrón del movimiento.
- **Efecto Chroma Key:** El video del gato se integra sobre tu cámara eliminando el fondo verde automáticamente.
- **Audio Sincronizado:** Música interactiva que se activa/desactiva según tu movimiento.

## 🛠️ Stack Tecnológico
* **Lenguaje:** Python 3.10+
* **Librerías Principales:** * `OpenCV`: Procesamiento de video.
    * `MediaPipe`: Estimación de pose humana.
    * `FastDTW`: Alineación temporal dinámica de gestos.
    * `Pygame`: Motor de audio de baja latencia.

## 📂 Estructura del Proyecto
```text
.
├── assets/
│   ├── scuba_cat.mp4    # Video de referencia (Green Screen)
│   └── scuba_audio.mp3  # Audio del meme
├── main.py              # Lógica de ejecución y loop principal
├── utils.py             # Procesamiento de imagen y landmarks
├── requirements.txt     # Dependencias del sistema
└── .gitignore           # Archivos excluidos
```

## ⚙️ Instalación y Uso

Sigue estos pasos para configurar el entorno localmente:

### 1. Clonar el repositorio
```bash
git clone [https://github.com/tu-usuario/scuba_cat.git](https://github.com/tu-usuario/scuba_cat.git)
cd scuba_cat
```

### 2. Configurar el Entorno Virtual
Es fundamental usar un entorno virtual para evitar conflictos con versiones globales de MediaPipe o NumPy.

PowerShell
# Crear el entorno
```python -m venv env```


# Activar el entorno (Windows)
```.\env\Scripts\activate```

# Activar el entorno (Mac/Linux)
```source env/bin/activate```

### 3. Instalar Dependencias
El archivo requirements.txt ya incluye las versiones específicas necesarias para la compatibilidad entre MediaPipe y NumPy.

```bash
pip install -r requirements.txt
```

### 4. Ejecución
Asegúrate de tener tu webcam disponible y los archivos en la carpeta assets/.

```bash
python main.py
```