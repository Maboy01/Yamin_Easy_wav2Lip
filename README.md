# Yamin Easy-Wav2Lip

Fork de [Easy-Wav2Lip v8.3](https://github.com/anothermartz/Easy-Wav2Lip) con una guía de instalación probada para **Windows 11 + NVIDIA RTX serie 50xx (CUDA 12.8)** usando Miniconda.

## Qué hace

Sincroniza los labios de un video `.mp4` con un audio `.wav` usando IA. La cara en el video moverá la boca para coincidir con el audio.

3 modos de calidad:
| Modo | Descripción |
|------|-------------|
| **Fast** | Solo Wav2Lip — más rápido |
| **Improved** | Wav2Lip + máscara difuminada alrededor de la boca — predeterminado |
| **Enhanced** | Wav2Lip + máscara + mejora facial GFPGAN — mejor calidad, más lento |

---

## Instalación (Windows 11 + RTX 50xx, CUDA 12.8)

> Probado en: Windows 11, RTX 5060 8GB, Python 3.10, CUDA 12.8 / Driver 595.97

### Paso 1 — Prerequisitos

**1.1 Miniconda**
- Descargar de: https://docs.anaconda.com/miniconda/ (Windows 64-bit `.exe`)
- Durante la instalación: marcar **"Add Miniconda to PATH"**

**1.2 CUDA Toolkit 12.8**
- Descargar de: https://developer.nvidia.com/cuda-12-8-0-download-archive
- Seleccionar: Windows > x86_64 > 11 > exe (local)
- Elegir instalación **Custom**, marcar solo el árbol **CUDA** — desmarcar Display Driver, HD Audio, PhysX, GeForce Experience (el driver existente es más nuevo)

**1.3 Git**
- Descargar de: https://git-scm.com/download/win — opciones por defecto

**1.4 FFmpeg**
- Instalar via winget — **NO usar `conda install ffmpeg`** (genera conflictos de DLL):
```
winget install ffmpeg
```

---

### Paso 2 — Crear entorno Conda

Abrir **Anaconda Prompt** y ejecutar:

```bash
# Aceptar términos de conda (requerido en conda 26.x)
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2

# Crear entorno
conda create -n wav2lip python=3.10 -y
conda activate wav2lip
```

---

### Paso 3 — Instalar PyTorch con CUDA 12.8

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Verificar que detecta la GPU:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
# Resultado esperado: True / NVIDIA GeForce RTX 5060
```

---

### Paso 4 — Instalar dlib via conda-forge

> **NO usar `pip install dlib`** — fallará porque pip intenta compilarlo desde el código fuente y CMake moderno eliminó compatibilidad con la versión antigua que usa dlib.

```bash
conda install -c conda-forge dlib -y
```

---

### Paso 5 — Clonar este repositorio

```bash
cd C:\
mkdir wav2lip_project
cd wav2lip_project
git clone https://github.com/Maboy01/Yamin_Easy_wav2Lip.git Easy-Wav2Lip
cd Easy-Wav2Lip
```

---

### Paso 6 — Instalar dependencias (sin dlib ni torch)

> **NO ejecutar `pip install -r requirements.txt` directamente** — intentará reinstalar dlib desde el código fuente (falla) e instalará la versión incorrecta de PyTorch (cu121 en vez de cu128).

Instalar el resto manualmente:

```bash
pip install basicsr==1.4.2 batch-face==1.4.0 facexlib==0.3.0 gdown==4.7.1 gfpgan==1.3.8 imageio-ffmpeg==0.4.9 importlib-metadata==6.8.0 ipython==8.16.1 librosa==0.10.1 moviepy==1.0.3 numpy==1.26.1 opencv-python==4.9.0.80 scipy==1.11.3
```

---

### Paso 7 — Aplicar parches de compatibilidad

`basicsr 1.4.2` usa APIs antiguas de numpy y torchvision que fueron eliminadas en versiones modernas. Hay que parchear dos archivos manualmente.

**Parche 1 — `basicsr/utils/diffjpeg.py`**

Ubicar el archivo en:
```
<ruta-miniconda>\envs\wav2lip\Lib\site-packages\basicsr\utils\diffjpeg.py
```

Alrededor de la línea 19, cambiar:
```python
# ANTES
y_table = nn.Parameter(torch.from_numpy(y_table))
c_table = nn.Parameter(torch.from_numpy(c_table))

# DESPUÉS
y_table = nn.Parameter(torch.tensor(y_table.astype(float), dtype=torch.float32))
c_table = nn.Parameter(torch.tensor(c_table.astype(float), dtype=torch.float32))
```

**Parche 2 — `basicsr/data/degradations.py`**

Ubicar el archivo en:
```
<ruta-miniconda>\envs\wav2lip\Lib\site-packages\basicsr\data\degradations.py
```

Alrededor de la línea 8, cambiar:
```python
# ANTES
from torchvision.transforms.functional_tensor import rgb_to_grayscale

# DESPUÉS
from torchvision.transforms.functional import rgb_to_grayscale
```

---

### Paso 8 — Descargar modelos

```bash
python install.py
```

Esto descarga automáticamente (~1.4 GB en total):
- `Wav2Lip_GAN.pth` (416 MB)
- `Wav2Lip.pth` (416 MB)
- `GFPGANv1.4.pth` (332 MB)
- `detection_Resnet50_Final.pth` (104 MB)
- `parsing_parsenet.pth` (81 MB)
- `shape_predictor_68_face_landmarks_GTX.dat` (63 MB)

---

## Uso

### GUI (recomendado)

```bash
conda activate wav2lip
cd C:\wav2lip_project\Easy-Wav2Lip
python GUI.py
```

Abre una ventana donde seleccionas el video y el audio con botones.

### Línea de comandos

```bash
conda activate wav2lip
cd C:\wav2lip_project\Easy-Wav2Lip
python run.py -video_file "tu_video.mp4" -vocal_file "tu_audio.wav"
```

El resultado se guarda en la misma carpeta que el video de entrada.

### Requisitos del video y audio

**Video:**
- Formato: `.mp4` (h264)
- Debe tener una cara humana real en **todos los frames** — no sirven caricaturas ni animaciones
- La cara debe ser visible y preferiblemente de frente
- Para la primera prueba usa un clip corto (menos de 30 segundos, menos de 720p)

**Audio:**
- Formato: `.wav` (`.mp3` también funciona)
- Misma duración que el video

---

## Configuración de calidad

Editar `config.ini` antes de ejecutar:

```ini
quality = Improved
# Opciones: Fast | Improved | Enhanced
```

---

## Errores conocidos y soluciones

| Error | Causa | Solución |
|-------|-------|----------|
| `gdk_pixbuf DLL not found` | ffmpeg instalado via conda | `conda remove ffmpeg` y luego `winget install ffmpeg` |
| `TypeError: expected np.ndarray` en diffjpeg.py | basicsr 1.4.2 incompatible con numpy moderno | Aplicar Parche 1 del Paso 7 |
| `ModuleNotFoundError: torchvision.transforms.functional_tensor` | API eliminada en torchvision moderno | Aplicar Parche 2 del Paso 7 |
| `Face not detected` | No hay cara humana en el video, o es muy pequeña | Usar un primer plano de una persona real |
| `dlib failed to build wheel` | Incompatibilidad de versiones de CMake | Instalar con `conda install -c conda-forge dlib` |

---

## Versiones probadas

| Paquete | Versión |
|---------|---------|
| Python | 3.10.20 |
| torch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| torchaudio | 2.11.0+cu128 |
| numpy | 1.26.1 |
| opencv-python | 4.9.0.80 |
| dlib | 20.0.0 (conda-forge) |
| basicsr | 1.4.2 (parcheado) |
| gfpgan | 1.3.8 |
| CUDA Toolkit | 12.8 |
| Driver GPU | 595.97 |
| FFmpeg | 8.1 (winget) |
| GPU | RTX 5060 8GB |

---

## Opciones avanzadas

### wav2lip_version
| Opción | Ventajas | Desventajas |
|--------|----------|-------------|
| `Wav2Lip` | Sincronización más precisa, mantiene boca cerrada en silencio | A veces produce dientes faltantes |
| `Wav2Lip_GAN` | Mejor aspecto visual, preserva expresiones originales | Menos preciso en momentos de silencio |

### nosmooth
- `True` — recorta la cara independientemente por frame. Bueno para movimientos rápidos/cortes. Puede causar temblor en caras en ángulo.
- `False` — mezcla la posición de la cara entre 5 frames. Bueno para movimientos lentos. Se ve mal entre cortes.

### Padding (config.ini)
Controla píxeles añadidos/removidos del recorte de la cara:
```ini
[PADDING]
U = 0   # arriba
D = 10  # abajo (añadir 10 es práctica común)
L = 0   # izquierda
R = 0   # derecha
```

### Máscara (config.ini — no aplica en modo Fast)
```ini
[MASK]
size = 2.5              # área de cobertura de la máscara
feathering = 2          # difuminado en los bordes
mouth_tracking = False  # actualizar posición de máscara por frame (más lento)
debug_mask = False      # fondo en gris para visualizar la máscara
```

---

## Créditos

- [Easy-Wav2Lip](https://github.com/anothermartz/Easy-Wav2Lip) por anothermartz
- [Wav2Lip original](https://github.com/Rudrabha/Wav2Lip)
- [cog-Wav2Lip](https://github.com/devxpy/cog-Wav2Lip) — mejoras de velocidad
- [GFPGAN](https://github.com/TencentARC/GFPGAN) — mejora facial
