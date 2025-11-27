# 🔧 Guía de Instalación

## Requisitos del Sistema

### Software Necesario

1. **Python 3.7 o superior**
   - Verificar instalación: `python --version`
   - Descargar desde: https://www.python.org/downloads/

2. **tkinter** (generalmente incluido con Python)
   - Verificar: `python -m tkinter`
   - Si no está instalado, instalar según tu sistema operativo

### Dependencias Python

Las dependencias están listadas en `requirements.txt`:

```
matplotlib>=3.5.0
numpy>=1.21.0
Pillow>=8.0.0
```

## 📥 Instalación Paso a Paso

### 1. Clonar o Descargar el Proyecto

```bash
# Si tienes Git
git clone [url-del-repositorio]

# O descargar y extraer el ZIP
```

### 2. Navegar al Directorio del Proyecto

```bash
cd "App recu"
```

### 3. Crear Entorno Virtual (Recomendado)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 4. Instalar Dependencias

```bash
pip install -r requirements.txt
```

### 5. Verificar Instalación

```bash
python inicio.py
```

Si se abre el menú principal, la instalación fue exitosa.

## 🐛 Solución de Problemas

### Error: "No module named 'tkinter'"

**Windows:**
- Reinstalar Python marcando la opción "tcl/tk and IDLE"

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install python3-tk
```

**Linux (Fedora):**
```bash
sudo dnf install python3-tkinter
```

**macOS:**
- tkinter viene incluido con Python de python.org
- Si usas Homebrew, puede requerir instalación adicional

### Error: "No module named 'matplotlib'"

```bash
pip install matplotlib
```

### Error: "No module named 'numpy'"

```bash
pip install numpy
```

### Error: "No module named 'PIL'"

```bash
pip install Pillow
```

### Error de Imports después de Reorganizar

Si reorganizaste el proyecto y hay errores de imports:

```bash
python update_imports.py
```

### Ventana no se Maximiza

Verificar que `Common/window_utils.py` existe y está correctamente importado.

## 🔄 Actualización

Para actualizar el proyecto:

1. **Actualizar dependencias:**
   ```bash
   pip install --upgrade -r requirements.txt
   ```

2. **Verificar cambios:**
   ```bash
   python inicio.py
   ```

## ✅ Verificación de Instalación Completa

Ejecuta este script para verificar que todo está correcto:

```python
# verificar_instalacion.py
import sys

print("Verificando instalacion...")
print(f"Python: {sys.version}")

try:
    import tkinter
    print("[OK] tkinter instalado")
except ImportError:
    print("[ERROR] tkinter no encontrado")

try:
    import matplotlib
    print("[OK] matplotlib instalado")
except ImportError:
    print("[ERROR] matplotlib no encontrado")

try:
    import numpy
    print("[OK] numpy instalado")
except ImportError:
    print("[ERROR] numpy no encontrado")

try:
    from PIL import Image
    print("[OK] Pillow instalado")
except ImportError:
    print("[ERROR] Pillow no encontrado")

print("\nVerificacion completada")
```

## 📦 Instalación para Desarrollo

Si planeas modificar el código:

1. **Instalar en modo desarrollo:**
   ```bash
   pip install -e .
   ```

2. **Instalar herramientas de desarrollo (opcional):**
   ```bash
   pip install pylint black
   ```

## 🌐 Compatibilidad

- ✅ Windows 10/11
- ✅ Linux (Ubuntu, Fedora, Debian)
- ✅ macOS 10.14+
- ✅ Python 3.7, 3.8, 3.9, 3.10, 3.11, 3.12, 3.13, 3.14

