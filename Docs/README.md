# 📚 Documentación Completa - Aplicación de Ejercicios de IA/ML

## 🎯 Descripción General

Esta aplicación es una herramienta educativa completa para resolver y visualizar ejercicios de Inteligencia Artificial y Machine Learning. Incluye implementaciones detalladas de algoritmos fundamentales con interfaces gráficas intuitivas y cálculos paso a paso.

## 📁 Estructura del Proyecto

```
App recu/
├── inicio.py                 # Punto de entrada principal
├── main.py                   # Script alternativo de inicio
├── requirements.txt          # Dependencias del proyecto
│
├── Common/                   # Módulos compartidos
│   ├── menu_principal.py    # Menú principal de la aplicación
│   ├── custom_messagebox.py # Mensajes personalizados
│   ├── example_data.py      # Datos de ejemplos predefinidos
│   ├── example_selector.py  # Selector de ejemplos
│   ├── math_formatter.py    # Formateo de fórmulas matemáticas
│   ├── theory_content.py    # Contenido teórico
│   ├── theory_dialog.py     # Diálogo de teoría
│   └── window_utils.py      # Utilidades para ventanas
│
├── KNN/                      # k-Nearest Neighbors
│   ├── knn_view.py          # Vista principal de kNN
│   └── knn_weighted.py      # Implementación de kNN ponderado
│
├── Naive_Bayes/              # Naive Bayes
│   ├── naive_bayes_gaussian_view.py    # Vista con distribuciones Gaussianas
│   ├── naive_bayes_histogram_view.py   # Vista con histogramas
│   └── naive_bayes_histogram.py        # Implementación base
│
├── MLP/                       # Perceptrón Multicapa
│   ├── mlp_calculation_view.py    # Vista de cálculo Forward/Backprop
│   ├── mlp_design_view.py         # Vista de diseño visual
│   ├── mlp_exercise_view.py       # Vista de ejercicios paso a paso
│   ├── mlp_forward.py             # Forward propagation básico
│   ├── mlp_manager.py             # Gestor de redes MLP
│   ├── mlp_visual.py              # Editor visual
│   ├── backpropagation_error.py   # Cálculo de error global
│   ├── ejecutar_mlp.py            # Script CLI para MLP
│   ├── ejecutar_visual.py         # Script para editor visual
│   └── ejemplo_mlp_manager.py     # Ejemplos de uso
│
├── Perceptron/                # Perceptrón Monocapa
│   └── perceptron_view.py    # Vista principal
│
├── SVM/                       # Support Vector Machines
│   └── svm_dual_view.py      # Vista de forma dual (Hard Margin)
│
└── Docs/                      # Documentación
    ├── README.md             # Este archivo
    ├── ESTRUCTURA.md         # Estructura detallada
    ├── INSTALACION.md       # Guía de instalación
    └── USO.md                # Guía de uso
```

## 🚀 Inicio Rápido

### Instalación

1. **Requisitos:**
   - Python 3.7 o superior
   - tkinter (generalmente incluido con Python)

2. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ejecutar la aplicación:**
   ```bash
   python inicio.py
   ```

## 📖 Características Principales

### 1. **Interfaz Gráfica Unificada**
- Menú principal con todas las opciones organizadas
- Ventanas maximizadas automáticamente para usar toda la pantalla
- Diseño moderno y responsive

### 2. **Algoritmos Implementados**

#### 🧠 Perceptrón Monocapa
- Método iterativo (Perceptrón clásico)
- Método analítico (Pseudoinversa)
- Visualización de fronteras de decisión
- Cálculos paso a paso detallados

#### 🎨 MLP (Perceptrón Multicapa)
- **Diseño Visual:** Crea redes arrastrando y soltando neuronas
- **Cálculo Forward/Backprop:** Ejecuta redes diseñadas con cálculos detallados
- **Ejercicios Paso a Paso:** Resuelve ejercicios con configuración dinámica
- Forward propagation y backpropagation completos
- Múltiples funciones de activación (Lineal, Sigmoidal)

#### 📊 Naive Bayes
- **Con Histogramas:** Clasificación usando estimación por histogramas
- **Con Gaussianas:** Clasificación usando distribuciones normales
- Cálculos de probabilidades detallados
- Suavizado de Laplace

#### 🔍 k-Nearest Neighbors (kNN)
- kNN normal y ponderado
- Optimización de k mediante LOOCV
- Soporte para múltiples dimensiones (R2, R3, etc.)
- Cálculo detallado de distancias

#### ⚡ SVM - Forma Dual
- Cálculo de matriz de Gram
- Construcción de función objetivo dual
- Restricciones y multiplicadores de Lagrange

### 3. **Características Adicionales**
- ✅ Guardar y cargar ejercicios (formato JSON)
- ✅ Ejercicios de ejemplo predefinidos
- ✅ Apuntes teóricos integrados
- ✅ Formato de salida estructurado (Fórmula → Reemplazo → Cálculo → Resultado)
- ✅ Formateo matemático mejorado (Unicode)
- ✅ Control de tamaño de fuente
- ✅ Copiar resultados al portapapeles

## 🎓 Uso de Pantalla Completa

Todas las ventanas de la aplicación están configuradas para maximizarse automáticamente y usar el 100% de la pantalla disponible. Esto se logra mediante:

- **Función `maximize_window()`** en `Common/window_utils.py`
- Detección automática del tamaño de pantalla
- Maximización compatible con Windows, Linux y macOS

### Personalización

Si prefieres ventanas de tamaño fijo, puedes modificar las vistas individuales o usar la función `center_window()` en lugar de `maximize_window()`.

## 📝 Formato de Salida

Todos los algoritmos siguen un formato consistente de salida:

```
Fórmula: [fórmula matemática]
Reemplazo: [valores sustituidos]
Cálculo: [pasos intermedios]
Resultado: [resultado final]
```

Este formato facilita:
- La comprensión paso a paso
- La verificación manual de cálculos
- La transcripción para trabajos académicos

## 🔧 Desarrollo

### Agregar un Nuevo Algoritmo

1. Crear carpeta con el nombre del algoritmo
2. Implementar la vista en un archivo `*_view.py`
3. Agregar ejemplos en `Common/example_data.py`
4. Agregar contenido teórico en `Common/theory_content.py`
5. Integrar en `Common/menu_principal.py`

### Estructura de una Vista

```python
class AlgoritmoView:
    def __init__(self, master):
        self.window = tk.Toplevel(master)
        from Common.window_utils import maximize_window
        maximize_window(self.window)
        # ... configuración UI
    
    def calculate(self):
        # ... lógica de cálculo
        # Usar format_math_text() para fórmulas
        # Seguir formato: Fórmula → Reemplazo → Cálculo → Resultado
```

## 📚 Documentación Adicional

- **ESTRUCTURA.md:** Estructura detallada del proyecto
- **INSTALACION.md:** Guía completa de instalación
- **USO.md:** Guía de uso detallada para cada algoritmo

## 🐛 Solución de Problemas

### Error de Imports
Si encuentras errores de imports después de reorganizar:
```bash
python update_imports.py
```

### Ventana no Maximiza
Verifica que `Common/window_utils.py` existe y está correctamente importado.

### Archivos Faltantes
Asegúrate de que todos los archivos estén en sus carpetas correspondientes según la estructura.

## 📄 Licencia

Este proyecto es para uso educativo.

## 👥 Créditos

Desarrollado para ejercicios de Inteligencia Artificial y Machine Learning.

---

**Versión:** 1.0 Final  
**Fecha:** 2025

