# 📐 Estructura Detallada del Proyecto

## Organización por Módulos

### 📂 Common/ - Módulos Compartidos

Contiene todos los módulos utilizados por múltiples algoritmos:

- **menu_principal.py**: Menú principal con todas las opciones
- **custom_messagebox.py**: Sistema de mensajes personalizados
- **example_data.py**: Base de datos de ejemplos predefinidos
- **example_selector.py**: Interfaz para seleccionar y cargar ejemplos
- **math_formatter.py**: Conversión de fórmulas a Unicode
- **theory_content.py**: Contenido teórico de todos los algoritmos
- **theory_dialog.py**: Ventana para mostrar teoría
- **window_utils.py**: Utilidades para gestión de ventanas

### 📂 KNN/ - k-Nearest Neighbors

- **knn_view.py**: Vista principal con UI completa
  - Clasificación kNN normal y ponderado
  - Optimización de k con LOOCV
  - Soporte para N dimensiones
  
- **knn_weighted.py**: Implementación del algoritmo kNN ponderado

### 📂 Naive_Bayes/ - Clasificador Naive Bayes

- **naive_bayes_gaussian_view.py**: Vista con distribuciones Gaussianas
- **naive_bayes_histogram_view.py**: Vista con estimación por histogramas
- **naive_bayes_histogram.py**: Implementación base del clasificador

### 📂 MLP/ - Perceptrón Multicapa

#### Vistas:
- **mlp_calculation_view.py**: Cálculo de redes diseñadas
- **mlp_design_view.py**: Diseño visual de redes
- **mlp_exercise_view.py**: Ejercicios paso a paso

#### Implementaciones:
- **mlp_forward.py**: Forward propagation básico
- **mlp_manager.py**: Gestor completo de redes MLP
- **mlp_visual.py**: Editor visual de redes
- **backpropagation_error.py**: Cálculo de error global

#### Scripts:
- **ejecutar_mlp.py**: Interfaz CLI para MLP
- **ejecutar_visual.py**: Script para editor visual
- **ejemplo_mlp_manager.py**: Ejemplos de uso programático

### 📂 Perceptron/ - Perceptrón Monocapa

- **perceptron_view.py**: Vista completa con métodos iterativo y analítico

### 📂 SVM/ - Support Vector Machines

- **svm_dual_view.py**: Vista para forma dual (Hard Margin)

## 🔄 Flujo de Datos

```
inicio.py
    ↓
Common/menu_principal.py
    ↓
[Selección de algoritmo]
    ↓
[Vista correspondiente]
    ├── Common/example_data.py (ejemplos)
    ├── Common/theory_content.py (teoría)
    ├── Common/math_formatter.py (formateo)
    └── Common/window_utils.py (ventanas)
```

## 📦 Dependencias entre Módulos

```
Common/
├── window_utils.py (independiente)
├── math_formatter.py (independiente)
├── custom_messagebox.py (independiente)
├── example_data.py (usa: ninguno)
├── example_selector.py (usa: example_data, custom_messagebox)
├── theory_content.py (independiente)
├── theory_dialog.py (usa: theory_content)
└── menu_principal.py (usa: todas las vistas)

[Algoritmos]/
└── *_view.py (usa: Common/*)
```

## 🎯 Principios de Diseño

1. **Separación de Responsabilidades**: Cada módulo tiene una función específica
2. **Reutilización**: Módulos comunes en `Common/`
3. **Consistencia**: Todas las vistas siguen el mismo patrón
4. **Extensibilidad**: Fácil agregar nuevos algoritmos

## 📝 Convenciones de Nombres

- **Vistas**: `*_view.py`
- **Implementaciones**: `*_*.py` (sin `_view`)
- **Scripts CLI**: `ejecutar_*.py`
- **Ejemplos**: `ejemplo_*.py`
- **Utilidades**: `*_utils.py` o `*_helper.py`

