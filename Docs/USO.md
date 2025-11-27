# 📖 Guía de Uso Completa

## 🚀 Inicio Rápido

1. **Ejecutar la aplicación:**
   ```bash
   python inicio.py
   ```

2. **Seleccionar un algoritmo** del menú principal

3. **Seguir las instrucciones** en cada vista

## 🎯 Uso por Algoritmo

### 🧠 Perceptrón Monocapa

**Ubicación:** Menú Principal → Perceptrón Monocapa

**Características:**
- Método iterativo (Perceptrón clásico)
- Método analítico (Pseudoinversa)
- Visualización de fronteras de decisión

**Pasos:**
1. Cargar datos (CSV) o ingresar manualmente
2. Configurar parámetros (η, θ, pesos iniciales)
3. Seleccionar método (iterativo o analítico)
4. Ejecutar cálculo
5. Ver resultados y gráfica

**Formato de datos CSV:**
```csv
x1,x2,clase
1,2,0
3,2,0
-1,-2,1
```

### 🎨 MLP - Diseño Visual

**Ubicación:** Menú Principal → MLP - Diseño Visual

**Características:**
- Diseño visual arrastrando neuronas
- Conexiones con pesos editables
- Zoom y pan en el canvas

**Pasos:**
1. Agregar neuronas (Entrada, Oculta, Salida)
2. Conectar neuronas
3. Establecer pesos
4. Configurar función de activación
5. Guardar diseño
6. Ejecutar cálculo

**Atajos:**
- **Clic izquierdo:** Seleccionar/mover neurona
- **Clic derecho:** Menú contextual
- **Rueda del mouse:** Zoom
- **Click + arrastre:** Pan

### 📝 MLP - Cálculo Forward/Backprop

**Ubicación:** Menú Principal → MLP - Cálculo Visual

**Características:**
- Carga redes diseñadas
- Cálculo detallado paso a paso
- Forward y backpropagation completos

**Pasos:**
1. Cargar red desde diseño o archivo JSON
2. Ingresar valores de entrada
3. Ingresar salidas deseadas
4. Ejecutar Forward Propagation
5. Ejecutar Backpropagation
6. Ver resultados detallados

### 📚 MLP - Ejercicios Paso a Paso

**Ubicación:** Menú Principal → MLP - Ejercicios Paso a Paso

**Características:**
- Configuración dinámica de arquitectura
- Ejercicios completos con forward y backprop

**Pasos:**
1. Configurar número de neuronas
2. Ingresar pesos
3. Configurar activaciones
4. Ingresar entradas y targets
5. Ejecutar cálculo completo

### 📊 Naive Bayes con Histogramas

**Ubicación:** Menú Principal → Naive Bayes con Histograma

**Características:**
- Estimación por histogramas
- Suavizado de Laplace
- Múltiples atributos y clases

**Pasos:**
1. Configurar clases y probabilidades a priori
2. Configurar atributos y rangos
3. Ingresar frecuencias por rango
4. Ingresar instancias a clasificar
5. Ejecutar clasificación
6. Ver probabilidades detalladas

### 📈 Naive Bayes con Gaussianas

**Ubicación:** Menú Principal → Naive Bayes con Gaussianas

**Características:**
- Distribuciones normales
- Parámetros μ y σ configurables

**Pasos:**
1. Configurar clases
2. Configurar atributos
3. Ingresar parámetros Gaussianos (μ, σ)
4. Ingresar instancias a clasificar
5. Ejecutar clasificación
6. Ver probabilidades y decisión

### 🔍 k-Nearest Neighbors (kNN)

**Ubicación:** Menú Principal → k-Vecinos Más Cercanos

**Características:**
- kNN normal y ponderado
- Optimización de k con LOOCV
- Soporte para N dimensiones

**Pasos:**
1. Seleccionar tipo (Normal o Ponderado)
2. Configurar número de dimensiones
3. Ingresar datos de entrenamiento
4. Ingresar instancias a clasificar
5. Configurar k
6. Ejecutar clasificación
7. (Opcional) Optimizar k con LOOCV

### ⚡ SVM - Forma Dual

**Ubicación:** Menú Principal → SVM - Forma Dual

**Características:**
- Cálculo de matriz de Gram
- Construcción de función objetivo dual
- Restricciones y multiplicadores

**Pasos:**
1. Configurar dimensionalidad
2. Configurar número de ejemplos
3. Ingresar vectores de entrada
4. Ingresar clases (1 o -1)
5. Ejecutar cálculo
6. Ver matriz de Gram y función dual

## 💾 Guardar y Cargar Ejercicios

### Guardar

1. Configurar el ejercicio completo
2. Hacer clic en "💾 Guardar Ejercicio"
3. Elegir ubicación y nombre
4. El archivo se guarda en formato JSON

### Cargar

1. Hacer clic en "📂 Cargar Ejercicio"
2. Seleccionar archivo JSON
3. Los datos se cargan automáticamente
4. Ejecutar cálculo

## 📘 Ejercicios de Ejemplo

Todos los algoritmos incluyen ejercicios predefinidos:

1. Hacer clic en "📘 Ejercicios de ejemplo"
2. Seleccionar un ejemplo del menú
3. Ver descripción
4. Cargar o descargar como JSON

## 📖 Apuntes Teóricos

Cada algoritmo incluye apuntes teóricos completos:

1. Hacer clic en "📖 Apuntes / Teoría"
2. Navegar por las secciones
3. Ver fórmulas en LaTeX
4. Leer explicaciones detalladas

## 🎨 Características de la Interfaz

### Pantalla Completa

Todas las ventanas se maximizan automáticamente para usar toda la pantalla disponible.

### Control de Fuente

En las áreas de resultados:
- Ajustar tamaño de fuente con el spinbox
- Aplicar cambios con el botón "Aplicar"

### Copiar Resultados

- Hacer clic en "📋 Copiar Resultados"
- Los resultados se copian al portapapeles
- Pegar en cualquier editor de texto

### Formato Matemático

Las fórmulas se muestran con:
- Símbolos Unicode (√, ², ³, etc.)
- Formato LaTeX en teoría
- Notación matemática estándar

## 🔍 Búsqueda en el Menú Principal

1. Escribir en el campo de búsqueda
2. Los algoritmos se filtran automáticamente
3. Buscar por nombre o palabras clave

## ⚙️ Modo Examen

En el menú principal:
- Activar "Modo Examen" para ocultar opciones de diseño
- Útil para exámenes donde solo se permiten cálculos

## 💡 Consejos de Uso

1. **Primera vez:** Usa los ejercicios de ejemplo para familiarizarte
2. **Verificación:** Compara tus cálculos manuales con los resultados
3. **Documentación:** Consulta los apuntes teóricos para entender los algoritmos
4. **Guardar:** Guarda tus ejercicios para reutilizarlos después
5. **Pantalla completa:** Aprovecha el espacio completo de la pantalla

## 🐛 Solución de Problemas Comunes

### Ventana muy pequeña
- Las ventanas se maximizan automáticamente
- Si no, verificar `Common/window_utils.py`

### Error al cargar ejercicio
- Verificar formato JSON válido
- Verificar que todos los campos requeridos estén presentes

### Fórmulas no se muestran bien
- Verificar que `Common/math_formatter.py` existe
- Verificar que el tamaño de fuente no sea muy pequeño

### No se ven los resultados
- Verificar que se ejecutó el cálculo
- Hacer scroll en el área de resultados
- Ajustar tamaño de fuente si es necesario

