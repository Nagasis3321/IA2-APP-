"""Contenido teórico completo y fórmulas para las vistas de la aplicación.
Formato de documento matemático profesional."""

from copy import deepcopy


THEORY_CONTENT = {
    "perceptron": {
        "title": "Perceptrón Monocapa",
        "sections": [
            {
                "name": "Introducción",
                "content": """\
El Perceptrón es uno de los primeros modelos de redes neuronales artificiales, desarrollado en 1958. 
Consiste en una única neurona (o una única capa) y es capaz de aprender a resolver problemas que son 
linealmente separables. Sin embargo, su limitación fundamental es que no puede resolver problemas no 
separables linealmente, como el famoso problema de la compuerta lógica XOR.

El Perceptrón opera como un clasificador lineal supervisado que separa datos mediante hiperplanos. 
Su funcionamiento se basa en actualizar los pesos con la Regla Delta cuando la salida difiere del 
objetivo."""
            },
            {
                "name": "Principio Teórico",
                "content": """\
El Perceptrón calcula la entrada neta (Net) como una combinación lineal de las entradas ponderadas:

Net = w₀ + w₁x₁ + w₂x₂ + ... + wₙxₙ

Donde:
- w₀ es el bias (umbral)
- wᵢ son los pesos asociados a cada entrada xᵢ
- La suma incluye el término de bias multiplicado por 1

La función de activación es binaria (escalón):

y = {1  si Net > θ
    {0  en caso contrario

Donde θ es el umbral de activación."""
            },
            {
                "name": "Algoritmo de Aprendizaje",
                "content": """\
El procedimiento de entrenamiento sigue estos pasos:

1. Inicializar pesos: w = [w₀, w₁, ..., wₙ] (valores pequeños aleatorios o especificados)
2. Fijar parámetros: η (learning rate) y θ (umbral)
3. Para cada patrón (x, d) en el conjunto de entrenamiento:
   a) Calcular la entrada neta: Net = w₀·1 + Σ(wᵢ·xᵢ)
   b) Obtener la salida: y = 1 si Net > θ, en caso contrario 0
   c) Calcular el error: e = d - y
   d) Si hay error (e ≠ 0), actualizar cada peso: wᵢ := wᵢ + η·e·xᵢ
4. Repetir por épocas hasta que no haya errores o se alcance el máximo de iteraciones

La regla de actualización de pesos (Regla Delta) es:

Δwᵢ = η·e·xᵢ

Esta regla garantiza que si un patrón está mal clasificado, los pesos se ajustan para 
reducir el error en la siguiente iteración."""
            },
            {
                "name": "Método Analítico (Pseudoinversa)",
                "content": """\
Para problemas linealmente separables, existe una solución analítica utilizando la pseudoinversa 
de Moore-Penrose. Este método resuelve el sistema de ecuaciones lineales:

A·w = d

Donde:
- A es la matriz de patrones aumentada (con columna de unos para el bias)
- w es el vector de pesos
- d es el vector de salidas deseadas

La solución óptima se obtiene mediante:

w = (Aᵀ·A)⁻¹·Aᵀ·d

Este método proporciona una solución en un solo paso, pero solo funciona cuando los datos son 
linealmente separables."""
            },
            {
                "name": "Limitaciones",
                "content": """\
El Perceptrón tiene limitaciones importantes:

- Solo puede resolver problemas linealmente separables
- No puede aprender funciones como XOR
- Requiere que los datos sean separables por un hiperplano

Estas limitaciones fueron superadas con el desarrollo de redes multicapa y el algoritmo de 
Retropropagación (Backpropagation)."""
            },
        ],
        "formulas": [
            "Net = w_0 + \\sum_{i=1}^{n} w_i x_i",
            "y = \\begin{cases}1 & \\text{si } Net > \\theta \\\\ 0 & \\text{en otro caso}\\end{cases}",
            "\\Delta w_i = \\eta (d - y) x_i",
            "Error\\ por\\ patrón: E_p = \\tfrac{1}{2} (d - y)^2",
            "w = (A^T A)^{-1} A^T d \\quad \\text{(Método Analítico)}",
        ],
    },
    "mlp_design": {
        "title": "Diseño de Redes MLP",
        "sections": [
            {
                "name": "Arquitectura de Redes Neuronales",
                "content": """\
Las Redes Neuronales Artificiales (RNA) se organizan típicamente en capas de neuronas:

- Capa de entrada: Recibe la información externa o los atributos de los datos
- Capas ocultas: Capas intermedias de neuronas que no tienen contacto directo con el exterior. 
  Son cruciales para aprender representaciones complejas de los datos
- Capa de salida: Produce la respuesta final de la red (por ejemplo, la clase predicha)

En una red de propagación hacia adelante (feedforward), la arquitectura más común, la información 
fluye en una única dirección: desde la capa de entrada, a través de las capas ocultas, hasta la 
capa de salida, sin ciclos ni conexiones hacia atrás."""
            },
            {
                "name": "Componentes de una Neurona",
                "content": """\
Una neurona artificial es un modelo matemático que simula el proceso de una neurona biológica:

- Unidades de proceso: El equivalente a la neurona
- Estado de activación: Un valor numérico que representa la activación de la unidad
- Función de transferencia: Una función matemática que transforma la entrada neta de la neurona 
  en su salida o estado de activación
- Conexiones con pesos (wᵢⱼ): Cada conexión entre dos neuronas tiene un peso numérico asociado que 
  modula la señal. El aprendizaje en una red neuronal consiste fundamentalmente en ajustar estos pesos"""
            },
            {
                "name": "Funciones de Activación",
                "content": """\
Las funciones de activación determinan la salida de una neurona:

1. Función Lineal: f(Net) = Net
   - Derivada: f'(Net) = 1
   - Usada típicamente en la capa de salida para problemas de regresión

2. Función Sigmoidal: f(Net) = 1 / (1 + e^(-Net))
   - Derivada: f'(Net) = f(Net) · (1 - f(Net))
   - Usada en capas ocultas para introducir no-linealidad
   - Produce valores entre 0 y 1"""
            },
            {
                "name": "Buenas Prácticas de Diseño",
                "content": """\
- Nombrar las neuronas secuencialmente (X1…Xn, O1…Om, S1…Sk) para facilitar el cálculo
- Mantener los nodos alineados para comprender el flujo (entrada → ocultas → salida)
- Asignar pesos iniciales coherentes (0.1–1.0) y registrar la tasa de aprendizaje c
- Las neuronas de salida típicamente no tienen función de activación (o usan lineal)"""
            },
        ],
        "formulas": [
            "Net_j = \\sum_{i} w_{ij} \\, o_i",
            "O_j = f(Net_j) \\quad (\\text{Lineal o Sigmoidal})",
            "f_{sigmoid}(a) = \\frac{1}{1 + e^{-a}}",
            "f'_{sigmoid}(a) = f(a) (1 - f(a))",
        ],
    },
    "mlp_calculation": {
        "title": "Cálculo Forward/Backprop en MLP",
        "sections": [
            {
                "name": "1. PROPAGACIÓN HACIA ADELANTE (FORWARD PROPAGATION)",
                "content": """\
La propagación hacia adelante calcula la salida de la red para una entrada dada, procesando 
la información capa por capa desde las entradas hasta las salidas.

**Entrada Neta (Net) de una Neurona**

La entrada neta a una neurona es la suma ponderada de todas sus entradas. Para la neurona j:

Net_j = Σᵢ (Xᵢ · W_{i→j})

Donde:
- Net_j: Entrada neta a la neurona j
- Xᵢ: Entrada del patrón (o salida de la capa anterior)
- W_{i→j}: Peso de la conexión desde la entrada i hasta la neurona j

**Función de Activación (Sigmoidal)**

La función de activación convierte la entrada neta en la salida de la neurona. Para la función 
sigmoidal:

f(Net_j) = 1 / (1 + e^{-Net_j})

Donde:
- f(Net_j): Salida O_j de la neurona j
- La función sigmoidal produce valores entre 0 y 1

Para neuronas de salida, típicamente se usa función lineal (sin activación), por lo que:
O_j = Net_j"""
            },
            {
                "name": "2. CÁLCULO DEL ERROR",
                "content": """\
El error mide qué tan lejos está la salida de la red del valor deseado.

**Error del Patrón (Ep)**

El error del patrón se calcula como la diferencia cuadrática entre la salida deseada y la obtenida:

Ep = (S_d - S_o)² / 2

Donde:
- S_d: Salida Deseada (Target)
- S_o: Salida Obtenida (Output) de la red

Este error se calcula para cada patrón de entrenamiento y se suma para obtener el error total 
del epoch."""
            },
            {
                "name": "3. RETROPROPAGACIÓN DEL ERROR (BACKPROPAGATION)",
                "content": """\
La retropropagación propaga el error desde la capa de salida hacia atrás, permitiendo calcular 
el error local (delta) de cada neurona.

**Derivada de la Función de Activación (para función Sigmoidal)**

La derivada de la función sigmoidal se usa para calcular el error delta:

f'(Net_j) = f(Net_j) · (1 - f(Net_j))

Donde:
- f'(Net_j): Derivada de la función de activación
- Esta derivada es máxima cuando f(Net_j) = 0.5 y disminuye hacia los extremos

**Error Delta para la Capa de SALIDA (δₖ)**

El error delta de una neurona de salida se calcula como:

δₖ = (S_d - S_o) · f'(Netₖ)

Donde:
- δₖ: Error delta de la neurona de salida k
- Si la neurona de salida no tiene activación (lineal), f'(Netₖ) = 1, entonces: δₖ = (S_d - S_o)

**Error Delta para la Capa OCULTA (δⱼ)**

El error se propaga desde la capa de salida hacia las capas ocultas:

δⱼ = δₖ · W_{k→j} · f'(Netⱼ)

Donde:
- δⱼ: Error delta de la neurona oculta j
- W_{k→j}: Peso de la conexión de la neurona oculta j a la neurona de salida k
- Para activación sigmoidal: δⱼ = δₖ · W_{k→j} · Oⱼ(1 - Oⱼ)"""
            },
            {
                "name": "4. ACTUALIZACIÓN DE PESOS",
                "content": """\
Una vez calculados los deltas, se actualizan los pesos de la red utilizando la regla delta generalizada.

**Regla General de Actualización de Pesos (Delta Rule)**

El cambio en el peso se calcula como:

ΔW = α · δ_{destino} · E_{entrada}

Donde:
- W_{nuevo}(t+1) = W_{viejo}(t) + ΔW
- α: Tasa de Aprendizaje (Learning Rate, un valor entre 0 y 1)
- δ_{destino}: Error delta de la neurona de destino
- E_{entrada}: Entrada a la conexión (Xᵢ o f(Netⱼ))

**Actualización de Pesos de la Capa de ENTRADA a la Capa OCULTA**

Para pesos que conectan entradas con neuronas ocultas:

W_{i→j}(t+1) = W_{i→j}(t) + α · δⱼ · Xᵢ

Donde Xᵢ es el valor de la entrada Xᵢ.

**Actualización de Pesos de la Capa OCULTA a la Capa de SALIDA**

Para pesos que conectan neuronas ocultas con salidas:

W_{k→j}(t+1) = W_{k→j}(t) + α · δₖ · f(Netⱼ)

Donde f(Netⱼ) es la salida de la neurona oculta j."""
            },
        ],
        "formulas": [
            "Net_j = \\sum_{i} (X_i \\cdot W_{i-j})",
            "f(Net_j) = \\frac{1}{1 + e^{-Net_j}}",
            "Ep = \\frac{(S_d - S_o)^2}{2}",
            "f'(Net_j) = f(Net_j) \\cdot (1 - f(Net_j))",
            "\\delta_k = (S_d - S_o) \\cdot f'(Net_k)",
            "\\delta_j = \\delta_k \\cdot W_{k-j} \\cdot f'(Net_j)",
            "W_{nuevo}(t+1) = W_{viejo}(t) + \\Delta W",
            "\\Delta W = \\alpha \\cdot \\delta_{destino} \\cdot E_{entrada}",
            "W_{i-j}(t+1) = W_{i-j}(t) + \\alpha \\cdot \\delta_j \\cdot X_i",
            "W_{k-j}(t+1) = W_{k-j}(t) + \\alpha \\cdot \\delta_k \\cdot f(Net_j)",
        ],
    },
    "naive_bayes_gaussian": {
        "title": "Naive Bayes con Distribuciones Gaussianas",
        "sections": [
            {
                "name": "Introducción al Clasificador Naive Bayes",
                "content": """\
El clasificador Naive Bayes representa un método de aprendizaje de gran importancia estratégica. 
Es altamente eficiente y, en muchos dominios, su rendimiento ha demostrado ser comparable al de 
enfoques más complejos como las redes neuronales y los árboles de decisión. Su eficacia es 
especialmente notable en campos como el procesamiento del lenguaje natural, donde se utiliza para 
la clasificación de documentos de texto.

La filosofía de Naive Bayes es fundamentalmente bayesiana: "utilizar la evidencia que tenemos para 
actualizar nuestras creencias previas". El algoritmo parte de una probabilidad inicial para cada 
clase y, a medida que observa los atributos de una nueva instancia, ajusta esa probabilidad."""
            },
            {
                "name": "Principio Teórico y Fundamento Bayesiano",
                "content": """\
El núcleo del clasificador Naive Bayes es el uso del Teorema de Bayes para determinar la 
clasificación más probable para una nueva instancia de datos. El objetivo es encontrar el valor 
objetivo o clase (vⱼ) que sea más probable, dados los atributos de la instancia (a₁, a₂, ..., aₙ). 
Esta clasificación óptima se conoce como el valor objetivo más probable (v_MAP).

El objetivo es calcular:

v_MAP = argmax P(vⱼ | a₁, a₂, ..., aₙ)

Utilizando el Teorema de Bayes, esta expresión es proporcional a:

v_MAP = argmax P(a₁, a₂, ..., aₙ | vⱼ) · P(vⱼ)

ya que el denominador P(a₁, a₂, ..., aₙ) es una constante para todas las clases y no afecta al 
resultado de argmax.

El desafío computacional reside en estimar el término P(a₁, a₂, ..., aₙ | vⱼ), que requeriría una 
cantidad masiva de datos de entrenamiento. Para superar esto, el clasificador introduce una 
suposición "ingenua" (naive): que los atributos son condicionalmente independientes entre sí, dada 
la clase del objetivo.

Esta suposición simplifica drásticamente el cálculo, permitiendo que la probabilidad conjunta se 
estime como el producto de las probabilidades individuales:

v_NB = argmax P(vⱼ) · Πᵢ P(aᵢ | vⱼ)"""
            },
            {
                "name": "Modelado con Distribuciones Gaussianas",
                "content": """\
Para atributos continuos, Naive Bayes asume que cada atributo sigue una distribución normal 
(Gaussiana) para cada clase. La probabilidad condicional se calcula usando la función de densidad 
de probabilidad (PDF) de la distribución normal:

P(xᵢ | Cₖ) = (1 / (√(2π) · σₖ)) · exp(-((xᵢ - μₖ)² / (2 · σₖ²)))

Donde:
- μₖ es la media del atributo xᵢ para la clase Cₖ
- σₖ es la desviación estándar del atributo xᵢ para la clase Cₖ

Los parámetros μₖ y σₖ se estiman a partir de los datos de entrenamiento:
- μₖ = (1/nₖ) · Σ xᵢ  (promedio de los valores del atributo en la clase Cₖ)
- σₖ² = (1/nₖ) · Σ (xᵢ - μₖ)²  (varianza de los valores del atributo en la clase Cₖ)"""
            },
            {
                "name": "Proceso de Clasificación",
                "content": """\
El proceso completo de clasificación sigue estos pasos:

1. Calcular probabilidades a priori P(Cₖ) para cada clase:
   P(Cₖ) = (número de muestras de clase Cₖ) / (total de muestras)

2. Para cada atributo xᵢ de la instancia a clasificar:
   - Calcular P(xᵢ | Cₖ) usando la fórmula gaussiana con los parámetros μₖ y σₖ estimados

3. Calcular la verosimilitud (likelihood) para cada clase:
   P(D | Cₖ) = P(x₁ | Cₖ) · P(x₂ | Cₖ) · ... · P(xₙ | Cₖ)
   donde D representa todos los atributos de la instancia

4. Calcular la probabilidad a posteriori (sin normalizar):
   P*(Cₖ) = P(Cₖ) · P(D | Cₖ)

5. Seleccionar la clase con mayor P*(Cₖ):
   Clase asignada = argmax P*(Cₖ)"""
            },
            {
                "name": "Manejo de Valores Muy Pequeños",
                "content": """\
Cuando las probabilidades son muy pequeñas, pueden aparecer problemas numéricos. Para valores 
extremadamente pequeños (cercanos a cero pero no exactamente cero), se utiliza notación científica 
para su representación, por ejemplo: 3.43 × 10⁻⁸ en lugar de 0.0000000343."""
            },
            {
                "name": "Ventajas y Desventajas",
                "content": """\
Ventajas:
- Rendimiento competitivo: Su precisión es a menudo comparable a la de algoritmos más complejos
- Eficacia en clasificación de texto: Es uno de los algoritmos más efectivos para la clasificación 
  de documentos
- Simplicidad y eficiencia: Es conceptualmente simple y computacionalmente eficiente

Desventajas:
- Suposición de independencia: Su principal limitación es la suposición "ingenua" de independencia 
  condicional, que rara vez es cierta en problemas del mundo real
- Problema de frecuencia cero: Requiere el uso de estimadores como m-estimate para manejar atributos 
  no vistos en los datos de entrenamiento"""
            },
        ],
        "formulas": [
            "v_{MAP} = \\arg\\max P(v_j | a_1, a_2, \\ldots, a_n)",
            "v_{NB} = \\arg\\max P(v_j) \\prod_i P(a_i | v_j)",
            "P(x_i | C_k) = \\frac{1}{\\sqrt{2\\pi} \\sigma_k} \\exp\\left(-\\frac{(x_i - \\mu_k)^2}{2\\sigma_k^2}\\right)",
            "\\mu_k = \\frac{1}{n_k} \\sum x_i",
            "\\sigma_k^2 = \\frac{1}{n_k} \\sum (x_i - \\mu_k)^2",
            "P(D | C_k) = \\prod_i P(x_i | C_k)",
            "P^*(C_k) = P(C_k) \\cdot P(D | C_k)",
        ],
    },
    "naive_bayes_histogram": {
        "title": "Naive Bayes con Histogramas",
        "sections": [
            {
                "name": "Modelo de Histogramas",
                "content": """\
El clasificador Naive Bayes con histogramas sustituye la densidad gaussiana por conteos en rangos 
(bins) para modelar la distribución de probabilidad de los atributos. Este enfoque es especialmente 
útil cuando:

- Los datos no siguen una distribución normal
- Se requiere una representación discreta de atributos continuos
- Se tienen datos con distribuciones multimodales o asimétricas

Cada atributo se divide en intervalos o rangos (a, b], y se cuenta cuántas muestras de cada clase 
caen en cada rango."""
            },
            {
                "name": "Estimación de Probabilidades",
                "content": """\
La probabilidad condicional de que un atributo xᵢ caiga en un rango específico, dado que pertenece 
a la clase Cₖ, se estima como:

P(xᵢ ∈ rango_r | Cₖ) = (freqₖ,ᵣ) / (Σᵣ freqₖ,ᵣ)

Donde:
- freqₖ,ᵣ es la frecuencia (número de muestras) de la clase Cₖ en el rango r
- El denominador es la suma de todas las frecuencias de la clase Cₖ en todos los rangos

Esta estimación es simplemente la proporción de muestras de la clase que caen en ese rango."""
            },
            {
                "name": "Proceso de Clasificación",
                "content": """\
El proceso de clasificación con histogramas sigue estos pasos:

1. Calcular probabilidades a priori P(Cₖ) para cada clase:
   P(Cₖ) = (número de muestras de clase Cₖ) / (total de muestras)
   
   O usando los priors proporcionados directamente si están disponibles.

2. Para cada atributo xᵢ de la instancia a clasificar:
   a) Identificar en qué rango cae el valor xᵢ
   b) Obtener la frecuencia de ese rango para cada clase
   c) Calcular P(xᵢ | Cₖ) = freqₖ,ᵣ / total_muestras_claseₖ

3. Calcular la verosimilitud para cada clase:
   P(D | Cₖ) = P(x₁ | Cₖ) · P(x₂ | Cₖ) · ... · P(xₙ | Cₖ)

4. Calcular la probabilidad a posteriori:
   P*(Cₖ) = P(Cₖ) · P(D | Cₖ)

5. Seleccionar la clase con mayor P*(Cₖ)"""
            },
            {
                "name": "Suavizado de Laplace",
                "content": """\
Para evitar el problema de frecuencia cero (cuando un valor nunca aparece en el entrenamiento), 
se puede aplicar suavizado de Laplace:

P(xᵢ ∈ rango_r | Cₖ) = (freqₖ,ᵣ + α) / (Σᵣ freqₖ,ᵣ + α·N_rangos)

Donde α es un parámetro de suavizado (típicamente α = 1) y N_rangos es el número total de rangos 
para ese atributo."""
            },
            {
                "name": "Ventajas del Enfoque de Histogramas",
                "content": """\
- No requiere asumir una distribución específica (como la normal)
- Puede capturar distribuciones multimodales y asimétricas
- Es más flexible para datos con características no gaussianas
- Permite una representación discreta natural de atributos continuos"""
            },
        ],
        "formulas": [
            "P(x_i \\in rango_r | C_k) = \\frac{\\text{freq}_{k,r}}{\\sum_{r} \\text{freq}_{k,r}}",
            "P(C_k | D) \\propto P(C_k) \\prod_i P(x_i | C_k)",
            "P(x_i \\in rango_r | C_k) = \\frac{\\text{freq}_{k,r} + \\alpha}{\\sum_{r} \\text{freq}_{k,r} + \\alpha \\cdot N_{rangos}} \\quad \\text{(con suavizado)}",
        ],
    },
    "knn": {
        "title": "K-Vecinos Más Cercanos (k-NN)",
        "sections": [
            {
                "name": "Introducción y Filosofía",
                "content": """\
Los modelos de aprendizaje basados en instancias, como K-Vecinos Más Cercanos (k-NN), operan con 
una filosofía radicalmente diferente. En lugar de construir una descripción general y explícita de 
la función objetivo (como una fórmula probabilística o un hiperplano geométrico), estos métodos 
simplemente almacenan los datos de entrenamiento. El verdadero trabajo de cómputo se pospone hasta 
que se presenta una nueva instancia para clasificar. Debido a este aplazamiento del procesamiento, 
a k-NN se le suele denominar un algoritmo de aprendizaje "perezoso" (lazy).

La lógica de k-NN es la más simple de todas: "un nuevo punto de datos es muy probablemente como sus 
vecinos más cercanos y similares". No intenta aprender una regla global, sino que toma decisiones 
localizadas y dependientes del contexto. Cada vez que necesita clasificar algo nuevo, esencialmente 
realiza una encuesta entre sus vecinos más próximos y sigue a la mayoría."""
            },
            {
                "name": "Principio Teórico: Clasificación por Proximidad",
                "content": """\
El principio central de k-NN es la intuición: "dime con quién andas y te diré quién eres". Para 
clasificar una nueva instancia, el algoritmo busca en la memoria (los datos de entrenamiento 
almacenados) las k instancias que son más similares o "cercanas" a ella. La nueva instancia se 
asigna a la clase que es más común entre esos k vecinos.

Para que este concepto de "cercanía" funcione, las instancias se representan como puntos en un 
espacio euclidiano n-dimensional, donde cada dimensión corresponde a un atributo del dato."""
            },
            {
                "name": "Medida de Distancia Euclidiana",
                "content": """\
La "cercanía" entre dos instancias, xᵢ y xⱼ, se mide comúnmente utilizando la distancia euclidiana:

d(xᵢ, xⱼ) = √(Σᵣ (aᵣ(xᵢ) - aᵣ(xⱼ))²)

donde aᵣ(x) es el valor del r-ésimo atributo de la instancia x.

Esta fórmula generaliza a cualquier número de dimensiones:
- En R²: d = √((x₁ - x₂)² + (y₁ - y₂)²)
- En R³: d = √((x₁ - x₂)² + (y₁ - y₂)² + (z₁ - z₂)²)
- En Rⁿ: d = √(Σᵢ₌₁ⁿ (xᵢ - yᵢ)²)"""
            },
            {
                "name": "Algoritmo k-NN",
                "content": """\
El algoritmo k-NN para funciones objetivo de valor discreto (clases) es notablemente simple:

1. Fase de Entrenamiento:
   - Almacenar todos los ejemplos de entrenamiento (x, f(x))

2. Fase de Clasificación:
   Cuando se presenta una nueva consulta xᵩ:
   a) Identificar los k ejemplos de entrenamiento más cercanos a xᵩ según la métrica de distancia
   b) Devolver la clase f̂(xᵩ) que es más común entre estos k vecinos, usando la fórmula:
      f̂(xᵩ) = argmax_v Σ δ(v, f(xᵢ))
      
      donde la suma se realiza sobre los k vecinos y δ es la función delta de Kronecker 
      (δ(a, b) = 1 si a = b, y 0 en caso contrario)

Este enfoque se puede adaptar para funciones objetivo de valor real (continuas), como la predicción 
de un precio. En lugar de una votación, el algoritmo calcula el valor medio de los k vecinos más 
cercanos:

f̂(xᵩ) = (Σ f(xᵢ)) / k"""
            },
            {
                "name": "KNN Ponderado",
                "content": """\
Un refinamiento obvio del algoritmo básico es dar más peso a los vecinos más cercanos. Un vecino 
que está muy cerca de la instancia de consulta debería tener más influencia en la predicción que 
un vecino que está más lejos, aunque ambos estén dentro del grupo de los k más cercanos.

Esto se logra ponderando el "voto" de cada vecino por el inverso del cuadrado de su distancia:

wᵢ = 1 / d(xᵩ, xᵢ)²

Para la clasificación ponderada, se calcula una puntuación para cada clase:

Score(clase) = Σ wᵢ  (suma sobre todos los vecinos de esa clase)

La clase asignada es aquella con la mayor puntuación ponderada."""
            },
            {
                "name": "Validación Cruzada Leave-One-Out (LOOCV)",
                "content": """\
Para optimizar el parámetro k, se utiliza validación cruzada Leave-One-Out (LOOCV):

1. Para cada punto Pᵢ en el conjunto de entrenamiento:
   a) Eliminar temporalmente Pᵢ del conjunto de entrenamiento
   b) Clasificar Pᵢ usando los N-1 puntos restantes con un valor de k dado
   c) Comparar la predicción con la clase real de Pᵢ
   d) Registrar si la clasificación fue correcta o incorrecta

2. Calcular la tasa de error:
   Tasa de Error(k) = (Número de clasificaciones incorrectas) / N
   
   donde N es el número total de ejemplos

3. Repetir para diferentes valores de k (típicamente k = 1, 3, 5, 7, ...)

4. Seleccionar el k que minimiza la tasa de error LOOCV

Este método ayuda a encontrar el k que generaliza mejor, evitando el sobreajuste."""
            },
            {
                "name": "La Maldición de la Dimensionalidad",
                "content": """\
El rendimiento de k-NN se degrada en espacios de alta dimensión. Si hay muchos atributos 
irrelevantes, estos pueden dominar el cálculo de la distancia, haciendo que la noción de "cercanía" 
pierda sentido.

Imagine intentar encontrar el vecino más cercano en un conjunto de datos con 20 atributos, pero 
donde solo 2 de ellos son relevantes para la clasificación. El cálculo de la distancia se verá 
abrumado por los 18 atributos irrelevantes, haciendo que el concepto de "proximidad" sea engañoso."""
            },
            {
                "name": "Ventajas y Desventajas",
                "content": """\
Ventajas:
- Eficacia práctica: Es un método de inferencia inductiva altamente efectivo para muchos problemas 
  prácticos
- Robustez ante datos ruidosos: Al promediar entre k vecinos, el algoritmo es robusto a los datos 
  de entrenamiento ruidosos y puede suavizar el impacto de ejemplos aislados o anómalos
- Simplicidad: No requiere entrenamiento explícito, solo almacenamiento de datos

Desventajas:
- Alto costo computacional en clasificación: Dado que todo el cálculo se realiza en el momento 
  de la consulta, clasificar una nueva instancia puede ser lento si el conjunto de datos de 
  entrenamiento es grande
- Sensibilidad a la "Maldición de la Dimensionalidad": Su rendimiento se degrada en espacios de 
  alta dimensión"""
            },
        ],
        "formulas": [
            "d(x_i, x_j) = \\sqrt{\\sum_{r=1}^{n} (a_r(x_i) - a_r(x_j))^2}",
            "\\hat{f}(x_q) = \\arg\\max_v \\sum \\delta(v, f(x_i)) \\quad \\text{(sobre k vecinos)}",
            "w_i = \\frac{1}{d(x_q, x_i)^2} \\quad \\text{(peso ponderado)}",
            "\\text{Score}(clase) = \\sum_{p \\in vecinos\\ de\\ clase} w_p",
            "\\text{Tasa de Error}_{LOOCV}(k) = \\frac{\\text{clasificaciones incorrectas}}{N}",
        ],
    },
    "svm_dual": {
        "title": "SVM - Forma Dual (Hard Margin)",
        "sections": [
            {
                "name": "Introducción a Máquinas de Soporte Vectorial",
                "content": """\
Las Máquinas de Soporte Vectorial (SVM, por sus siglas en inglés) son un algoritmo de clasificación 
potente y con una base teórica sólida, considerado uno de los más populares y precisos. Su rendimiento 
es excepcional en aplicaciones con datos de alta dimensionalidad, como la clasificación de texto y la 
bioinformática, donde a menudo se considera el algoritmo más preciso disponible.

La estrategia de una SVM se puede resumir como: "la apuesta más segura para una línea divisoria es 
aquella que está lo más lejos posible de todos los puntos de datos conocidos". Al encontrar la frontera 
de decisión con el margen más amplio, la SVM no solo separa los datos de entrenamiento, sino que también 
maximiza la probabilidad de clasificar correctamente nuevos datos, conectando el concepto geométrico de 
un margen amplio con el objetivo práctico de una generalización robusta."""
            },
            {
                "name": "Principio Teórico: Encontrar el Hiperplano Óptimo",
                "content": """\
Una SVM es un sistema de aprendizaje lineal que construye un clasificador de dos clases. Su intuición 
geométrica es simple pero poderosa: de entre los infinitos hiperplanos (líneas en 2D, planos en 3D, etc.) 
que podrían separar los ejemplos de entrenamiento positivos y negativos, la SVM encuentra aquel que tiene 
el margen más grande posible. El margen es el espacio o "calle" entre los puntos de datos más cercanos de 
cada clase.

Este hiperplano óptimo se convierte en la frontera de decisión. Los puntos de datos que se encuentran 
exactamente en el borde del margen se denominan vectores de soporte, ya que son los únicos puntos que 
"soportan" o definen la frontera. La razón para maximizar el margen se basa en la teoría del aprendizaje 
computacional, que demuestra que un margen más grande conduce a una minimización del riesgo estructural, 
lo que mejora la capacidad de generalización del modelo."""
            },
            {
                "name": "Formulación Matemática del SVM Lineal (Caso Separable)",
                "content": """\
En un espacio de datos, un hiperplano se define por la ecuación:

(w · x) + b = 0

Donde w es un vector normal (perpendicular) al hiperplano y b es un término de sesgo o bias. Para definir 
el margen, se utilizan dos hiperplanos paralelos, H+ y H-, que pasan por los puntos más cercanos de cada 
clase:

* H+: (w · x) + b = 1
* H-: (w · x) + b = -1

El margen entre estos dos hiperplanos se puede calcular como 2 / ||w||. Por lo tanto, maximizar el margen 
es equivalente a minimizar la norma del vector w, específicamente (w · w) / 2.

El problema de optimización para un caso linealmente separable se formula de la siguiente manera:

* Minimizar: (w · w) / 2
* Sujeto a: yᵢ((w · xᵢ) + b) ≥ 1, para cada ejemplo de entrenamiento (xᵢ, yᵢ).

Esta restricción asegura que todos los puntos de datos estén clasificados correctamente y se encuentren en 
el lado correcto del margen."""
            },
            {
                "name": "La Forma Dual y la Matriz de Gram",
                "content": """\
El problema primal de optimización puede transformarse en su forma dual utilizando multiplicadores de 
Lagrange. La forma dual tiene varias ventajas computacionales y teóricas importantes.

La forma dual del problema SVM es:

Maximizar W(α) = Σᵢ αᵢ - (1/2) Σᵢ Σⱼ αᵢ αⱼ yᵢ yⱼ (xᵢ · xⱼ)

Sujeto a:
1. Σᵢ αᵢ yᵢ = 0 (restricción de igualdad)
2. αᵢ ≥ 0 para todo i (restricción de no negatividad)

El término clave (xᵢ · xⱼ) es el producto punto entre los vectores de entrada. Este producto punto forma 
la matriz de Gram G, donde Gᵢⱼ = xᵢ · xⱼ.

La matriz de Gram es simétrica (Gᵢⱼ = Gⱼᵢ) y captura todas las similitudes entre pares de vectores de 
entrenamiento. Esta matriz es fundamental porque:

* Reduce el problema a trabajar solo con productos punto entre vectores
* Permite aplicar el "kernel trick" para espacios de características no lineales
* Simplifica el cálculo de la función objetivo dual"""
            },
            {
                "name": "Construcción de la Función Objetivo Dual",
                "content": """\
La función objetivo dual W(α) tiene dos componentes principales:

1. **Término Lineal:** Σᵢ αᵢ
   - Suma directa de todos los multiplicadores de Lagrange

2. **Término Cuadrático:** -(1/2) Σᵢ Σⱼ αᵢ αⱼ yᵢ yⱼ Gᵢⱼ
   - Involucra productos de multiplicadores
   - Incluye las clases yᵢ, yⱼ que pueden ser +1 o -1
   - Utiliza los elementos de la matriz de Gram Gᵢⱼ

Para desarrollar el término cuadrático, se consideran:

* **Términos cuadrados (i = j):** αᵢ² yᵢ² Gᵢᵢ = αᵢ² Gᵢᵢ (ya que yᵢ² = 1)
* **Términos cruzados (i ≠ j):** Como la matriz G es simétrica, cada par (i,j) y (j,i) contribuye 
  igual, resultando en 2αᵢ αⱼ yᵢ yⱼ Gᵢⱼ

La restricción de igualdad Σᵢ αᵢ yᵢ = 0 asegura que la suma ponderada de los multiplicadores (ponderada 
por las clases) sea cero, lo cual es necesario para la optimalidad del problema dual."""
            },
            {
                "name": "Vectores de Soporte y Solución",
                "content": """\
Una vez resuelto el problema de optimización dual, los multiplicadores de Lagrange αᵢ que resultan ser 
mayores que cero corresponden a los vectores de soporte. Estos son los puntos de datos que:

* Se encuentran exactamente en los hiperplanos de margen (H+ o H-)
* Definen completamente el hiperplano separador óptimo
* Son los únicos puntos relevantes para la clasificación

Si se eliminara cualquier punto que no sea un vector de soporte, el hiperplano óptimo no cambiaría. Esta 
es una de las propiedades más importantes de las SVM: la solución depende solo de un subconjunto pequeño 
de los datos de entrenamiento.

Una vez encontrados los αᵢ óptimos, se pueden calcular:

* El vector de pesos: w = Σᵢ αᵢ yᵢ xᵢ
* El sesgo b usando cualquier vector de soporte

La regla de decisión para clasificar una nueva instancia z es:

sign((w · z) + b) = sign(Σᵢ αᵢ yᵢ (xᵢ · z) + b)

Esta formulación es computacionalmente poderosa porque la decisión para un nuevo punto z depende únicamente 
del producto escalar con los pocos ejemplos de entrenamiento que son vectores de soporte, en lugar de con 
todo el conjunto de datos."""
            },
            {
                "name": "Ventajas y Desventajas",
                "content": """\
Ventajas:
- Base teórica sólida: El principio de maximización del margen tiene una fuerte justificación en la 
  teoría del aprendizaje computacional
- Excelente con alta dimensionalidad: Funciona muy bien con datos de muchas características, como los 
  documentos de texto
- Alta precisión: Es considerado uno de los algoritmos más precisos para la clasificación de texto y 
  otras tareas complejas
- Dependencia de vectores de soporte: Solo necesita almacenar los vectores de soporte, no todo el 
  conjunto de entrenamiento

Desventajas:
- Clasificador binario: Su forma básica solo construye clasificadores de dos clases. Se requieren 
  técnicas adicionales para problemas multiclase
- Requiere datos numéricos: El algoritmo opera sobre vectores de características numéricas, lo que 
  requiere la conversión de datos categóricos
- Intensivo en cómputo: El entrenamiento de una SVM puede ser computacionalmente intensivo, especialmente 
  con grandes conjuntos de datos
- Caso ideal poco común: Los datos rara vez son perfectamente separables linealmente, por lo que se debe 
  utilizar el enfoque de margen suave, que introduce el hiperparámetro C"""
            },
        ],
        "formulas": [
            "(w \\cdot x) + b = 0 \\quad \\text{(Hiperplano)}",
            "H^+: (w \\cdot x) + b = 1",
            "H^-: (w \\cdot x) + b = -1",
            "\\text{Margen} = \\frac{2}{||w||}",
            "G_{ij} = x_i \\cdot x_j \\quad \\text{(Matriz de Gram)}",
            "W(\\boldsymbol{\\alpha}) = \\sum_{i=1}^{n} \\alpha_i - \\frac{1}{2} \\sum_{i=1}^{n} \\sum_{j=1}^{n} \\alpha_i \\alpha_j y_i y_j G_{ij}",
            "\\sum_{i=1}^{n} \\alpha_i y_i = 0 \\quad \\text{(Restricción de igualdad)}",
            "\\alpha_i \\ge 0 \\quad \\text{para todo } i",
            "\\mathbf{w} = \\sum_{i=1}^{n} \\alpha_i y_i \\mathbf{x}_i",
            "\\text{sign}((\\mathbf{w} \\cdot \\mathbf{z}) + b) = \\text{sign}\\left(\\sum_{i=1}^{n} \\alpha_i y_i (\\mathbf{x}_i \\cdot \\mathbf{z}) + b\\right)",
        ],
    },
}


def get_theory_content(category):
    """Devuelve una copia del contenido teórico para la categoría solicitada."""
    return deepcopy(THEORY_CONTENT.get(category))
