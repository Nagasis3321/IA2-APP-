"""
Naive Bayes con Histograma
Clasificación utilizando Naive Bayes con estimación de probabilidades mediante histogramas.
"""

import numpy as np
from collections import defaultdict


class NaiveBayesHistogram:
    """
    Implementa el clasificador Naive Bayes usando histogramas para datos continuos.
    """
    
    def __init__(self, histogram_data, class_priors, total_samples):
        """
        Inicializa el clasificador Naive Bayes con histograma.
        
        Args:
            histogram_data: Diccionario con estructura:
                {
                    'Sc': {
                        'ranges': [(-inf, -1.5), (-1.5, 1), ...],
                        'C1': [freq1, freq2, ...],
                        'C2': [freq1, freq2, ...],
                        'C3': [freq1, freq2, ...]
                    },
                    'Co': {
                        'ranges': [(-inf, -900), (-900, -200), ...],
                        'C1': [freq1, freq2, ...],
                        'C2': [freq1, freq2, ...],
                        'C3': [freq1, freq2, ...]
                    }
                }
            class_priors: Diccionario con probabilidades a priori {'C1': 0.2, 'C2': 0.3, 'C3': 0.5}
            total_samples: Número total de muestras de entrenamiento
        """
        self.histogram_data = histogram_data
        self.class_priors = class_priors
        self.total_samples = total_samples
        self.classes = list(class_priors.keys())
        
        # Calcular totales por clase
        self.class_totals = {
            class_name: total_samples * prior
            for class_name, prior in class_priors.items()
        }
    
    def find_range_index(self, value, ranges):
        """
        Encuentra el índice del rango al que pertenece un valor.
        
        Args:
            value: Valor a clasificar
            ranges: Lista de tuplas (min, max) que definen los rangos
            
        Returns:
            Índice del rango correspondiente
        """
        for i, (min_val, max_val) in enumerate(ranges):
            # Validar que el rango tenga al menos un límite definido
            if min_val is None and max_val is None:
                # Rango (-inf, +inf) - acepta cualquier valor
                return i
            
            if min_val is None:  # Rango (-inf, max)
                if max_val is not None and value < max_val:
                    return i
            elif max_val is None:  # Rango (min, +inf)
                if min_val is not None and value >= min_val:
                    return i
            else:  # Rango [min, max)
                if min_val is not None and max_val is not None:
                    if min_val <= value < max_val:
                        return i
        
        # Si no se encuentra, retornar el último rango
        return len(ranges) - 1
    
    def calculate_conditional_probability(self, attribute, value, class_name):
        """
        Calcula P(Atributo = valor | Clase) usando el histograma.
        
        Args:
            attribute: Nombre del atributo ('Sc' o 'Co')
            value: Valor del atributo
            class_name: Nombre de la clase ('C1', 'C2', 'C3')
            
        Returns:
            Probabilidad condicional
        """
        attr_data = self.histogram_data[attribute]
        ranges = attr_data['ranges']
        frequencies = attr_data[class_name]
        
        # Encontrar el rango al que pertenece el valor
        range_idx = self.find_range_index(value, ranges)
        
        # Obtener la frecuencia en ese rango para esta clase
        frequency = frequencies[range_idx]
        
        # Calcular probabilidad: frecuencia / total de muestras de la clase
        total_class_samples = self.class_totals[class_name]
        
        # Usar suavizado de Laplace para evitar probabilidades cero
        if total_class_samples == 0:
            return 1e-10
        
        probability = frequency / total_class_samples
        
        # Si la probabilidad es cero, usar un valor muy pequeño
        if probability == 0:
            probability = 1e-10
        
        return probability
    
    def classify(self, sample):
        """
        Clasifica una muestra usando Naive Bayes con histograma.
        
        Args:
            sample: Diccionario con valores de atributos {'Sc': valor, 'Co': valor}
            
        Returns:
            Diccionario con resultados de clasificación
        """
        # Calcular probabilidades a posteriori para cada clase
        posterior_probs = {}
        
        for class_name in self.classes:
            # P(Clase | Atributos) ∝ P(Clase) * P(Atributo1 | Clase) * P(Atributo2 | Clase) * ...
            
            # Probabilidad a priori
            prior = self.class_priors[class_name]
            
            # Producto de probabilidades condicionales
            conditional_product = 1.0
            for attribute, value in sample.items():
                cond_prob = self.calculate_conditional_probability(attribute, value, class_name)
                conditional_product *= cond_prob
            
            # Probabilidad a posteriori (sin normalizar)
            posterior_probs[class_name] = prior * conditional_product
        
        # Normalizar probabilidades (opcional, pero útil para interpretación)
        total = sum(posterior_probs.values())
        if total > 0:
            normalized_probs = {k: v / total for k, v in posterior_probs.items()}
        else:
            normalized_probs = posterior_probs
        
        # Clase asignada (Máxima Probabilidad a Posteriori - MAP)
        predicted_class = max(posterior_probs, key=posterior_probs.get)
        
        return {
            'predicted_class': predicted_class,
            'posterior_probs': posterior_probs,
            'normalized_probs': normalized_probs
        }
    
    def print_classification(self, sample, result):
        """
        Imprime los resultados de clasificación de forma legible.
        """
        print("\n" + "="*60)
        print("CLASIFICACIÓN NAIVE BAYES CON HISTOGRAMA")
        print("="*60)
        print(f"\nMuestra: {sample}")
        print(f"\nClase asignada: {result['predicted_class']}")
        print("\nProbabilidades a posteriori (sin normalizar):")
        for class_name, prob in result['posterior_probs'].items():
            print(f"  P({class_name} | muestra) = {prob:.10e}")
        print("\nProbabilidades normalizadas:")
        for class_name, prob in result['normalized_probs'].items():
            print(f"  P({class_name} | muestra) = {prob:.6f} ({prob*100:.2f}%)")
        print("="*60 + "\n")


def ejemplo_ejercicio_2():
    """
    Ejemplo del Ejercicio 2: Naive Bayes con Histograma
    Nota: Los datos del histograma deben ser completados según la tabla del ejercicio.
    """
    print("\n" + "="*60)
    print("EJERCICIO 2: NAIVE BAYES CON HISTOGRAMA")
    print("="*60)
    
    # Definir estructura del histograma
    # Nota: Estos son datos de ejemplo. Debes completar con los datos reales de la tabla.
    histogram_data = {
        'Sc': {
            'ranges': [
                (None, -1.5),      # (-inf, -1.5)
                (-1.5, 1),         # [-1.5, 1)
                (1, None)          # [1, +inf) - ejemplo, completar según tabla
            ],
            'C1': [2, 21000, 0],   # Frecuencias para C1 en cada rango de Sc
            'C2': [10, 10000, 0],  # Frecuencias para C2 en cada rango de Sc
            'C3': [20, 60000, 0]   # Frecuencias para C3 en cada rango de Sc
        },
        'Co': {
            'ranges': [
                (None, -900),      # (-inf, -900]
                (-900, -200),      # (-900, -200]
                (-200, 1500),      # (-200, 1500) - ejemplo, completar según tabla
                (1500, None)       # [1500, +inf)
            ],
            'C1': [4, 8, 0, 12],   # Frecuencias para C1 en cada rango de Co
            'C2': [4, 2000, 0, 16], # Frecuencias para C2 en cada rango de Co
            'C3': [20, 20, 0, 20]  # Frecuencias para C3 en cada rango de Co
        }
    }
    
    # Probabilidades a priori
    class_priors = {
        'C1': 0.20,  # 20%
        'C2': 0.30,  # 30%
        'C3': 0.50   # 50%
    }
    
    # Total de muestras
    total_samples = 250000
    
    # Crear clasificador
    nb = NaiveBayesHistogram(histogram_data, class_priors, total_samples)
    
    # Clasificar muestras
    muestras = [
        {'Sc': -1.4, 'Co': 3500},  # N1
        {'Sc': -4, 'Co': -800}      # N2
    ]
    
    for i, muestra in enumerate(muestras, 1):
        print(f"\n--- Clasificando muestra N{i} ---")
        result = nb.classify(muestra)
        nb.print_classification(muestra, result)
    
    return nb


if __name__ == "__main__":
    ejemplo_ejercicio_2()





