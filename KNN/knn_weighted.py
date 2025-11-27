"""
k-Vecinos Más Cercanos (k-NN) Ponderado
Clasificación utilizando k-NN con ponderación por inversa de la distancia.
"""

import numpy as np
import math
from collections import defaultdict


class KNNWeighted:
    """
    Implementa el algoritmo k-NN ponderado con diferentes métricas de distancia.
    """
    
    def __init__(self, k=3, distance_metric='euclidean'):
        """
        Inicializa el clasificador k-NN ponderado.
        
        Args:
            k: Número de vecinos a considerar
            distance_metric: Métrica de distancia ('euclidean', 'manhattan', 'chebyshev')
        """
        self.k = k
        self.distance_metric = distance_metric
        self.training_data = None
        self.training_labels = None
    
    def fit(self, X, y):
        """
        Entrena el clasificador con los datos de entrenamiento.
        
        Args:
            X: Lista de listas o array numpy con características [instancia1, instancia2, ...]
               Cada instancia es una lista de valores [x1, x2, x3, ...]
            y: Lista o array con las etiquetas/clases correspondientes
        """
        self.training_data = np.array(X)
        self.training_labels = np.array(y)
    
    def euclidean_distance(self, point1, point2):
        """
        Calcula la distancia euclidiana entre dos puntos.
        
        Args:
            point1: Punto 1 como array o lista
            point2: Punto 2 como array o lista
            
        Returns:
            Distancia euclidiana
        """
        point1 = np.array(point1)
        point2 = np.array(point2)
        return np.sqrt(np.sum((point1 - point2) ** 2))
    
    def manhattan_distance(self, point1, point2):
        """
        Calcula la distancia Manhattan (Taxicab) entre dos puntos.
        
        Args:
            point1: Punto 1 como array o lista
            point2: Punto 2 como array o lista
            
        Returns:
            Distancia Manhattan
        """
        point1 = np.array(point1)
        point2 = np.array(point2)
        return np.sum(np.abs(point1 - point2))
    
    def chebyshev_distance(self, point1, point2):
        """
        Calcula la distancia Chebyshev entre dos puntos.
        
        Args:
            point1: Punto 1 como array o lista
            point2: Punto 2 como array o lista
            
        Returns:
            Distancia Chebyshev
        """
        point1 = np.array(point1)
        point2 = np.array(point2)
        return np.max(np.abs(point1 - point2))
    
    def calculate_distance(self, point1, point2):
        """
        Calcula la distancia entre dos puntos usando la métrica especificada.
        
        Args:
            point1: Punto 1
            point2: Punto 2
            
        Returns:
            Distancia según la métrica seleccionada
        """
        if self.distance_metric == 'euclidean':
            return self.euclidean_distance(point1, point2)
        elif self.distance_metric == 'manhattan':
            return self.manhattan_distance(point1, point2)
        elif self.distance_metric == 'chebyshev':
            return self.chebyshev_distance(point1, point2)
        else:
            raise ValueError(f"Métrica de distancia desconocida: {self.distance_metric}")
    
    def predict(self, sample):
        """
        Predice la clase de una muestra usando k-NN ponderado.
        
        Args:
            sample: Muestra a clasificar como lista o array [x1, x2, x3, ...]
            
        Returns:
            Diccionario con resultados de clasificación
        """
        if self.training_data is None:
            raise ValueError("El clasificador no ha sido entrenado. Llame a fit() primero.")
        
        sample = np.array(sample)
        
        # Calcular distancias a todas las instancias de entrenamiento
        distances = []
        for i, training_instance in enumerate(self.training_data):
            dist = self.calculate_distance(sample, training_instance)
            distances.append({
                'index': i,
                'distance': dist,
                'class': self.training_labels[i]
            })
        
        # Ordenar por distancia (menor a mayor)
        distances.sort(key=lambda x: x['distance'])
        
        # Seleccionar los k vecinos más cercanos
        k_neighbors = distances[:self.k]
        
        # Calcular pesos (inversa de la distancia)
        # Si la distancia es cero, asignar peso infinito (o muy grande)
        weights = []
        for neighbor in k_neighbors:
            if neighbor['distance'] == 0:
                # Si hay coincidencia exacta, retornar esa clase directamente
                return {
                    'predicted_class': neighbor['class'],
                    'neighbors': k_neighbors,
                    'weights': [float('inf') if n['distance'] == 0 else 1/n['distance'] for n in k_neighbors],
                    'class_scores': {neighbor['class']: float('inf')}
                }
            else:
                weight = 1 / neighbor['distance']
                weights.append(weight)
        
        # Calcular puntuación ponderada por clase
        class_scores = defaultdict(float)
        for i, neighbor in enumerate(k_neighbors):
            class_scores[neighbor['class']] += weights[i]
        
        # Clase asignada (la de mayor puntuación)
        predicted_class = max(class_scores, key=class_scores.get)
        
        return {
            'predicted_class': predicted_class,
            'neighbors': k_neighbors,
            'weights': weights,
            'class_scores': dict(class_scores)
        }
    
    def print_classification(self, sample, result):
        """
        Imprime los resultados de clasificación de forma legible.
        """
        print("\n" + "="*60)
        print(f"CLASIFICACIÓN k-NN PONDERADO (k={self.k}, distancia={self.distance_metric})")
        print("="*60)
        print(f"\nMuestra a clasificar: {sample}")
        print(f"\nClase asignada: {result['predicted_class']}")
        
        print(f"\n--- {self.k} Vecinos Más Cercanos ---")
        for i, neighbor in enumerate(result['neighbors'], 1):
            weight = result['weights'][i-1] if i-1 < len(result['weights']) else 0
            print(f"  Vecino {i}: Instancia I{neighbor['index']+1}, "
                  f"Clase={neighbor['class']}, "
                  f"Distancia={neighbor['distance']:.6f}, "
                  f"Peso={weight:.6f}")
        
        print("\n--- Puntuaciones Ponderadas por Clase ---")
        for class_name, score in sorted(result['class_scores'].items()):
            print(f"  {class_name}: {score:.6f}")
        print("="*60 + "\n")


def ejemplo_ejercicio_3():
    """
    Ejemplo del Ejercicio 3: k-NN Ponderado
    """
    print("\n" + "="*60)
    print("EJERCICIO 3: k-VECINOS MÁS CERCANOS (k-NN) PONDERADO")
    print("="*60)
    
    # Datos de entrenamiento según el ejercicio
    # Formato: [X1, X2, X3]
    X_train = [
        [9.2, 5.2, 1.3],  # I1
        [8.7, 7.9, 1.4],  # I2
        [5.7, 4.1, 2.1],  # I3
        [4.7, 5.8, 1.8],  # I4
        [7.0, 4.6, 1.4],  # I5
        [2.4, 3.4, 2.0]   # I6
    ]
    
    y_train = ['C1', 'C1', 'C2', 'C2', 'C1', 'C2']
    
    # Crear y entrenar clasificador
    knn = KNNWeighted(k=3, distance_metric='euclidean')
    knn.fit(X_train, y_train)
    
    # Muestra a clasificar
    sample = [1.0, 1.0, 1.0]  # N
    
    print(f"\nDatos de entrenamiento:")
    for i, (inst, label) in enumerate(zip(X_train, y_train), 1):
        print(f"  I{i}: {inst} -> {label}")
    
    # Clasificar
    result = knn.predict(sample)
    knn.print_classification(sample, result)
    
    # Probar con diferentes valores de k
    print("\n" + "-"*60)
    print("Probando con diferentes valores de k:")
    print("-"*60)
    
    for k_value in [1, 3, 5]:
        knn_k = KNNWeighted(k=k_value, distance_metric='euclidean')
        knn_k.fit(X_train, y_train)
        result_k = knn_k.predict(sample)
        print(f"\nk={k_value}: Clase asignada = {result_k['predicted_class']}")
    
    # Probar con diferentes métricas de distancia
    print("\n" + "-"*60)
    print("Probando con diferentes métricas de distancia (k=3):")
    print("-"*60)
    
    for metric in ['euclidean', 'manhattan', 'chebyshev']:
        knn_metric = KNNWeighted(k=3, distance_metric=metric)
        knn_metric.fit(X_train, y_train)
        result_metric = knn_metric.predict(sample)
        print(f"\n{metric.capitalize()}: Clase asignada = {result_metric['predicted_class']}")
    
    return knn


if __name__ == "__main__":
    ejemplo_ejercicio_3()





