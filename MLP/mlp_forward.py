"""
Perceptrón Multicapa (MLP) - Forward Propagation
Calcula las salidas y errores de una red neuronal con propagación hacia adelante.
"""

import numpy as np
import math


class MLPForward:
    """
    Implementa una Red Neuronal Multicapa con propagación hacia adelante.
    Arquitectura: 2 entradas -> 2 neuronas ocultas -> 2 salidas
    """
    
    def __init__(self, weights_hidden, weights_output, learning_rate=0.8):
        """
        Inicializa la red MLP con los pesos dados.
        
        Args:
            weights_hidden: Diccionario con pesos de entrada a capa oculta
                {'O1': {'X1': w, 'X2': w}, 'O2': {'X1': w, 'X2': w}}
            weights_output: Diccionario con pesos de capa oculta a salida
                {'S1': {'O1': w, 'O2': w}, 'S2': {'O1': w, 'O2': w}}
            learning_rate: Tasa de aprendizaje (alpha)
        """
        self.weights_hidden = weights_hidden
        self.weights_output = weights_output
        self.learning_rate = learning_rate
        
    def sigmoid(self, x):
        """
        Función de transferencia sigmoidal.
        
        Args:
            x: Valor de entrada neta
            
        Returns:
            Valor de activación sigmoidal
        """
        # Evitar overflow
        x = np.clip(x, -500, 500)
        return 1 / (1 + math.exp(-x))
    
    def forward_propagation(self, inputs, desired_outputs):
        """
        Realiza la propagación hacia adelante y calcula errores.
        
        Args:
            inputs: Diccionario con valores de entrada {'X1': valor, 'X2': valor}
            desired_outputs: Diccionario con salidas deseadas {'S1': valor, 'S2': valor}
            
        Returns:
            Diccionario con resultados completos del forward propagation
        """
        X1 = inputs['X1']
        X2 = inputs['X2']
        
        # === CAPA OCULTA ===
        # Cálculo de entrada neta para O1
        net_O1 = (X1 * self.weights_hidden['O1']['X1'] + 
                  X2 * self.weights_hidden['O1']['X2'])
        
        # Cálculo de entrada neta para O2
        net_O2 = (X1 * self.weights_hidden['O2']['X1'] + 
                  X2 * self.weights_hidden['O2']['X2'])
        
        # Activación de capa oculta (Sigmoidal)
        Y_O1 = self.sigmoid(net_O1)
        Y_O2 = self.sigmoid(net_O2)
        
        # === CAPA DE SALIDA ===
        # Cálculo de entrada neta para S1
        net_S1 = (Y_O1 * self.weights_output['S1']['O1'] + 
                  Y_O2 * self.weights_output['S1']['O2'])
        
        # Cálculo de entrada neta para S2
        net_S2 = (Y_O1 * self.weights_output['S2']['O1'] + 
                  Y_O2 * self.weights_output['S2']['O2'])
        
        # Activación de capa de salida (Sigmoidal)
        Y_S1 = self.sigmoid(net_S1)
        Y_S2 = self.sigmoid(net_S2)
        
        # === CÁLCULO DE ERRORES ===
        dS1 = desired_outputs['S1']
        dS2 = desired_outputs['S2']
        
        # Errores simples (diferencia)
        error_S1 = dS1 - Y_S1
        error_S2 = dS2 - Y_S2
        
        # Error cuadrático por salida
        error_cuadratico_S1 = 0.5 * (error_S1 ** 2)
        error_cuadratico_S2 = 0.5 * (error_S2 ** 2)
        
        # Error global cuadrático
        error_global = error_cuadratico_S1 + error_cuadratico_S2
        
        # Retornar todos los resultados
        results = {
            'capa_oculta': {
                'net_O1': net_O1,
                'net_O2': net_O2,
                'Y_O1': Y_O1,
                'Y_O2': Y_O2
            },
            'capa_salida': {
                'net_S1': net_S1,
                'net_S2': net_S2,
                'Y_S1': Y_S1,
                'Y_S2': Y_S2
            },
            'errores': {
                'error_S1': error_S1,
                'error_S2': error_S2,
                'error_cuadratico_S1': error_cuadratico_S1,
                'error_cuadratico_S2': error_cuadratico_S2,
                'error_global': error_global
            }
        }
        
        return results
    
    def print_results(self, results):
        """
        Imprime los resultados de forma legible.
        """
        print("\n" + "="*60)
        print("RESULTADOS DE FORWARD PROPAGATION")
        print("="*60)
        
        print("\n--- CAPA OCULTA ---")
        print(f"Entrada neta O1: {results['capa_oculta']['net_O1']:.6f}")
        print(f"Salida O1 (Sigmoidal): {results['capa_oculta']['Y_O1']:.6f}")
        print(f"Entrada neta O2: {results['capa_oculta']['net_O2']:.6f}")
        print(f"Salida O2 (Sigmoidal): {results['capa_oculta']['Y_O2']:.6f}")
        
        print("\n--- CAPA DE SALIDA ---")
        print(f"Entrada neta S1: {results['capa_salida']['net_S1']:.6f}")
        print(f"Salida S1 (Sigmoidal): {results['capa_salida']['Y_S1']:.6f}")
        print(f"Entrada neta S2: {results['capa_salida']['net_S2']:.6f}")
        print(f"Salida S2 (Sigmoidal): {results['capa_salida']['Y_S2']:.6f}")
        
        print("\n--- ERRORES ---")
        print(f"Error S1: {results['errores']['error_S1']:.6f}")
        print(f"Error S2: {results['errores']['error_S2']:.6f}")
        print(f"Error Cuadrático S1: {results['errores']['error_cuadratico_S1']:.6f}")
        print(f"Error Cuadrático S2: {results['errores']['error_cuadratico_S2']:.6f}")
        print(f"Error Global Cuadrático: {results['errores']['error_global']:.6f}")
        print("="*60 + "\n")


def ejemplo_ejercicio_1():
    """
    Ejemplo del Ejercicio 1: MLP Forward Propagation
    """
    print("\n" + "="*60)
    print("EJERCICIO 1: PERCEPTRÓN MULTICAPA - FORWARD PROPAGATION")
    print("="*60)
    
    # Definir pesos según el ejercicio
    weights_hidden = {
        'O1': {'X1': 0.50, 'X2': 1.50},
        'O2': {'X1': 0.90, 'X2': 1.20}
    }
    
    weights_output = {
        'S1': {'O1': 1.00, 'O2': 1.80},
        'S2': {'O1': 1.40, 'O2': 2.30}
    }
    
    # Crear instancia de MLP
    mlp = MLPForward(weights_hidden, weights_output, learning_rate=0.8)
    
    # Definir entradas
    inputs = {'X1': 2, 'X2': 3}
    
    # Definir salidas deseadas
    desired_outputs = {'S1': 1, 'S2': 0}
    
    print(f"\nEntradas: X1 = {inputs['X1']}, X2 = {inputs['X2']}")
    print(f"Salidas deseadas: dS1 = {desired_outputs['S1']}, dS2 = {desired_outputs['S2']}")
    
    # Realizar forward propagation
    results = mlp.forward_propagation(inputs, desired_outputs)
    
    # Mostrar resultados
    mlp.print_results(results)
    
    return results


if __name__ == "__main__":
    ejemplo_ejercicio_1()





