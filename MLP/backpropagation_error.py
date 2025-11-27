"""
Backpropagation - Cálculo de Error Global y Criterio de Parada
Calcula el error global de una iteración y evalúa si el entrenamiento debe detenerse.
"""

import numpy as np


class BackpropagationError:
    """
    Calcula el error global de una iteración de entrenamiento y evalúa criterios de parada.
    """
    
    def __init__(self, min_acceptable_error=0.097):
        """
        Inicializa el calculador de errores.
        
        Args:
            min_acceptable_error: Error mínimo aceptable para criterio de parada
        """
        self.min_acceptable_error = min_acceptable_error
    
    def calculate_pattern_error(self, output_errors):
        """
        Calcula el error cuadrático para un patrón.
        
        Args:
            output_errors: Lista o diccionario con errores de salida [ES1, ES2] o {'S1': error, 'S2': error}
            
        Returns:
            Error cuadrático del patrón
        """
        if isinstance(output_errors, dict):
            errors = list(output_errors.values())
        else:
            errors = output_errors
        
        # Error cuadrático: E = 0.5 * sum(error^2)
        error_squared = sum(e ** 2 for e in errors)
        pattern_error = 0.5 * error_squared
        
        return pattern_error
    
    def calculate_global_error(self, patterns_errors):
        """
        Calcula el error global del epoch (promedio de errores de todos los patrones).
        
        Args:
            patterns_errors: Lista de errores por patrón [E1, E2, E3, ...]
            
        Returns:
            Error global del epoch
        """
        if len(patterns_errors) == 0:
            return 0.0
        
        global_error = np.mean(patterns_errors)
        return global_error
    
    def evaluate_stopping_criterion(self, global_error):
        """
        Evalúa si el entrenamiento debe detenerse según el criterio de error mínimo.
        
        Args:
            global_error: Error global calculado
            
        Returns:
            Diccionario con resultado de la evaluación
        """
        should_stop = global_error <= self.min_acceptable_error
        
        return {
            'global_error': global_error,
            'min_acceptable_error': self.min_acceptable_error,
            'should_stop': should_stop,
            'reason': 'Error global alcanzó el mínimo aceptable' if should_stop 
                     else 'Error global aún mayor que el mínimo aceptable'
        }
    
    def process_iteration(self, iteration_data):
        """
        Procesa una iteración completa: calcula errores por patrón y error global,
        y evalúa el criterio de parada.
        
        Args:
            iteration_data: Lista de diccionarios, cada uno con errores de salida por patrón
                [
                    {'S1': ES1_patron1, 'S2': ES2_patron1},
                    {'S1': ES1_patron2, 'S2': ES2_patron2},
                    ...
                ]
                O lista de listas: [[ES1, ES2], [ES1, ES2], ...]
        
        Returns:
            Diccionario con todos los resultados
        """
        # Calcular error por patrón
        patterns_errors = []
        for pattern_data in iteration_data:
            pattern_error = self.calculate_pattern_error(pattern_data)
            patterns_errors.append(pattern_error)
        
        # Calcular error global
        global_error = self.calculate_global_error(patterns_errors)
        
        # Evaluar criterio de parada
        stopping_evaluation = self.evaluate_stopping_criterion(global_error)
        
        return {
            'patterns_errors': patterns_errors,
            'global_error': global_error,
            'stopping_evaluation': stopping_evaluation,
            'num_patterns': len(iteration_data)
        }
    
    def print_results(self, results):
        """
        Imprime los resultados de forma legible.
        """
        print("\n" + "="*60)
        print("CÁLCULO DE ERROR GLOBAL - BACKPROPAGATION")
        print("="*60)
        
        print(f"\nNúmero de patrones procesados: {results['num_patterns']}")
        
        print("\n--- Errores por Patrón ---")
        for i, pattern_error in enumerate(results['patterns_errors'], 1):
            print(f"  Patrón {i}: {pattern_error:.6f}")
        
        print(f"\n--- Error Global del Epoch ---")
        print(f"  Error Global: {results['global_error']:.6f}")
        
        print(f"\n--- Criterio de Parada ---")
        eval_result = results['stopping_evaluation']
        print(f"  Error Mínimo Aceptable: {eval_result['min_acceptable_error']:.6f}")
        print(f"  Error Global Calculado: {eval_result['global_error']:.6f}")
        print(f"  ¿Debe detenerse el entrenamiento? {eval_result['should_stop']}")
        print(f"  Razón: {eval_result['reason']}")
        print("="*60 + "\n")


def ejemplo_ejercicio_4():
    """
    Ejemplo del Ejercicio 4: Backpropagation - Error Global
    """
    print("\n" + "="*60)
    print("EJERCICIO 4: BACKPROPAGATION - ERROR GLOBAL Y CRITERIO DE PARADA")
    print("="*60)
    
    # Datos de la iteración 5 según el ejercicio
    # Formato: [ES1, ES2] para cada patrón
    iteration_5_data = [
        {'S1': 0.22, 'S2': 0.16},  # Patrón 1
        {'S1': 0.12, 'S2': 0.11},  # Patrón 2
        {'S1': 0.27, 'S2': 0.16},  # Patrón 3
        {'S1': 0.15, 'S2': 0.10},  # Patrón 4 (ejemplo)
        {'S1': 0.20, 'S2': 0.14},  # Patrón 5 (ejemplo)
        {'S1': 0.18, 'S2': 0.12},  # Patrón 6 (ejemplo)
        {'S1': 0.25, 'S2': 0.15},  # Patrón 7 (ejemplo)
        {'S1': 0.19, 'S2': 0.13},  # Patrón 8 (ejemplo)
        {'S1': 0.21, 'S2': 0.17},  # Patrón 9 (ejemplo)
        {'S1': 0.44, 'S2': 0.55}   # Patrón 10
    ]
    
    # Error mínimo aceptable
    min_error = 0.097
    
    # Crear calculador de errores
    bp_error = BackpropagationError(min_acceptable_error=min_error)
    
    print(f"\nDatos de la Iteración 5:")
    print(f"  Número de patrones: {len(iteration_5_data)}")
    print(f"  Error mínimo aceptable: {min_error}")
    
    # Procesar iteración
    results = bp_error.process_iteration(iteration_5_data)
    
    # Mostrar resultados
    bp_error.print_results(results)
    
    # Ejemplo adicional: mostrar cómo cambiaría con diferentes valores
    print("\n" + "-"*60)
    print("Ejemplo: Cambiando el error mínimo aceptable")
    print("-"*60)
    
    for min_err in [0.05, 0.097, 0.15]:
        bp_test = BackpropagationError(min_acceptable_error=min_err)
        results_test = bp_test.process_iteration(iteration_5_data)
        eval_result = results_test['stopping_evaluation']
        print(f"\nError mínimo = {min_err:.3f}: "
              f"Error global = {eval_result['global_error']:.6f}, "
              f"¿Detener? {eval_result['should_stop']}")
    
    return results


if __name__ == "__main__":
    ejemplo_ejercicio_4()





