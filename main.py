"""
Script Principal - Ejercicios de Inteligencia Artificial y Machine Learning
Demuestra el uso de los 4 algoritmos implementados.
"""

from mlp_forward import ejemplo_ejercicio_1
from naive_bayes_histogram import ejemplo_ejercicio_2
from knn_weighted import ejemplo_ejercicio_3
from backpropagation_error import ejemplo_ejercicio_4


def main():
    """
    Función principal que ejecuta todos los ejercicios.
    """
    print("\n" + "="*70)
    print(" " * 15 + "EJERCICIOS DE IA Y MACHINE LEARNING")
    print("="*70)
    
    # Ejercicio 1: MLP Forward Propagation
    try:
        ejemplo_ejercicio_1()
    except Exception as e:
        print(f"Error en Ejercicio 1: {e}")
    
    # Ejercicio 2: Naive Bayes con Histograma
    try:
        ejemplo_ejercicio_2()
    except Exception as e:
        print(f"Error en Ejercicio 2: {e}")
    
    # Ejercicio 3: k-NN Ponderado
    try:
        ejemplo_ejercicio_3()
    except Exception as e:
        print(f"Error en Ejercicio 3: {e}")
    
    # Ejercicio 4: Backpropagation Error Global
    try:
        ejemplo_ejercicio_4()
    except Exception as e:
        print(f"Error en Ejercicio 4: {e}")
    
    print("\n" + "="*70)
    print(" " * 20 + "EJECUCIÓN COMPLETADA")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()





