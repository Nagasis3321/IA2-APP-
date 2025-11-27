"""
Ejemplo rápido de uso del Gestor de Redes MLP
Demuestra cómo crear, modificar y ejecutar una red MLP.
"""

from MLP.mlp_manager import MLPManager, crear_red_ejemplo


def ejemplo_basico():
    """
    Ejemplo básico: crear red de ejemplo y ejecutarla.
    """
    print("\n" + "="*70)
    print("EJEMPLO 1: Red de Ejemplo (Ejercicio 1)")
    print("="*70)
    
    # Crear red de ejemplo con los pesos del ejercicio 1
    mlp = crear_red_ejemplo()
    
    # Mostrar estructura
    mlp.print_network_structure()
    
    # Ejecutar forward propagation
    inputs = {'X1': 2, 'X2': 3}
    desired_outputs = {'S1': 1, 'S2': 0}
    
    results = mlp.forward_propagation(inputs, desired_outputs)
    mlp.print_results(results, inputs, desired_outputs)


def ejemplo_personalizado():
    """
    Ejemplo: crear red personalizada y modificar pesos.
    """
    print("\n" + "="*70)
    print("EJEMPLO 2: Red Personalizada")
    print("="*70)
    
    # Crear red con arquitectura 2-3-2
    mlp = MLPManager(num_inputs=2, num_hidden=3, num_outputs=2, learning_rate=0.8)
    
    print("\n--- Red inicializada con pesos aleatorios ---")
    mlp.print_network_structure()
    
    # Establecer pesos personalizados
    print("\n--- Estableciendo pesos personalizados ---")
    
    # Pesos capa oculta
    mlp.set_weight_hidden('O1', 'X1', 0.5)
    mlp.set_weight_hidden('O1', 'X2', 0.3)
    mlp.set_weight_hidden('O2', 'X1', 0.8)
    mlp.set_weight_hidden('O2', 'X2', 0.2)
    mlp.set_weight_hidden('O3', 'X1', 0.1)
    mlp.set_weight_hidden('O3', 'X2', 0.9)
    
    # Pesos capa salida
    mlp.set_weight_output('S1', 'O1', 1.0)
    mlp.set_weight_output('S1', 'O2', 0.5)
    mlp.set_weight_output('S1', 'O3', 0.8)
    mlp.set_weight_output('S2', 'O1', 0.3)
    mlp.set_weight_output('S2', 'O2', 1.2)
    mlp.set_weight_output('S2', 'O3', 0.6)
    
    print("\n--- Red con pesos personalizados ---")
    mlp.print_network_structure()
    
    # Ejecutar forward propagation
    inputs = {'X1': 1.0, 'X2': 2.0}
    desired_outputs = {'S1': 0.8, 'S2': 0.2}
    
    results = mlp.forward_propagation(inputs, desired_outputs)
    mlp.print_results(results, inputs, desired_outputs)
    
    # Mostrar historial
    print("\n--- Historial de Cambios ---")
    for cambio in mlp.get_history():
        print(f"  • {cambio}")


def ejemplo_guardar_cargar():
    """
    Ejemplo: guardar y cargar configuración.
    """
    print("\n" + "="*70)
    print("EJEMPLO 3: Guardar y Cargar Configuración")
    print("="*70)
    
    # Crear red de ejemplo
    mlp1 = crear_red_ejemplo()
    
    # Guardar configuración
    filename = "ejemplo_red.json"
    mlp1.save_config(filename)
    
    # Crear nueva instancia y cargar
    mlp2 = MLPManager()
    mlp2.load_config(filename)
    
    print("\n--- Verificando que la red cargada es idéntica ---")
    mlp2.print_network_structure()
    
    # Ejecutar con ambas redes para verificar
    inputs = {'X1': 2, 'X2': 3}
    desired_outputs = {'S1': 1, 'S2': 0}
    
    results1 = mlp1.forward_propagation(inputs, desired_outputs)
    results2 = mlp2.forward_propagation(inputs, desired_outputs)
    
    print("\n--- Comparación de Resultados ---")
    print(f"Red original - Salida S1: {results1['capa_salida']['output']['S1']:.6f}")
    print(f"Red cargada  - Salida S1: {results2['capa_salida']['output']['S1']:.6f}")
    print(f"Red original - Salida S2: {results1['capa_salida']['output']['S2']:.6f}")
    print(f"Red cargada  - Salida S2: {results2['capa_salida']['output']['S2']:.6f}")


if __name__ == "__main__":
    # Ejecutar todos los ejemplos
    ejemplo_basico()
    ejemplo_personalizado()
    ejemplo_guardar_cargar()
    
    print("\n" + "="*70)
    print(" " * 25 + "EJEMPLOS COMPLETADOS")
    print("="*70 + "\n")





