"""
Script para ejecutar y gestionar redes MLP de forma interactiva.
Proporciona una interfaz fácil para crear, modificar y ejecutar redes MLP.
"""

from MLP.mlp_manager import MLPManager, crear_red_ejemplo
import json


def menu_principal():
    """
    Muestra el menú principal y gestiona la interacción con el usuario.
    """
    mlp = None
    
    while True:
        print("\n" + "="*70)
        print(" " * 20 + "GESTOR DE REDES MLP")
        print("="*70)
        print("\n1. Crear nueva red MLP")
        print("2. Crear red de ejemplo (Ejercicio 1)")
        print("3. Cargar red desde archivo")
        print("4. Ver estructura de la red")
        print("5. Modificar pesos")
        print("6. Ejecutar forward propagation")
        print("7. Guardar configuración")
        print("8. Ver historial de cambios")
        print("9. Salir")
        
        opcion = input("\nSeleccione una opción (1-9): ").strip()
        
        if opcion == '1':
            mlp = crear_nueva_red()
        elif opcion == '2':
            mlp = crear_red_ejemplo()
            print("\n✓ Red de ejemplo creada (Arquitectura: 2-2-2)")
            mlp.print_network_structure()
        elif opcion == '3':
            mlp = cargar_red_desde_archivo()
        elif opcion == '4':
            if mlp is None:
                print("\n⚠ Primero debe crear o cargar una red.")
            else:
                mlp.print_network_structure()
        elif opcion == '5':
            if mlp is None:
                print("\n⚠ Primero debe crear o cargar una red.")
            else:
                modificar_pesos(mlp)
        elif opcion == '6':
            if mlp is None:
                print("\n⚠ Primero debe crear o cargar una red.")
            else:
                ejecutar_forward_propagation(mlp)
        elif opcion == '7':
            if mlp is None:
                print("\n⚠ Primero debe crear o cargar una red.")
            else:
                guardar_configuracion(mlp)
        elif opcion == '8':
            if mlp is None:
                print("\n⚠ Primero debe crear o cargar una red.")
            else:
                ver_historial(mlp)
        elif opcion == '9':
            print("\n¡Hasta luego!")
            break
        else:
            print("\n⚠ Opción no válida. Por favor, seleccione 1-9.")


def crear_nueva_red():
    """
    Crea una nueva red MLP con parámetros especificados por el usuario.
    
    Returns:
        MLPManager con la nueva red
    """
    print("\n--- Crear Nueva Red MLP ---")
    
    try:
        num_inputs = int(input("Número de neuronas de entrada: "))
        num_hidden = int(input("Número de neuronas ocultas: "))
        num_outputs = int(input("Número de neuronas de salida: "))
        learning_rate = float(input("Tasa de aprendizaje (α) [default: 0.8]: ") or "0.8")
        
        mlp = MLPManager(num_inputs, num_hidden, num_outputs, learning_rate)
        
        print(f"\n✓ Red creada: {num_inputs}-{num_hidden}-{num_outputs}")
        print("Los pesos se han inicializado con valores aleatorios pequeños.")
        
        # Preguntar si quiere establecer pesos manualmente
        establecer = input("\n¿Desea establecer los pesos manualmente? (s/n): ").strip().lower()
        if establecer == 's':
            establecer_pesos_manualmente(mlp)
        
        return mlp
        
    except ValueError as e:
        print(f"\n⚠ Error: {e}")
        return None


def establecer_pesos_manualmente(mlp):
    """
    Permite al usuario establecer todos los pesos manualmente.
    
    Args:
        mlp: Instancia de MLPManager
    """
    print("\n--- Establecer Pesos Manualmente ---")
    
    # Pesos capa oculta
    print("\nPESOS CAPA OCULTA:")
    for i in range(1, mlp.num_hidden + 1):
        hidden_name = f'O{i}'
        for j in range(1, mlp.num_inputs + 1):
            input_name = f'X{j}'
            try:
                peso = float(input(f"  Peso {input_name} → {hidden_name}: "))
                mlp.set_weight_hidden(hidden_name, input_name, peso)
            except ValueError:
                print(f"    ⚠ Valor inválido, se mantiene el valor actual")
    
    # Pesos capa salida
    print("\nPESOS CAPA SALIDA:")
    for i in range(1, mlp.num_outputs + 1):
        output_name = f'S{i}'
        for j in range(1, mlp.num_hidden + 1):
            hidden_name = f'O{j}'
            try:
                peso = float(input(f"  Peso {hidden_name} → {output_name}: "))
                mlp.set_weight_output(output_name, hidden_name, peso)
            except ValueError:
                print(f"    ⚠ Valor inválido, se mantiene el valor actual")


def modificar_pesos(mlp):
    """
    Permite modificar pesos individuales de la red.
    
    Args:
        mlp: Instancia de MLPManager
    """
    print("\n--- Modificar Pesos ---")
    print("1. Modificar peso de capa oculta")
    print("2. Modificar peso de capa de salida")
    print("3. Establecer todos los pesos manualmente")
    
    opcion = input("\nSeleccione una opción: ").strip()
    
    if opcion == '1':
        print("\nPesos disponibles en capa oculta:")
        for hidden_name in sorted(mlp.weights_hidden.keys()):
            for input_name in sorted(mlp.weights_hidden[hidden_name].keys()):
                peso_actual = mlp.weights_hidden[hidden_name][input_name]
                print(f"  {input_name} → {hidden_name}: {peso_actual:.6f}")
        
        try:
            input_name = input("\nNombre de neurona de entrada (ej: X1): ").strip()
            hidden_name = input("Nombre de neurona oculta (ej: O1): ").strip()
            nuevo_peso = float(input("Nuevo valor del peso: "))
            
            mlp.set_weight_hidden(hidden_name, input_name, nuevo_peso)
            print(f"✓ Peso {input_name} → {hidden_name} actualizado a {nuevo_peso}")
        except (ValueError, KeyError) as e:
            print(f"⚠ Error: {e}")
    
    elif opcion == '2':
        print("\nPesos disponibles en capa de salida:")
        for output_name in sorted(mlp.weights_output.keys()):
            for hidden_name in sorted(mlp.weights_output[output_name].keys()):
                peso_actual = mlp.weights_output[output_name][hidden_name]
                print(f"  {hidden_name} → {output_name}: {peso_actual:.6f}")
        
        try:
            hidden_name = input("\nNombre de neurona oculta (ej: O1): ").strip()
            output_name = input("Nombre de neurona de salida (ej: S1): ").strip()
            nuevo_peso = float(input("Nuevo valor del peso: "))
            
            mlp.set_weight_output(output_name, hidden_name, nuevo_peso)
            print(f"✓ Peso {hidden_name} → {output_name} actualizado a {nuevo_peso}")
        except (ValueError, KeyError) as e:
            print(f"⚠ Error: {e}")
    
    elif opcion == '3':
        establecer_pesos_manualmente(mlp)


def ejecutar_forward_propagation(mlp):
    """
    Ejecuta forward propagation con entradas proporcionadas por el usuario.
    
    Args:
        mlp: Instancia de MLPManager
    """
    print("\n--- Ejecutar Forward Propagation ---")
    
    # Obtener entradas
    inputs = {}
    print("\nIngrese los valores de entrada:")
    for i in range(1, mlp.num_inputs + 1):
        input_name = f'X{i}'
        try:
            valor = float(input(f"  {input_name}: "))
            inputs[input_name] = valor
        except ValueError:
            print(f"    ⚠ Valor inválido, se usa 0.0")
            inputs[input_name] = 0.0
    
    # Preguntar si quiere proporcionar salidas deseadas
    tiene_deseadas = input("\n¿Tiene salidas deseadas? (s/n): ").strip().lower()
    desired_outputs = None
    
    if tiene_deseadas == 's':
        desired_outputs = {}
        print("\nIngrese las salidas deseadas:")
        for i in range(1, mlp.num_outputs + 1):
            output_name = f'S{i}'
            try:
                valor = float(input(f"  {output_name}: "))
                desired_outputs[output_name] = valor
            except ValueError:
                print(f"    ⚠ Valor inválido, se usa 0.0")
                desired_outputs[output_name] = 0.0
    
    # Ejecutar forward propagation
    results = mlp.forward_propagation(inputs, desired_outputs)
    mlp.print_results(results, inputs, desired_outputs)


def cargar_red_desde_archivo():
    """
    Carga una red desde un archivo JSON.
    
    Returns:
        MLPManager con la red cargada o None si hay error
    """
    print("\n--- Cargar Red desde Archivo ---")
    filename = input("Nombre del archivo (ej: mlp_config.json): ").strip()
    
    try:
        mlp = MLPManager()  # Crear instancia temporal
        mlp.load_config(filename)
        print(f"✓ Red cargada exitosamente desde {filename}")
        return mlp
    except FileNotFoundError:
        print(f"⚠ Error: No se encontró el archivo {filename}")
        return None
    except json.JSONDecodeError:
        print(f"⚠ Error: El archivo {filename} no es un JSON válido")
        return None
    except Exception as e:
        print(f"⚠ Error: {e}")
        return None


def guardar_configuracion(mlp):
    """
    Guarda la configuración de la red en un archivo JSON.
    
    Args:
        mlp: Instancia de MLPManager
    """
    print("\n--- Guardar Configuración ---")
    filename = input("Nombre del archivo (ej: mlp_config.json): ").strip()
    
    if not filename:
        filename = "mlp_config.json"
    
    if not filename.endswith('.json'):
        filename += '.json'
    
    try:
        mlp.save_config(filename)
        print(f"✓ Configuración guardada exitosamente")
    except Exception as e:
        print(f"⚠ Error al guardar: {e}")


def ver_historial(mlp):
    """
    Muestra el historial de cambios de la red.
    
    Args:
        mlp: Instancia de MLPManager
    """
    print("\n--- Historial de Cambios ---")
    history = mlp.get_history()
    
    if not history:
        print("No hay cambios registrados.")
    else:
        for i, cambio in enumerate(history, 1):
            print(f"{i}. {cambio}")
    
    if history:
        limpiar = input("\n¿Desea limpiar el historial? (s/n): ").strip().lower()
        if limpiar == 's':
            mlp.clear_history()
            print("✓ Historial limpiado")


if __name__ == "__main__":
    menu_principal()





