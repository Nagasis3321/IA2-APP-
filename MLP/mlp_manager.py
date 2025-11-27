"""
Gestor de Redes MLP (Perceptrón Multicapa)
Permite crear, modificar y gestionar redes neuronales MLP con pesos personalizables.
"""

import numpy as np
import math
import json
from copy import deepcopy


class MLPManager:
    """
    Gestor completo para crear, modificar y ejecutar redes MLP.
    Permite gestionar pesos, arquitectura y ejecutar forward propagation.
    """
    
    def __init__(self, num_inputs=2, num_hidden=2, num_outputs=2, learning_rate=0.8):
        """
        Inicializa un gestor de MLP con la arquitectura especificada.
        
        Args:
            num_inputs: Número de neuronas de entrada
            num_hidden: Número de neuronas ocultas
            num_outputs: Número de neuronas de salida
            learning_rate: Tasa de aprendizaje (alpha)
        """
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.learning_rate = learning_rate
        
        # Inicializar pesos con valores aleatorios pequeños
        self.weights_hidden = self._initialize_weights_hidden()
        self.weights_output = self._initialize_weights_output()
        
        # Historial de cambios
        self.history = []
    
    def _initialize_weights_hidden(self):
        """
        Inicializa los pesos de la capa oculta con valores aleatorios pequeños.
        
        Returns:
            Diccionario con pesos inicializados
        """
        weights = {}
        for i in range(1, self.num_hidden + 1):
            neuron_name = f'O{i}'
            weights[neuron_name] = {}
            for j in range(1, self.num_inputs + 1):
                input_name = f'X{j}'
                # Valores aleatorios entre -0.5 y 0.5
                weights[neuron_name][input_name] = np.random.uniform(-0.5, 0.5)
        return weights
    
    def _initialize_weights_output(self):
        """
        Inicializa los pesos de la capa de salida con valores aleatorios pequeños.
        
        Returns:
            Diccionario con pesos inicializados
        """
        weights = {}
        for i in range(1, self.num_outputs + 1):
            neuron_name = f'S{i}'
            weights[neuron_name] = {}
            for j in range(1, self.num_hidden + 1):
                hidden_name = f'O{j}'
                # Valores aleatorios entre -0.5 y 0.5
                weights[neuron_name][hidden_name] = np.random.uniform(-0.5, 0.5)
        return weights
    
    def set_weights_hidden(self, weights_dict):
        """
        Establece los pesos de la capa oculta.
        
        Args:
            weights_dict: Diccionario con estructura {'O1': {'X1': w, 'X2': w}, ...}
        """
        self.weights_hidden = deepcopy(weights_dict)
        self._log_change("Pesos de capa oculta modificados")
    
    def set_weights_output(self, weights_dict):
        """
        Establece los pesos de la capa de salida.
        
        Args:
            weights_dict: Diccionario con estructura {'S1': {'O1': w, 'O2': w}, ...}
        """
        self.weights_output = deepcopy(weights_dict)
        self._log_change("Pesos de capa de salida modificados")
    
    def set_weight_hidden(self, hidden_neuron, input_neuron, value):
        """
        Establece un peso específico de la capa oculta.
        
        Args:
            hidden_neuron: Nombre de la neurona oculta (ej: 'O1')
            input_neuron: Nombre de la neurona de entrada (ej: 'X1')
            value: Valor del peso
        """
        if hidden_neuron not in self.weights_hidden:
            self.weights_hidden[hidden_neuron] = {}
        self.weights_hidden[hidden_neuron][input_neuron] = value
        self._log_change(f"Peso {input_neuron}->{hidden_neuron} = {value}")
    
    def set_weight_output(self, output_neuron, hidden_neuron, value):
        """
        Establece un peso específico de la capa de salida.
        
        Args:
            output_neuron: Nombre de la neurona de salida (ej: 'S1')
            hidden_neuron: Nombre de la neurona oculta (ej: 'O1')
            value: Valor del peso
        """
        if output_neuron not in self.weights_output:
            self.weights_output[output_neuron] = {}
        self.weights_output[output_neuron][hidden_neuron] = value
        self._log_change(f"Peso {hidden_neuron}->{output_neuron} = {value}")
    
    def get_weight_hidden(self, hidden_neuron, input_neuron):
        """
        Obtiene un peso específico de la capa oculta.
        
        Args:
            hidden_neuron: Nombre de la neurona oculta
            input_neuron: Nombre de la neurona de entrada
            
        Returns:
            Valor del peso o None si no existe
        """
        return self.weights_hidden.get(hidden_neuron, {}).get(input_neuron, None)
    
    def get_weight_output(self, output_neuron, hidden_neuron):
        """
        Obtiene un peso específico de la capa de salida.
        
        Args:
            output_neuron: Nombre de la neurona de salida
            hidden_neuron: Nombre de la neurona oculta
            
        Returns:
            Valor del peso o None si no existe
        """
        return self.weights_output.get(output_neuron, {}).get(hidden_neuron, None)
    
    def set_learning_rate(self, learning_rate):
        """
        Establece la tasa de aprendizaje.
        
        Args:
            learning_rate: Nueva tasa de aprendizaje
        """
        self.learning_rate = learning_rate
        self._log_change(f"Tasa de aprendizaje = {learning_rate}")
    
    def sigmoid(self, x):
        """
        Función de transferencia sigmoidal.
        
        Args:
            x: Valor de entrada neta
            
        Returns:
            Valor de activación sigmoidal
        """
        x = np.clip(x, -500, 500)
        return 1 / (1 + math.exp(-x))
    
    def forward_propagation(self, inputs, desired_outputs=None):
        """
        Realiza la propagación hacia adelante y calcula errores.
        
        Args:
            inputs: Diccionario con valores de entrada {'X1': valor, 'X2': valor, ...}
            desired_outputs: Diccionario opcional con salidas deseadas {'S1': valor, 'S2': valor, ...}
            
        Returns:
            Diccionario con resultados completos del forward propagation
        """
        # Validar entradas
        if len(inputs) != self.num_inputs:
            raise ValueError(f"Se esperan {self.num_inputs} entradas, se recibieron {len(inputs)}")
        
        # === CAPA OCULTA ===
        hidden_net = {}
        hidden_output = {}
        
        for i in range(1, self.num_hidden + 1):
            neuron_name = f'O{i}'
            net = 0.0
            for j in range(1, self.num_inputs + 1):
                input_name = f'X{j}'
                weight = self.weights_hidden[neuron_name].get(input_name, 0.0)
                net += inputs[input_name] * weight
            hidden_net[neuron_name] = net
            hidden_output[neuron_name] = self.sigmoid(net)
        
        # === CAPA DE SALIDA ===
        output_net = {}
        output_values = {}
        
        for i in range(1, self.num_outputs + 1):
            neuron_name = f'S{i}'
            net = 0.0
            for j in range(1, self.num_hidden + 1):
                hidden_name = f'O{j}'
                weight = self.weights_output[neuron_name].get(hidden_name, 0.0)
                net += hidden_output[hidden_name] * weight
            output_net[neuron_name] = net
            output_values[neuron_name] = self.sigmoid(net)
        
        # === CÁLCULO DE ERRORES (si se proporcionan salidas deseadas) ===
        errors = None
        if desired_outputs is not None:
            errors = {}
            error_simple = {}
            error_cuadratico = {}
            error_global = 0.0
            
            for i in range(1, self.num_outputs + 1):
                neuron_name = f'S{i}'
                desired = desired_outputs.get(neuron_name, 0.0)
                output = output_values[neuron_name]
                
                error_simple[neuron_name] = desired - output
                error_cuadratico[neuron_name] = 0.5 * (error_simple[neuron_name] ** 2)
                error_global += error_cuadratico[neuron_name]
            
            errors = {
                'error_simple': error_simple,
                'error_cuadratico': error_cuadratico,
                'error_global': error_global
            }
        
        # Retornar todos los resultados
        results = {
            'capa_oculta': {
                'net': hidden_net,
                'output': hidden_output
            },
            'capa_salida': {
                'net': output_net,
                'output': output_values
            }
        }
        
        if errors is not None:
            results['errores'] = errors
        
        return results
    
    def print_network_structure(self):
        """
        Imprime la estructura completa de la red.
        """
        print("\n" + "="*70)
        print("ESTRUCTURA DE LA RED MLP")
        print("="*70)
        print(f"\nArquitectura: {self.num_inputs} entradas -> {self.num_hidden} ocultas -> {self.num_outputs} salidas")
        print(f"Tasa de aprendizaje (alpha): {self.learning_rate}")
        
        print("\n--- PESOS CAPA OCULTA ---")
        for hidden_name in sorted(self.weights_hidden.keys()):
            print(f"\n{hidden_name}:")
            for input_name in sorted(self.weights_hidden[hidden_name].keys()):
                weight = self.weights_hidden[hidden_name][input_name]
                print(f"  {input_name} -> {hidden_name}: {weight:.6f}")
        
        print("\n--- PESOS CAPA SALIDA ---")
        for output_name in sorted(self.weights_output.keys()):
            print(f"\n{output_name}:")
            for hidden_name in sorted(self.weights_output[output_name].keys()):
                weight = self.weights_output[output_name][hidden_name]
                print(f"  {hidden_name} -> {output_name}: {weight:.6f}")
        
        print("="*70 + "\n")
    
    def print_results(self, results, inputs=None, desired_outputs=None):
        """
        Imprime los resultados de forma legible.
        
        Args:
            results: Resultados del forward propagation
            inputs: Diccionario con entradas (opcional, para mostrar)
            desired_outputs: Diccionario con salidas deseadas (opcional, para mostrar)
        """
        print("\n" + "="*70)
        print("RESULTADOS DE FORWARD PROPAGATION")
        print("="*70)
        
        if inputs:
            print("\n--- ENTRADAS ---")
            for key, value in sorted(inputs.items()):
                print(f"  {key}: {value}")
        
        print("\n--- CAPA OCULTA ---")
        for neuron_name in sorted(results['capa_oculta']['net'].keys()):
            net = results['capa_oculta']['net'][neuron_name]
            output = results['capa_oculta']['output'][neuron_name]
            print(f"  {neuron_name}: net = {net:.6f}, salida = {output:.6f}")
        
        print("\n--- CAPA DE SALIDA ---")
        for neuron_name in sorted(results['capa_salida']['net'].keys()):
            net = results['capa_salida']['net'][neuron_name]
            output = results['capa_salida']['output'][neuron_name]
            print(f"  {neuron_name}: net = {net:.6f}, salida = {output:.6f}")
        
        if 'errores' in results:
            print("\n--- ERRORES ---")
            errors = results['errores']
            for neuron_name in sorted(errors['error_simple'].keys()):
                error_simple = errors['error_simple'][neuron_name]
                error_cuad = errors['error_cuadratico'][neuron_name]
                print(f"  {neuron_name}: error = {error_simple:.6f}, error² = {error_cuad:.6f}")
            print(f"  Error Global: {errors['error_global']:.6f}")
        
        if desired_outputs:
            print("\n--- SALIDAS DESEADAS ---")
            for key, value in sorted(desired_outputs.items()):
                print(f"  {key}: {value}")
        
        print("="*70 + "\n")
    
    def save_config(self, filename):
        """
        Guarda la configuración de la red en un archivo JSON.
        
        Args:
            filename: Nombre del archivo donde guardar
        """
        config = {
            'num_inputs': self.num_inputs,
            'num_hidden': self.num_hidden,
            'num_outputs': self.num_outputs,
            'learning_rate': self.learning_rate,
            'weights_hidden': self.weights_hidden,
            'weights_output': self.weights_output
        }
        
        with open(filename, 'w') as f:
            json.dump(config, f, indent=4)
        
        print(f"Configuración guardada en: {filename}")
    
    def load_config(self, filename):
        """
        Carga la configuración de la red desde un archivo JSON.
        
        Args:
            filename: Nombre del archivo a cargar
        """
        with open(filename, 'r') as f:
            config = json.load(f)
        
        self.num_inputs = config['num_inputs']
        self.num_hidden = config['num_hidden']
        self.num_outputs = config['num_outputs']
        self.learning_rate = config['learning_rate']
        self.weights_hidden = config['weights_hidden']
        self.weights_output = config['weights_output']
        
        print(f"Configuración cargada desde: {filename}")
        self._log_change("Configuración cargada desde archivo")
    
    def _log_change(self, message):
        """
        Registra un cambio en el historial.
        
        Args:
            message: Mensaje descriptivo del cambio
        """
        self.history.append(message)
    
    def get_history(self):
        """
        Obtiene el historial de cambios.
        
        Returns:
            Lista de mensajes de cambios
        """
        return self.history
    
    def clear_history(self):
        """
        Limpia el historial de cambios.
        """
        self.history = []


def crear_red_ejemplo():
    """
    Crea una red MLP con los datos del ejercicio 1 como ejemplo.
    
    Returns:
        MLPManager configurado con los pesos del ejercicio
    """
    # Crear gestor con arquitectura 2-2-2
    mlp = MLPManager(num_inputs=2, num_hidden=2, num_outputs=2, learning_rate=0.8)
    
    # Establecer pesos según el ejercicio 1
    weights_hidden = {
        'O1': {'X1': 0.50, 'X2': 1.50},
        'O2': {'X1': 0.90, 'X2': 1.20}
    }
    
    weights_output = {
        'S1': {'O1': 1.00, 'O2': 1.80},
        'S2': {'O1': 1.40, 'O2': 2.30}
    }
    
    mlp.set_weights_hidden(weights_hidden)
    mlp.set_weights_output(weights_output)
    
    return mlp


if __name__ == "__main__":
    # Ejemplo de uso
    print("\n" + "="*70)
    print("EJEMPLO DE USO DEL GESTOR MLP")
    print("="*70)
    
    # Crear red de ejemplo
    mlp = crear_red_ejemplo()
    
    # Mostrar estructura
    mlp.print_network_structure()
    
    # Ejecutar forward propagation
    inputs = {'X1': 2, 'X2': 3}
    desired_outputs = {'S1': 1, 'S2': 0}
    
    results = mlp.forward_propagation(inputs, desired_outputs)
    mlp.print_results(results, inputs, desired_outputs)
    
    # Ejemplo: Modificar un peso
    print("\n--- Modificando peso O1->X1 de 0.50 a 0.60 ---")
    mlp.set_weight_hidden('O1', 'X1', 0.60)
    
    # Ejecutar nuevamente
    results2 = mlp.forward_propagation(inputs, desired_outputs)
    mlp.print_results(results2, inputs, desired_outputs)

