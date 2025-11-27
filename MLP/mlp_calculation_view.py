"""
Vista de Cálculo para MLP - Forward y Backpropagation
Recibe la estructura de la red y realiza los cálculos.
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, simpledialog
import math
import uuid
from copy import deepcopy
from Common.example_data import add_example
from Common.math_formatter import format_math_text
from Common.example_selector import ExampleSelectorDialog
from Common.theory_dialog import open_theory_dialog


class MLPCalculationView:
    """Vista de cálculo para MLP."""
    
    def __init__(self, master, network_data):
        self.master = master
        self.network_data = network_data
        self.window = tk.Toplevel(master)
        self.window.title("Cálculo MLP - Forward y Backpropagation")
        from Common.window_utils import maximize_window, set_discreet_icon
        maximize_window(self.window)
        set_discreet_icon(self.window)
        self.window.minsize(1400, 800)
        
        # Obtener tasa de aprendizaje de los datos de la red
        self.learning_rate = network_data.get('learning_rate', 0.5)
        self.last_results = None
        
        self._setup_ui()
        self._load_network_data()
    
    def _setup_ui(self):
        """Configura la interfaz de usuario."""
        # Frame principal
        main_frame = ttk.Frame(self.window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Panel superior: Configuración
        config_frame = ttk.LabelFrame(main_frame, text="Configuración", padding=10)
        config_frame.pack(fill=tk.X, pady=(0, 5))
        
        config_inner = ttk.Frame(config_frame)
        config_inner.pack(fill=tk.X)
        
        ttk.Label(config_inner, text="Tasa de Aprendizaje (c):").pack(side=tk.LEFT, padx=5)
        self.learning_rate_var = tk.StringVar(value=str(self.learning_rate))
        ttk.Entry(config_inner, textvariable=self.learning_rate_var, width=15).pack(side=tk.LEFT, padx=5)
        ttk.Label(config_inner, text="(de la red)").pack(side=tk.LEFT, padx=2)
        
        ttk.Button(config_inner, text="▶ Calcular Forward", command=self.calculate_forward).pack(side=tk.LEFT, padx=5)
        ttk.Button(config_inner, text="▶ Calcular Backprop", command=self.calculate_backprop).pack(side=tk.LEFT, padx=5)
        ttk.Button(config_inner, text="▶ Calcular Todo", command=self.calculate_all).pack(side=tk.LEFT, padx=5)
        ttk.Button(config_inner, text="📘 Ejercicios de ejemplo", command=self.open_examples).pack(side=tk.LEFT, padx=10)
        ttk.Button(config_inner, text="⭐ Guardar como ejemplo", command=self.save_as_example).pack(side=tk.LEFT, padx=5)
        ttk.Button(config_inner, text="📖 Apuntes / Teoría", command=self.open_theory).pack(side=tk.LEFT, padx=5)
        
        # Opciones de formato
        format_frame = ttk.Frame(config_inner)
        format_frame.pack(side=tk.LEFT, padx=10)
        ttk.Label(format_frame, text="Formato:").pack(side=tk.LEFT, padx=2)
        self.format_var = tk.StringVar(value="Simple")
        ttk.Radiobutton(format_frame, text="Simple", variable=self.format_var, value="Simple").pack(side=tk.LEFT, padx=2)
        ttk.Radiobutton(format_frame, text="LaTeX", variable=self.format_var, value="LaTeX").pack(side=tk.LEFT, padx=2)
        
        # Panel de resultados
        results_frame = ttk.LabelFrame(main_frame, text="Resultados y Cálculos", padding=10)
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        # Frame para controles de fuente
        font_control_frame = ttk.Frame(results_frame)
        font_control_frame.pack(fill=tk.X, pady=(0, 5))
        
        ttk.Label(font_control_frame, text="Tamaño de fuente:").pack(side=tk.LEFT, padx=5)
        self.font_size_var = tk.IntVar(value=10)
        font_size_spinbox = tk.Spinbox(font_control_frame, from_=8, to=20, textvariable=self.font_size_var, 
                                      width=5, command=self.update_font_size)
        font_size_spinbox.pack(side=tk.LEFT, padx=5)
        ttk.Button(font_control_frame, text="Aplicar", command=self.update_font_size).pack(side=tk.LEFT, padx=5)
        
        self.results_text = scrolledtext.ScrolledText(results_frame, wrap=tk.WORD, font=('Courier', 10))
        self.results_text.pack(fill=tk.BOTH, expand=True)
        
        btn_frame = ttk.Frame(results_frame)
        btn_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(btn_frame, text="📋 Copiar Resultados", command=self.copy_results).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="📄 Exportar Texto Simple", command=self.export_simple_text).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Limpiar", command=self.clear_results).pack(side=tk.LEFT, padx=2)
    
    def _load_network_data(self):
        """Carga los datos de la red en la vista."""
        # Mostrar información de la red cargada
        self._append_results("="*70 + "\n")
        self._append_results("RED CARGADA PARA CÁLCULO\n")
        self._append_results("="*70 + "\n\n")
        
        neurons = self.network_data['neurons']
        connections = self.network_data['connections']
        inputs = self.network_data.get('inputs', {})
        targets = self.network_data.get('targets', {})
        
        # Neuronas
        input_neurons = [n for n in neurons if n['type'] == 'input']
        hidden_neurons = [n for n in neurons if n['type'] == 'hidden']
        output_neurons = [n for n in neurons if n['type'] == 'output']
        
        self._append_results("## Neuronas\n\n")
        self._append_results(f"**Entrada:** {len(input_neurons)} neuronas\n")
        for n in sorted(input_neurons, key=lambda x: x['name']):
            self._append_results(f"  - {n['name']}\n")
        
        self._append_results(f"\n**Oculta:** {len(hidden_neurons)} neuronas\n")
        for n in sorted(hidden_neurons, key=lambda x: x['name']):
            self._append_results(f"  - {n['name']} (Activación: {n['activation']})\n")
        
        self._append_results(f"\n**Salida:** {len(output_neurons)} neuronas\n")
        for n in sorted(output_neurons, key=lambda x: x['name']):
            self._append_results(f"  - {n['name']} (Sin activación)\n")
        
        learning_rate = self.network_data.get('learning_rate', 0.5)
        self._append_results(f"\n**Tasa de Aprendizaje (c):** {learning_rate:.4f}\n")
        
        self._append_results(f"\n## Conexiones ({len(connections)})\n\n")
        for conn in sorted(connections, key=lambda x: (x['from'], x['to'])):
            weight = conn.get('weight', 1.0)
            if conn.get('has_weight', True):
                self._append_results(f"  - {conn['from']} -> {conn['to']}: W = {weight:.4f}\n")
            else:
                self._append_results(f"  - {conn['from']} -> {conn['to']}: W = {weight:.4f} (Implícito)\n")
        
        self._append_results(f"\n## Valores de Entrada\n\n")
        for name in sorted(inputs.keys()):
            self._append_results(f"  - {name} = {inputs[name]}\n")
        
        self._append_results(f"\n## Salidas Esperadas\n\n")
        for name in sorted(targets.keys()):
            self._append_results(f"  - {name} = {targets[name]}\n")
        
        self._append_results("\n" + "="*70 + "\n\n")

    def open_examples(self):
        """Abre el diálogo con ejercicios de ejemplo."""
        ExampleSelectorDialog(
            self.window,
            "mlp_calculation",
            self.load_example_network,
            validator=self._validate_example_data,
        )

    def save_as_example(self):
        """Guarda la red actual como un ejemplo."""
        data = deepcopy(self.network_data)
        try:
            learning_rate = float(self.learning_rate_var.get())
        except ValueError:
            messagebox.showwarning("Advertencia", "La tasa de aprendizaje debe ser un número válido.")
            return

        data['learning_rate'] = learning_rate
        if not data.get('neurons'):
            messagebox.showwarning("Advertencia", "No hay neuronas definidas para guardar.")
            return

        title = simpledialog.askstring("Título del ejemplo", "Ingrese un título para el ejemplo:", parent=self.window)
        if not title:
            return

        description = simpledialog.askstring(
            "Descripción (opcional)",
            "Agregue una breve descripción del ejemplo:",
            parent=self.window
        )

        example = {
            "key": f"user_mlp_calc_{uuid.uuid4().hex[:8]}",
            "title": title,
            "description": description or "Red cargada desde el cálculo MLP.",
            "data": data,
        }

        try:
            add_example("mlp_calculation", example)
            messagebox.showinfo("Ejemplo guardado", "La red se agregó a los ejemplos disponibles.")
        except Exception as err:
            messagebox.showerror("Error", f"No se pudo guardar el ejemplo:\n{err}")

    def load_example_network(self, network_data):
        """Aplica una red ejemplo y refresca la interfaz."""
        self.network_data = network_data
        self.learning_rate = network_data.get('learning_rate', self.learning_rate)
        self.learning_rate_var.set(f"{self.learning_rate}")
        self.results_text.delete("1.0", tk.END)
        self._load_network_data()

    def open_theory(self):
        """Muestra los apuntes teóricos asociados."""
        open_theory_dialog(self.window, "mlp_calculation")

    def _validate_example_data(self, data):
        required_fields = ['neurons', 'connections', 'inputs', 'targets', 'learning_rate']
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Falta el campo obligatorio '{field}'.")
        if not data['neurons']:
            raise ValueError("El ejemplo no contiene neuronas.")
        if not data['connections']:
            raise ValueError("El ejemplo no define conexiones.")

    def _format_value(self, value):
        return f"{value:.4f}"
    
    def _weight_label(self, source, target):
        return f"W_{source}{target}"
    
    def _activation_derivative_value(self, activation_type, output_value):
        return output_value * (1 - output_value) if activation_type == "Sigmoidal" else 1.0
    
    def _build_net_components(self, neuron_name, connections, activations):
        conns_to = [conn for conn in connections if conn['to'] == neuron_name]
        conns_to.sort(key=lambda x: x['from'])
        
        formula_terms = []
        replacement_terms = []
        calc_terms = []
        
        for conn in conns_to:
            source = conn['from']
            weight = conn.get('weight', 1.0)
            source_value = activations.get(source, 0.0)
            label = self._weight_label(source, neuron_name)
            formula_terms.append(f"{source} * {label}")
            replacement_terms.append(f"{source_value:.4f} * {weight:.4f}")
            calc_terms.append(f"{source_value * weight:.4f}")
        
        if not formula_terms:
            formula_terms = ["0.0000"]
            replacement_terms = ["0.0000"]
            calc_terms = ["0.0000"]
        
        return (
            " + ".join(formula_terms),
            " + ".join(replacement_terms),
            " + ".join(calc_terms)
        )
    
    def _render_forward_simple(
        self,
        inputs,
        targets,
        hidden_neurons,
        output_neurons,
        hidden_results,
        output_results,
        connections,
        activations,
        error_terms,
        error_p,
    ):
        self._append_results("="*70 + "\n")
        self._append_results("PROPAGACIÓN HACIA ADELANTE (FEEDFORWARD)\n")
        self._append_results("="*70 + "\n\n")
        
        input_str = ", ".join([f"{name} = {inputs[name]}" for name in sorted(inputs.keys())])
        target_str = ", ".join([f"{name} = {targets[name]}" for name in sorted(targets.keys())])
        self._append_results("=== CONFIGURACIÓN ===\n\n")
        self._append_results(f"Entradas: {input_str}\n")
        self._append_results(f"Salidas Deseadas: {target_str}\n\n")
        
        if hidden_neurons:
            self._append_results("=== CAPA OCULTA ===\n\n")
            for neuron in hidden_neurons:
                name = neuron['name']
                formula, replacement, calc_terms = self._build_net_components(name, connections, activations)
                net_value = hidden_results[name]['net']
                output_value = hidden_results[name]['output']
                exp_term = math.exp(-net_value) if neuron['activation'] == "Sigmoidal" else None
                
                self._append_results(f"--- NET {name} ---\n")
                self._append_results(f"Fórmula: Net_{name} = Σᵢ (Xᵢ · W_{{i→{name}}})\n")
                self._append_results(f"Reemplazo: Net_{name} = {replacement}\n")
                self._append_results(f"Cálculo: Net_{name} = {calc_terms}\n")
                self._append_results(f"Resultado: Net_{name} = {net_value:.4f}\n\n")
                
                self._append_results(f"--- SALIDA {name} ---\n")
                if neuron['activation'] == "Lineal":
                    self._append_results(f"Fórmula: O_{name} = Net_{name} (Lineal)\n")
                    self._append_results(f"Reemplazo: O_{name} = {net_value:.4f}\n")
                    self._append_results(f"Cálculo: O_{name} = {net_value:.4f}\n")
                else:
                    self._append_results(f"Fórmula: f(Net_{name}) = 1 / (1 + e^(-Net_{name}))\n")
                    self._append_results(f"Reemplazo: f(Net_{name}) = 1 / (1 + e^(-{net_value:.4f}))\n")
                    self._append_results(f"Cálculo: f(Net_{name}) = 1 / (1 + {exp_term:.4f})\n")
                self._append_results(f"Resultado: O_{name} = {output_value:.4f}\n\n")
        
        self._append_results("=== CAPA DE SALIDA ===\n\n")
        for neuron in output_neurons:
            name = neuron['name']
            formula, replacement, calc_terms = self._build_net_components(name, connections, activations)
            net_value = output_results[name]['net']
            output_value = output_results[name]['output']
            
            self._append_results(f"--- NET {name} ---\n")
            self._append_results(f"Fórmula: Net_{name} = Σᵢ (Xᵢ · W_{{i→{name}}})\n")
            self._append_results(f"Reemplazo: Net_{name} = {replacement}\n")
            self._append_results(f"Cálculo: Net_{name} = {calc_terms}\n")
            self._append_results(f"Resultado: Net_{name} = {net_value:.4f}\n\n")
            
            self._append_results(f"--- SALIDA {name} ---\n")
            self._append_results(f"Fórmula: O_{name} = Net_{name} (Sin activación)\n")
            self._append_results(f"Reemplazo: O_{name} = {net_value:.4f}\n")
            self._append_results(f"Cálculo: O_{name} = {net_value:.4f}\n")
            self._append_results(f"Resultado: O_{name} = {output_value:.4f}\n\n")
        
        self._append_results("--- ERROR Ep ---\n")
        error_formula_parts = [f"(S_d - S_o)²" for name, _, _, _ in error_terms]
        error_calc_parts = [f"({target:.4f} - {output:.4f})²" for name, target, output, _ in error_terms]
        error_values = [term for _, _, _, term in error_terms]
        
        self._append_results("Fórmula: Ep = (S_d - S_o)² / 2\n")
        self._append_results(f"Reemplazo: Ep = (1/2) * [{' + '.join(error_calc_parts)}]\n")
        self._append_results(f"Cálculo: Ep = (1/2) * [{' + '.join([f'{val:.4f}' for val in error_values])}]\n")
        self._append_results(f"Resultado: Ep = {error_p:.4f}\n\n")
    
    def _render_forward_latex(
        self,
        inputs,
        targets,
        hidden_neurons,
        output_neurons,
        hidden_results,
        output_results,
        connections,
        activations,
        error_terms,
        error_p,
    ):
        # Configuración
        self._append_results("="*70 + "\n")
        self._append_results("PROPAGACIÓN HACIA ADELANTE (FEEDFORWARD)\n")
        self._append_results("="*70 + "\n\n")
        
        self._append_results("## Configuración de la Red\n\n")
        input_str = ", ".join([f"{name} = {inputs[name]}" for name in sorted(inputs.keys())])
        target_str = ", ".join([f"{name} = {targets[name]}" for name in sorted(targets.keys())])
        self._append_results(f"**Entradas:** {input_str}\n\n")
        self._append_results(f"**Salidas Deseadas:** {target_str}\n\n")
        
        # Capa oculta
        if hidden_neurons:
            self._append_results("## 1. Capa Oculta\n\n")
            for neuron in hidden_neurons:
                self._append_results(f"### Neurona {neuron['name']}\n\n")
                conns_to = [conn for conn in connections if conn['to'] == neuron['name']]
                conns_to.sort(key=lambda x: x['from'])
                formula_terms = [f"{conn['from']} \\cdot W_{{{conn['from']}{neuron['name']}}}" for conn in conns_to]
                calc_terms = [f"{activations[conn['from']]:.4f} \\cdot {conn.get('weight', 1.0):.4f}" for conn in conns_to]
                formula = " + ".join(formula_terms) if formula_terms else "0"
                calc = " + ".join(calc_terms) if calc_terms else "0"
                net = hidden_results[neuron['name']]['net']
                output = hidden_results[neuron['name']]['output']
                
                self._append_results("**Fórmula:**\n")
                self._append_results(f"$$Net_{{{neuron['name']}}} = {formula}$$\n\n")
                self._append_results("**Reemplazo:**\n")
                self._append_results(f"$$Net_{{{neuron['name']}}} = {calc}$$\n\n")
                self._append_results("**Resultado:**\n")
                self._append_results(f"$$Net_{{{neuron['name']}}} = {net:.4f}$$\n\n")
                
                if neuron['activation'] == "Lineal":
                    self._append_results("**Función de Activación:** Lineal\n")
                    self._append_results(f"$$O_{{{neuron['name']}}} = Net_{{{neuron['name']}}} = {output:.4f}$$\n\n")
                else:
                    self._append_results("**Función de Activación:** Sigmoidal\n")
                    self._append_results(f"$$O_{{{neuron['name']}}} = \\frac{{1}}{{1 + e^{{-Net_{{{neuron['name']}}}}}}} = \\frac{{1}}{{1 + e^{{-{net:.4f}}}}} = {output:.4f}$$\n\n")
        
        # Capa de salida
        self._append_results("## 2. Capa de Salida\n\n")
        for neuron in output_neurons:
            self._append_results(f"### Neurona {neuron['name']}\n\n")
            conns_to = [conn for conn in connections if conn['to'] == neuron['name']]
            conns_to.sort(key=lambda x: x['from'])
            formula_terms = [f"{conn['from']} \\cdot W_{{{conn['from']}{neuron['name']}}}" for conn in conns_to]
            calc_terms = [f"{activations[conn['from']]:.4f} \\cdot {conn.get('weight', 1.0):.4f}" for conn in conns_to]
            formula = " + ".join(formula_terms) if formula_terms else "0"
            calc = " + ".join(calc_terms) if calc_terms else "0"
            net = output_results[neuron['name']]['net']
            output = output_results[neuron['name']]['output']
            
            self._append_results("**Fórmula:**\n")
            self._append_results(f"$$Net_{{{neuron['name']}}} = {formula}$$\n\n")
            self._append_results("**Reemplazo:**\n")
            self._append_results(f"$$Net_{{{neuron['name']}}} = {calc}$$\n\n")
            self._append_results("**Resultado:**\n")
            self._append_results(f"$$Net_{{{neuron['name']}}} = {net:.4f}$$\n\n")
            self._append_results("**Salida:**\n")
            self._append_results(f"$$O_{{{neuron['name']}}} = Net_{{{neuron['name']}}} = {output:.4f}$$\n\n")
        
        self._append_results("## 3. Error del Patrón ($E_p$)\n\n")
        self._append_results("**Fórmula:**\n")
        error_formula = " + ".join([f"(t_{{{name}}} - O_{{{name}}})^{{2}}" for name, _, _, _ in error_terms])
        self._append_results(f"$$E_{{p}} = \\frac{{1}}{{2}} \\sum (t_k - O_k)^2 = \\frac{{1}}{{2}} [{error_formula}]$$\n\n")
        self._append_results("**Reemplazo:**\n")
        error_calc = " + ".join([f"({target} - {output:.4f})^{{2}}" for name, target, output, _ in error_terms])
        self._append_results(f"$$E_{{p}} = \\frac{{1}}{{2}} [{error_calc}]$$\n\n")
        self._append_results("**Cálculo:**\n")
        error_vals = " + ".join([f"{term:.4f}" for _, _, _, term in error_terms])
        self._append_results(f"$$E_{{p}} = \\frac{{1}}{{2}} [{error_vals}]$$\n\n")
        self._append_results("**Resultado:**\n")
        self._append_results(f"$$E_{{p}} = {error_p:.4f}$$\n\n")
    
    def _render_backprop_simple(
        self,
        results,
        learning_rate,
        output_deltas,
        output_derivatives,
        hidden_deltas,
        hidden_derivatives,
        delta_contributions,
        new_weights,
        connections,
    ):
        self._append_results("\n" + "="*70 + "\n")
        self._append_results("ACTUALIZACIÓN DE PESOS (BACKPROPAGATION)\n")
        self._append_results("="*70 + "\n\n")
        
        output_neurons = results['output_neurons']
        hidden_neurons = results['hidden_neurons']
        targets = results['targets']
        output_results = results['output_results']
        hidden_results = results['hidden_results']
        activations = results['activations']
        
        self._append_results("=== DELTAS - CAPA DE SALIDA ===\n\n")
        if output_derivatives and all(abs(val - 1.0) < 1e-6 for val in output_derivatives.values()):
            self._append_results("(La derivada f'(Net) de la capa de salida Lineal es 1.0. El Delta es Sd - So.)\n\n")
        
        for neuron in output_neurons:
            name = neuron['name']
            target = targets[name]
            output_value = output_results[name]['output']
            derivative = output_derivatives[name]
            delta = output_deltas[name]
            activation_type = neuron.get('activation', "Lineal")
            
            self._append_results(f"--- DELTA {name} ---\n")
            if activation_type == "Sigmoidal":
                self._append_results(f"Fórmula: δ_{name} = (t_{name} - O_{name}) * O_{name} * (1 - O_{name})\n")
                self._append_results(f"Reemplazo: δ_{name} = ({target:.4f} - {output_value:.4f}) * {output_value:.4f} * (1 - {output_value:.4f})\n")
            else:
                self._append_results(f"Fórmula: δ_{name} = (S_d - S_o) · f'(Net_{name})\n")
                self._append_results(f"Reemplazo: δ_{name} = ({target:.4f} - {output_value:.4f}) · {derivative:.4f}\n")
            self._append_results(f"Cálculo: δ_{name} = {delta:.4f}\n")
            self._append_results(f"Resultado: δ_{name} = {delta:.4f}\n\n")
        
        if hidden_neurons:
            self._append_results("=== DERIVADAS Y DELTAS - CAPA OCULTA ===\n\n")
            for neuron in hidden_neurons:
                name = neuron['name']
                activation_type = neuron['activation']
                derivative = hidden_derivatives.get(name, 1.0)
                output_value = hidden_results[name]['output']
                
                # Derivada
                self._append_results(f"--- DERIVADA {name} ---\n")
                if activation_type == "Sigmoidal":
                    self._append_results(f"Fórmula: f'(Net_{name}) = f(Net_{name}) · (1 - f(Net_{name}))\n")
                    self._append_results(f"Reemplazo: f'(Net_{name}) = {output_value:.4f} · (1 - {output_value:.4f})\n")
                    self._append_results(f"Cálculo: f'(Net_{name}) = {output_value:.4f} · {1 - output_value:.4f}\n")
                else:
                    self._append_results(f"Fórmula: f'(Net_{name}) = 1.0000 (f' es Lineal)\n")
                    self._append_results("Reemplazo: f'(Net_{name}) = 1.0000\n")
                    self._append_results("Cálculo: f'(Net_{name}) = 1.0000\n")
                self._append_results(f"Resultado: f'(Net_{name}) = {derivative:.4f}\n\n")
                
                # Delta
                contributions = delta_contributions.get(name, [])
                self._append_results(f"--- DELTA {name} ---\n")
                if contributions:
                    formula_terms = [f"(δ_{item['to']} * {self._weight_label(name, item['to'])})" for item in contributions]
                    replacement_terms = [f"{item['delta']:.4f} * {item['weight']:.4f}" for item in contributions]
                    calc_terms = [f"{item['delta'] * item['weight']:.4f}" for item in contributions]
                    self._append_results(f"Fórmula: δ_{name} = δₖ · W_{{k→{name}}} · f'(Net_{name})\n")
                    self._append_results(f"Reemplazo: δ_{name} = ({' + '.join(replacement_terms)}) · {derivative:.4f}\n")
                    self._append_results(f"Cálculo: δ_{name} = ({' + '.join(calc_terms)}) · {derivative:.4f}\n")
                else:
                    self._append_results(f"Fórmula: δ_{name} = 0 * f'(Net_{name})\n")
                    self._append_results(f"Reemplazo: δ_{name} = 0 * {derivative:.4f}\n")
                    self._append_results("Cálculo: δ_{name} = 0.0000\n")
                self._append_results(f"Resultado: δ_{name} = {hidden_deltas[name]:.4f}\n\n")
        
        self._append_results("--- ACTUALIZACIÓN DE PESOS ---\n")
        self._append_results("Fórmula general: W_nuevo(t+1) = W_viejo(t) + ΔW\n")
        self._append_results("Donde: ΔW = α · δ_destino · E_entrada\n\n")
        
        ordered_weights = sorted(new_weights.items(), key=lambda x: (x[0][0], x[0][1]))
        for (from_name, to_name), weight_info in ordered_weights:
            delta_used = output_deltas.get(to_name, hidden_deltas.get(to_name, 0.0))
            input_val = activations[from_name]
            delta_w = learning_rate * delta_used * input_val
            
            # Determinar tipo de conexión
            if from_name.startswith('X'):
                # Entrada a oculta
                self._append_results(f"--- PESO {from_name} -> {to_name} (Entrada→Oculta) ---\n")
                self._append_results(f"Fórmula: W_{{i→j}}(t+1) = W_{{i→j}}(t) + α · δ_j · X_i\n")
            else:
                # Oculta a salida
                self._append_results(f"--- PESO {from_name} -> {to_name} (Oculta→Salida) ---\n")
                self._append_results(f"Fórmula: W_{{k→j}}(t+1) = W_{{k→j}}(t) + α · δ_k · f(Net_j)\n")
            
            self._append_results(f"Reemplazo: W_nuevo = {weight_info['old']:.4f} + {learning_rate:.4f} · {delta_used:.4f} · {input_val:.4f}\n")
            self._append_results(f"Cálculo: ΔW = {delta_w:.4f}, W_nuevo = {weight_info['old']:.4f} + {delta_w:.4f}\n")
            self._append_results(f"Resultado: W_nuevo = {weight_info['new']:.4f}\n\n")
        
        self._append_results("--- **TABLA RESUMEN FINAL DE PESOS** ---\n\n")
        self._append_results("| Tipo | Conexión | Peso Final |\n")
        self._append_results("|:---|:---|:---|\n")
        for (from_name, to_name), weight_info in ordered_weights:
            conn_type = (
                "Entrada→Oculta"
                if from_name.startswith('X')
                else "Oculta→Salida"
                if to_name.startswith('S')
                else "Oculta→Oculta"
            )
            self._append_results(f"| {conn_type} | {from_name} -> {to_name} | ${weight_info['new']:.4f}$ |\n")
    
    def _render_backprop_latex(
        self,
        results,
        learning_rate,
        output_deltas,
        hidden_deltas,
        new_weights,
        connections,
    ):
        self._append_results("\n" + "="*70 + "\n")
        self._append_results("ACTUALIZACIÓN DE PESOS (BACKPROPAGATION)\n")
        self._append_results("="*70 + "\n\n")
        
        output_neurons = results['output_neurons']
        hidden_neurons = results['hidden_neurons']
        targets = results['targets']
        output_results = results['output_results']
        hidden_results = results['hidden_results']
        activations = results['activations']
        
        self._append_results("## 1. Cálculo de Deltas ($\\delta$) - Capa de Salida\n\n")
        for neuron in output_neurons:
            name = neuron['name']
            target = targets[name]
            output_value = output_results[name]['output']
            delta = output_deltas[name]
            activation = neuron.get('activation', "Lineal")
            
            self._append_results(f"### Neurona {name}\n\n")
            self._append_results("**Fórmula:**\n")
            if activation == "Sigmoidal":
                self._append_results(f"$$\\delta_{{{name}}} = (t_{{{name}}} - O_{{{name}}}) \\cdot O_{{{name}}} \\cdot (1 - O_{{{name}}})$$\n\n")
                self._append_results("**Reemplazo:**\n")
                self._append_results(f"$$\\delta_{{{name}}} = ({target} - {output_value:.4f}) \\cdot {output_value:.4f} \\cdot (1 - {output_value:.4f})$$\n\n")
            else:
                self._append_results(f"$$\\delta_{{{name}}} = t_{{{name}}} - O_{{{name}}}$$\n\n")
                self._append_results("**Reemplazo:**\n")
                self._append_results(f"$$\\delta_{{{name}}} = {target} - {output_value:.4f}$$\n\n")
            self._append_results("**Resultado:**\n")
            self._append_results(f"$$\\delta_{{{name}}} = {delta:.4f}$$\n\n")
        
        if hidden_neurons:
            self._append_results("## 2. Cálculo de Deltas ($\\delta$) - Capa Oculta\n\n")
            for neuron in hidden_neurons:
                name = neuron['name']
                delta = hidden_deltas[name]
                conns_from = [conn for conn in connections if conn['from'] == name]
                conns_from.sort(key=lambda x: x['to'])
                
                self._append_results(f"### Neurona {name}\n\n")
                delta_terms = []
                for conn in conns_from:
                    to_name = conn['to']
                    if to_name in output_deltas or to_name in hidden_deltas:
                        multiplier = conn.get('weight', 1.0) if conn.get('has_weight', True) else 1.0
                        delta_terms.append(f"\\delta_{{{to_name}}} \\cdot W_{{{name}{to_name}}}")
                if delta_terms:
                    self._append_results("**Fórmula:**\n")
                    self._append_results(f"$$\\delta_{{{name}}} = \\sum \\delta_k W_{{k{name}}} = {' + '.join(delta_terms)}$$\n\n")
                else:
                    self._append_results("**Fórmula:**\n")
                    self._append_results(f"$$\\delta_{{{name}}} = 0$$\n\n")
                self._append_results("**Resultado:**\n")
                self._append_results(f"$$\\delta_{{{name}}} = {delta:.4f}$$\n\n")
        
        self._append_results("## 3. Actualización de Pesos\n\n")
        self._append_results("**Fórmula:**\n")
        self._append_results("$$\\Delta W = c \\cdot \\delta \\cdot O_{entrada}$$\n")
        self._append_results("$$W_{nuevo} = W_{viejo} + \\Delta W$$\n\n")
        
        self._append_results("| Conexión | Fórmula | Reemplazo | $\\Delta W$ | $W_{viejo}$ | $W_{nuevo}$ |\n")
        self._append_results("|:---|:---|:---|:---|:---|:---|\n")
        for (from_name, to_name), weights in sorted(new_weights.items(), key=lambda x: (x[0][0], x[0][1])):
            delta_used = output_deltas.get(to_name, hidden_deltas.get(to_name, 0.0))
            input_val = activations[from_name]
            formula = f"c \\cdot \\delta_{{{to_name}}} \\cdot {from_name}"
            replacement = f"{learning_rate} \\cdot {delta_used:.4f} \\cdot {input_val:.4f}"
            self._append_results(f"| {from_name} → {to_name} | ${formula}$ | ${replacement}$ | ${weights['delta']:.4f}$ | ${weights['old']:.4f}$ | ${weights['new']:.4f}$ |\n")
        
        self._append_results("\n--- **TABLA RESUMEN FINAL DE PESOS** ---\n\n")
        self._append_results("| Tipo | Conexión | Peso Final |\n")
        self._append_results("|:---|:---|:---|\n")
        for (from_name, to_name), weights in sorted(new_weights.items(), key=lambda x: (x[0][0], x[0][1])):
            conn_type = (
                "Entrada→Oculta"
                if from_name.startswith('X')
                else "Oculta→Salida"
                if to_name.startswith('S')
                else "Oculta→Oculta"
            )
            self._append_results(f"| {conn_type} | {from_name} → {to_name} | ${weights['new']:.4f}$ |\n")
    
    def sigmoid(self, x):
        """Función sigmoidal."""
        x = max(-500, min(500, x))
        return 1 / (1 + math.exp(-x))
    
    def linear(self, x):
        """Función lineal."""
        return x
    
    def get_activation_func(self, activation_type):
        """Obtiene la función de activación."""
        return self.linear if activation_type == "Lineal" else self.sigmoid
    
    def calculate_forward(self):
        """Calcula forward propagation."""
        try:
            neurons = self.network_data['neurons']
            connections = self.network_data['connections']
            inputs = self.network_data.get('inputs', {})
            targets = self.network_data.get('targets', {})
            
            # Organizar neuronas por capas
            input_neurons = sorted([n for n in neurons if n['type'] == 'input'], key=lambda x: x['name'])
            hidden_neurons = sorted([n for n in neurons if n['type'] == 'hidden'], key=lambda x: x['name'])
            output_neurons = sorted([n for n in neurons if n['type'] == 'output'], key=lambda x: x['name'])
            
            # Crear mapa de neuronas por nombre
            neuron_map = {n['name']: n for n in neurons}
            
            # Diccionario de activaciones
            activations = {}
            
            # Inicializar entradas
            for neuron in input_neurons:
                activations[neuron['name']] = inputs.get(neuron['name'], 0.0)
            
            # Calcular capa oculta
            hidden_results = {}
            for neuron in hidden_neurons:
                net = 0.0
                for conn in connections:
                    if conn['to'] == neuron['name']:
                        net += activations[conn['from']] * conn.get('weight', 1.0)
                act_func = self.get_activation_func(neuron['activation'])
                output = act_func(net)
                hidden_results[neuron['name']] = {'net': net, 'output': output}
                activations[neuron['name']] = output
            
            # Calcular capa de salida
            output_results = {}
            for neuron in output_neurons:
                net = 0.0
                for conn in connections:
                    if conn['to'] == neuron['name']:
                        # Si es conexión oculta->salida sin peso, no multiplicar
                        if not conn.get('has_weight', True):
                            net += activations[conn['from']]
                        else:
                            net += activations[conn['from']] * conn['weight']
                # Las neuronas de salida NO tienen activación, solo pasan el net
                output = net  # O = Net (sin función de activación)
                output_results[neuron['name']] = {'net': net, 'output': output}
                activations[neuron['name']] = output
            
            # Calcular error
            error_p = 0.0
            error_terms = []
            for neuron in output_neurons:
                target = targets.get(neuron['name'], 0.0)
                output = output_results[neuron['name']]['output']
                error_term = (target - output)**2
                error_terms.append((neuron['name'], target, output, error_term))
                error_p += error_term
            error_p = 0.5 * error_p
            
            if self.format_var.get() == "Simple":
                self._render_forward_simple(
                    inputs,
                    targets,
                    hidden_neurons,
                    output_neurons,
                    hidden_results,
                    output_results,
                    connections,
                    activations,
                    error_terms,
                    error_p,
                )
            else:
                self._render_forward_latex(
                    inputs,
                    targets,
                    hidden_neurons,
                    output_neurons,
                    hidden_results,
                    output_results,
                    connections,
                    activations,
                    error_terms,
                    error_p,
                )
            
            # Guardar para backpropagation
            self.last_results = {
                'inputs': inputs,
                'targets': targets,
                'activations': activations,
                'hidden_results': hidden_results,
                'output_results': output_results,
                'error_p': error_p,
                'error_terms': error_terms,
                'input_neurons': input_neurons,
                'hidden_neurons': hidden_neurons,
                'output_neurons': output_neurons,
                'neurons': neurons,
                'connections': connections
            }
            
        except ValueError as e:
            messagebox.showerror("Error", f"Por favor ingrese valores numéricos válidos.\n{e}")
        except Exception as e:
            import traceback
            messagebox.showerror("Error", f"Error en el cálculo: {e}\n\n{traceback.format_exc()}")
    
    def calculate_backprop(self):
        """Calcula backpropagation."""
        if not self.last_results:
            messagebox.showwarning("Advertencia", "Primero debe calcular Forward Propagation.")
            return
        
        try:
            r = self.last_results
            c = float(self.learning_rate_var.get())
            connections = r['connections']
            
            # Calcular deltas de capa de salida considerando la derivada correspondiente
            output_deltas = {}
            output_derivatives = {}
            neuron_lookup = {n['name']: n for n in r['neurons']}
            for neuron in r['output_neurons']:
                name = neuron['name']
                target = r['targets'][name]
                output_value = r['output_results'][name]['output']
                activation_type = neuron_lookup.get(name, {}).get('activation', "Lineal")
                derivative = self._activation_derivative_value(activation_type, output_value)
                delta = (target - output_value) * derivative
                output_derivatives[name] = derivative
                output_deltas[name] = delta
            
            # Calcular deltas de capa oculta mediante recursión
            hidden_neurons = r['hidden_neurons']
            hidden_names = {n['name'] for n in hidden_neurons}
            connections_from = {}
            for conn in connections:
                connections_from.setdefault(conn['from'], []).append(conn)
            
            hidden_deltas = {}
            hidden_derivatives = {}
            delta_contributions = {}
            
            def compute_hidden_delta(neuron_name):
                if neuron_name in hidden_deltas:
                    return hidden_deltas[neuron_name]
                
                outgoing = connections_from.get(neuron_name, [])
                contributions = []
                delta_sum = 0.0
                
                for conn in outgoing:
                    to_name = conn['to']
                    weight = conn.get('weight', 1.0)
                    if to_name in output_deltas:
                        dest_delta = output_deltas[to_name]
                    elif to_name in hidden_names:
                        dest_delta = compute_hidden_delta(to_name)
                    else:
                        continue
                    contributions.append({'to': to_name, 'delta': dest_delta, 'weight': weight})
                    delta_sum += dest_delta * weight
                
                activation_type = neuron_lookup[neuron_name]['activation']
                output_value = r['hidden_results'][neuron_name]['output']
                derivative = self._activation_derivative_value(activation_type, output_value)
                final_delta = delta_sum * derivative
                
                hidden_deltas[neuron_name] = final_delta
                hidden_derivatives[neuron_name] = derivative
                delta_contributions[neuron_name] = contributions
                return final_delta
            
            for neuron in hidden_neurons:
                compute_hidden_delta(neuron['name'])
            
            # Actualizar pesos (solo conexiones con peso)
            new_weights = {}
            conn_list = []  # Lista para mantener el orden y acceso a los datos originales
            for conn in connections:
                if not conn.get('has_weight', True):
                    continue
                
                old_weight = conn['weight']
                
                # Determinar delta según tipo de conexión
                if conn['to'] in output_deltas:
                    delta_w = c * output_deltas[conn['to']] * r['activations'][conn['from']]
                else:
                    delta_w = c * hidden_deltas[conn['to']] * r['activations'][conn['from']]
                
                new_weight = old_weight + delta_w
                # Usar tupla (from, to) como clave en lugar del diccionario
                conn_key = (conn['from'], conn['to'])
                new_weights[conn_key] = {
                    'old': old_weight, 
                    'delta': delta_w, 
                    'new': new_weight,
                    'conn': conn  # Guardar referencia al conn original
                }
                conn_list.append((conn_key, conn))
            
            # Mostrar resultados
            if self.format_var.get() == "Simple":
                self._render_backprop_simple(
                    r,
                    c,
                    output_deltas,
                    output_derivatives,
                    hidden_deltas,
                    hidden_derivatives,
                    delta_contributions,
                    new_weights,
                    connections,
                )
            else:
                self._render_backprop_latex(
                    r,
                    c,
                    output_deltas,
                    hidden_deltas,
                    new_weights,
                    connections,
                )
            
        except Exception as e:
            import traceback
            messagebox.showerror("Error", f"Error en backpropagation: {e}\n\n{traceback.format_exc()}")
    
    def calculate_all(self):
        """Calcula forward y backpropagation."""
        self.calculate_forward()
        if self.last_results:
            self.calculate_backprop()
    
    def _append_results(self, text):
        """Agrega texto a los resultados, formateando fórmulas matemáticas."""
        formatted_text = format_math_text(text)
        self.results_text.insert(tk.END, formatted_text)
        self.results_text.see(tk.END)
    
    def copy_results(self):
        """Copia los resultados al portapapeles."""
        try:
            content = self.results_text.get("1.0", tk.END)
            self.window.clipboard_clear()
            self.window.clipboard_append(content)
            
            # Guardar en el menú principal si está disponible
            try:
                if hasattr(self.master, 'last_result'):
                    self.master.last_result = content
                current = self.window
                while current:
                    if hasattr(current, 'last_result'):
                        current.last_result = content
                        break
                    current = current.master if hasattr(current, 'master') else None
            except:
                pass
            
            # No mostrar mensaje para no interrumpir
        except Exception as e:
            pass
    
    def export_simple_text(self):
        """Exporta los resultados en formato de texto simple sin LaTeX."""
        try:
            # Regenerar con formato simple
            old_format = self.format_var.get()
            self.format_var.set("Simple")
            
            # Limpiar y recalcular
            self.results_text.delete("1.0", tk.END)
            if self.last_results:
                # Recalcular forward y backprop con formato simple
                self.calculate_forward()
                if self.last_results:
                    self.calculate_backprop()
            else:
                self._load_network_data()
            
            # Copiar al portapapeles
            content = self.results_text.get("1.0", tk.END)
            self.window.clipboard_clear()
            self.window.clipboard_append(content)
            
            # Restaurar formato
            self.format_var.set(old_format)
            
            # Guardar en el menú principal
            try:
                if hasattr(self.master, 'last_result'):
                    self.master.last_result = content
            except:
                pass
        except Exception as e:
            pass
    
    def update_font_size(self):
        """Actualiza el tamaño de fuente del área de resultados."""
        font_size = self.font_size_var.get()
        self.results_text.config(font=('Courier', font_size))
    
    def clear_results(self):
        """Limpia los resultados."""
        self.results_text.delete("1.0", tk.END)
        self._load_network_data()


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    
    # Datos de ejemplo
    example_data = {
        'neurons': [
            {'name': 'X1', 'type': 'input', 'x': 100, 'y': 100, 'activation': 'Lineal'},
            {'name': 'X2', 'type': 'input', 'x': 100, 'y': 200, 'activation': 'Lineal'},
            {'name': 'O1', 'type': 'hidden', 'x': 400, 'y': 150, 'activation': 'Sigmoidal'},
            {'name': 'S1', 'type': 'output', 'x': 700, 'y': 150, 'activation': 'Sigmoidal'},
        ],
        'connections': [
            {'from': 'X1', 'to': 'O1', 'weight': 0.5, 'has_weight': True},
            {'from': 'X2', 'to': 'O1', 'weight': 0.3, 'has_weight': True},
            {'from': 'O1', 'to': 'S1', 'weight': 1.0, 'has_weight': False},
        ],
        'inputs': {'X1': 1.0, 'X2': 0.5},
        'targets': {'S1': 1.0}
    }
    
    MLPCalculationView(root, example_data)
    root.mainloop()

