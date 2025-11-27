"""
Vista para ejercicios de MLP con forward propagation y backpropagation.
Permite configurar funciones de activación por neurona (Lineal/Sigmoidal).
Vista dinámica que permite configurar el número de neuronas por capa.
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import math
import numpy as np
from Common.math_formatter import format_math_text


class MLPExerciseView:
    """Vista para resolver ejercicios de MLP paso a paso."""
    
    def __init__(self, master):
        self.master = master
        self.window = tk.Toplevel(master)
        self.window.title("Ejercicio MLP - Forward y Backpropagation")
        from Common.window_utils import maximize_window, set_discreet_icon
        maximize_window(self.window)
        set_discreet_icon(self.window)
        self.window.minsize(1200, 700)
        
        # Variables de configuración
        self.num_inputs = 2
        self.num_hidden = 2
        self.num_outputs = 3
        
        # Diccionarios dinámicos para almacenar variables
        self.input_vars = {}
        self.target_vars = {}
        self.weight_input_hidden_vars = {}
        self.weight_hidden_output_vars = {}
        self.activation_vars = {}
        
        self._setup_ui()
    
    def _setup_ui(self):
        """Configura la interfaz de usuario."""
        # Frame principal con paneles
        main_paned = ttk.PanedWindow(self.window, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Panel izquierdo: Configuración (con scroll)
        config_frame = ttk.Frame(main_paned)
        main_paned.add(config_frame, weight=1)
        
        # Canvas con scrollbar para configuración
        config_canvas = tk.Canvas(config_frame, bg='white')
        config_scrollbar = ttk.Scrollbar(config_frame, orient="vertical", command=config_canvas.yview)
        config_scrollable_frame = ttk.Frame(config_canvas)
        
        config_scrollable_frame.bind(
            "<Configure>",
            lambda e: config_canvas.configure(scrollregion=config_canvas.bbox("all"))
        )
        
        config_canvas.create_window((0, 0), window=config_scrollable_frame, anchor="nw")
        config_canvas.configure(yscrollcommand=config_scrollbar.set)
        
        config_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        config_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Panel derecho: Resultados
        results_frame = ttk.LabelFrame(main_paned, text="Resultados y Cálculos", padding=10)
        main_paned.add(results_frame, weight=2)
        
        self._setup_config_panel(config_scrollable_frame)
        self._setup_results_panel(results_frame)
        
        # Bind mousewheel solo al canvas
        def _on_mousewheel(event):
            if config_canvas.winfo_exists():
                try:
                    config_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
                except:
                    pass
        config_canvas.bind("<MouseWheel>", _on_mousewheel)
    
    def _setup_config_panel(self, parent):
        """Configura el panel de configuración."""
        # Configuración de arquitectura
        arch_frame = ttk.LabelFrame(parent, text="Arquitectura de la Red", padding=10)
        arch_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Label(arch_frame, text="Número de entradas:").grid(row=0, column=0, sticky="w", padx=5, pady=2)
        self.num_inputs_var = tk.StringVar(value="2")
        ttk.Entry(arch_frame, textvariable=self.num_inputs_var, width=10).grid(row=0, column=1, padx=5, pady=2)
        
        ttk.Label(arch_frame, text="Número de neuronas ocultas:").grid(row=1, column=0, sticky="w", padx=5, pady=2)
        self.num_hidden_var = tk.StringVar(value="2")
        ttk.Entry(arch_frame, textvariable=self.num_hidden_var, width=10).grid(row=1, column=1, padx=5, pady=2)
        
        ttk.Label(arch_frame, text="Número de salidas:").grid(row=2, column=0, sticky="w", padx=5, pady=2)
        self.num_outputs_var = tk.StringVar(value="3")
        ttk.Entry(arch_frame, textvariable=self.num_outputs_var, width=10).grid(row=2, column=1, padx=5, pady=2)
        
        ttk.Button(arch_frame, text="Aplicar Configuración", command=self.update_architecture).grid(row=3, column=0, columnspan=2, pady=10)
        
        # Tasa de aprendizaje
        learning_frame = ttk.LabelFrame(parent, text="Tasa de Aprendizaje", padding=5)
        learning_frame.pack(fill=tk.X, pady=5, padx=5)
        
        self.c_var = tk.StringVar(value="0.6")
        ttk.Label(learning_frame, text="c:").pack(side=tk.LEFT, padx=5)
        ttk.Entry(learning_frame, textvariable=self.c_var, width=15).pack(side=tk.LEFT, padx=5)
        
        # Frame para contenido dinámico
        self.dynamic_frame = ttk.Frame(parent)
        self.dynamic_frame.pack(fill=tk.BOTH, expand=True, pady=5, padx=5)
        
        # Inicializar con configuración por defecto
        self.update_architecture()
    
    def update_architecture(self):
        """Actualiza la arquitectura de la red."""
        try:
            self.num_inputs = int(self.num_inputs_var.get())
            self.num_hidden = int(self.num_hidden_var.get())
            self.num_outputs = int(self.num_outputs_var.get())
            
            if self.num_inputs < 1 or self.num_hidden < 1 or self.num_outputs < 1:
                raise ValueError("Todos los valores deben ser mayores a 0")
            
            # Limpiar frame dinámico
            for widget in self.dynamic_frame.winfo_children():
                widget.destroy()
            
            # Reinicializar diccionarios
            self.input_vars = {}
            self.target_vars = {}
            self.weight_input_hidden_vars = {}
            self.weight_hidden_output_vars = {}
            self.activation_vars = {}
            
            # Crear widgets dinámicos
            self._create_input_widgets()
            self._create_target_widgets()
            self._create_weight_widgets()
            self._create_activation_widgets()
            self._create_action_buttons()
            
        except ValueError as e:
            messagebox.showerror("Error", f"Valores inválidos: {e}")
    
    def _create_input_widgets(self):
        """Crea widgets para entradas."""
        inputs_frame = ttk.LabelFrame(self.dynamic_frame, text="Entradas", padding=5)
        inputs_frame.pack(fill=tk.X, pady=5)
        
        for i in range(1, self.num_inputs + 1):
            var = tk.StringVar(value="0.0")
            self.input_vars[f'x{i}'] = var
            ttk.Label(inputs_frame, text=f"x{i}:").grid(row=i-1, column=0, sticky="w", padx=5, pady=2)
            ttk.Entry(inputs_frame, textvariable=var, width=15).grid(row=i-1, column=1, padx=5, pady=2)
    
    def _create_target_widgets(self):
        """Crea widgets para salidas deseadas."""
        targets_frame = ttk.LabelFrame(self.dynamic_frame, text="Salidas Deseadas (Targets)", padding=5)
        targets_frame.pack(fill=tk.X, pady=5)
        
        for i in range(1, self.num_outputs + 1):
            var = tk.StringVar(value="1.0")
            self.target_vars[f't{i}'] = var
            ttk.Label(targets_frame, text=f"S{i} (N{self.num_hidden+i}):").grid(row=i-1, column=0, sticky="w", padx=5, pady=2)
            ttk.Entry(targets_frame, textvariable=var, width=15).grid(row=i-1, column=1, padx=5, pady=2)
    
    def _create_weight_widgets(self):
        """Crea widgets para pesos."""
        # Pesos Entrada -> Oculta
        weights_input_frame = ttk.LabelFrame(self.dynamic_frame, text="Pesos Entrada → Capa Oculta", padding=5)
        weights_input_frame.pack(fill=tk.X, pady=5)
        
        row = 0
        for h in range(1, self.num_hidden + 1):
            for i in range(1, self.num_inputs + 1):
                var = tk.StringVar(value="0.0")
                self.weight_input_hidden_vars[f'w{h}{i}'] = var
                ttk.Label(weights_input_frame, text=f"W{h}-x{i} (N{h}←x{i}):").grid(row=row, column=0, sticky="w", padx=5, pady=2)
                ttk.Entry(weights_input_frame, textvariable=var, width=15).grid(row=row, column=1, padx=5, pady=2)
                row += 1
        
        # Pesos Oculta -> Salida
        weights_output_frame = ttk.LabelFrame(self.dynamic_frame, text="Pesos Capa Oculta → Salida", padding=5)
        weights_output_frame.pack(fill=tk.X, pady=5)
        
        row = 0
        for o in range(1, self.num_outputs + 1):
            for h in range(1, self.num_hidden + 1):
                var = tk.StringVar(value="0.0")
                self.weight_hidden_output_vars[f'w{self.num_hidden+o}{h}'] = var
                ttk.Label(weights_output_frame, text=f"W{self.num_hidden+o}-{h} (N{self.num_hidden+o}←N{h}):").grid(row=row, column=0, sticky="w", padx=5, pady=2)
                ttk.Entry(weights_output_frame, textvariable=var, width=15).grid(row=row, column=1, padx=5, pady=2)
                row += 1
    
    def _create_activation_widgets(self):
        """Crea widgets para funciones de activación."""
        activation_frame = ttk.LabelFrame(self.dynamic_frame, text="Funciones de Activación", padding=5)
        activation_frame.pack(fill=tk.X, pady=5)
        
        # Neuronas ocultas
        for h in range(1, self.num_hidden + 1):
            var = tk.StringVar(value="Lineal")
            self.activation_vars[f'N{h}'] = var
            ttk.Label(activation_frame, text=f"N{h}:").grid(row=h-1, column=0, sticky="w", padx=5, pady=2)
            ttk.Combobox(activation_frame, textvariable=var, values=["Lineal", "Sigmoidal"], 
                         state="readonly", width=12).grid(row=h-1, column=1, padx=5, pady=2)
        
        # Neuronas de salida
        for o in range(1, self.num_outputs + 1):
            var = tk.StringVar(value="Sigmoidal")
            self.activation_vars[f'N{self.num_hidden+o}'] = var
            ttk.Label(activation_frame, text=f"N{self.num_hidden+o}:").grid(row=self.num_hidden+o-1, column=0, sticky="w", padx=5, pady=2)
            ttk.Combobox(activation_frame, textvariable=var, values=["Lineal", "Sigmoidal"], 
                         state="readonly", width=12).grid(row=self.num_hidden+o-1, column=1, padx=5, pady=2)
    
    def _create_action_buttons(self):
        """Crea botones de acción."""
        btn_frame = ttk.Frame(self.dynamic_frame)
        btn_frame.pack(fill=tk.X, pady=10)
        
        ttk.Button(btn_frame, text="Calcular Forward", command=self.calculate_forward).pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="Calcular Backpropagation", command=self.calculate_backprop).pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="Calcular Todo", command=self.calculate_all).pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="📋 Copiar Resultados", command=self.copy_results).pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="Limpiar", command=self.clear_results).pack(fill=tk.X, pady=2)
    
    def _setup_results_panel(self, parent):
        """Configura el panel de resultados."""
        # Frame para controles de fuente
        font_control_frame = ttk.Frame(parent)
        font_control_frame.pack(fill=tk.X, pady=(0, 5))
        
        ttk.Label(font_control_frame, text="Tamaño de fuente:").pack(side=tk.LEFT, padx=5)
        self.font_size_var = tk.IntVar(value=9)
        font_size_spinbox = tk.Spinbox(font_control_frame, from_=8, to=20, textvariable=self.font_size_var, 
                                      width=5, command=self.update_font_size)
        font_size_spinbox.pack(side=tk.LEFT, padx=5)
        ttk.Button(font_control_frame, text="Aplicar", command=self.update_font_size).pack(side=tk.LEFT, padx=5)
        
        self.results_text = scrolledtext.ScrolledText(parent, wrap=tk.WORD, font=('Courier', 9))
        self.results_text.pack(fill=tk.BOTH, expand=True)
    
    def sigmoid(self, x):
        """Función sigmoidal."""
        x = max(-500, min(500, x))
        return 1 / (1 + math.exp(-x))
    
    def linear(self, x):
        """Función lineal."""
        return x
    
    def get_activation_func(self, neuron_name):
        """Obtiene la función de activación para una neurona."""
        act_type = self.activation_vars.get(neuron_name, tk.StringVar(value="Lineal")).get()
        return self.linear if act_type == "Lineal" else self.sigmoid
    
    def calculate_forward(self):
        """Calcula forward propagation."""
        try:
            # Obtener valores de entrada
            inputs = {}
            for i in range(1, self.num_inputs + 1):
                inputs[f'x{i}'] = float(self.input_vars[f'x{i}'].get())
            
            # Obtener targets
            targets = {}
            for i in range(1, self.num_outputs + 1):
                targets[f't{i}'] = float(self.target_vars[f't{i}'].get())
            
            # Obtener pesos entrada -> oculta
            weights_input_hidden = {}
            for h in range(1, self.num_hidden + 1):
                weights_input_hidden[f'h{h}'] = {}
                for i in range(1, self.num_inputs + 1):
                    weights_input_hidden[f'h{h}'][f'x{i}'] = float(self.weight_input_hidden_vars[f'w{h}{i}'].get())
            
            # Obtener pesos oculta -> salida
            weights_hidden_output = {}
            for o in range(1, self.num_outputs + 1):
                weights_hidden_output[f'o{o}'] = {}
                for h in range(1, self.num_hidden + 1):
                    weights_hidden_output[f'o{o}'][f'h{h}'] = float(self.weight_hidden_output_vars[f'w{self.num_hidden+o}{h}'].get())
            
            # Calcular capa oculta
            hidden_nets = {}
            hidden_outputs = {}
            for h in range(1, self.num_hidden + 1):
                net = 0.0
                for i in range(1, self.num_inputs + 1):
                    net += inputs[f'x{i}'] * weights_input_hidden[f'h{h}'][f'x{i}']
                hidden_nets[f'h{h}'] = net
                act_func = self.get_activation_func(f'N{h}')
                hidden_outputs[f'h{h}'] = act_func(net)
            
            # Calcular capa de salida
            output_nets = {}
            outputs = {}
            for o in range(1, self.num_outputs + 1):
                net = 0.0
                for h in range(1, self.num_hidden + 1):
                    net += hidden_outputs[f'h{h}'] * weights_hidden_output[f'o{o}'][f'h{h}']
                output_nets[f'o{o}'] = net
                act_func = self.get_activation_func(f'N{self.num_hidden+o}')
                outputs[f'o{o}'] = act_func(net)
            
            # Calcular error
            error_p = 0.0
            error_terms = []
            for o in range(1, self.num_outputs + 1):
                error_term = (targets[f't{o}'] - outputs[f'o{o}'])**2
                error_terms.append(error_term)
                error_p += error_term
            error_p = 0.5 * error_p
            
            # Mostrar resultados
            self.results_text.delete("1.0", tk.END)
            self._append_results("="*70 + "\n")
            self._append_results("PROPAGACIÓN HACIA ADELANTE (FEEDFORWARD)\n")
            self._append_results("="*70 + "\n\n")
            
            self._append_results("## 🧐 Configuración de la Red Neuronal\n\n")
            self._append_results("| Elemento | Valor |\n")
            self._append_results("|:---|:---|\n")
            input_str = ", ".join([f"$x_{i} = {inputs[f'x{i}']}$" for i in range(1, self.num_inputs + 1)])
            self._append_results(f"| **Entradas** | {input_str} |\n")
            target_str = ", ".join([f"$t_{i} = {targets[f't{i}']}$" for i in range(1, self.num_outputs + 1)])
            self._append_results(f"| **Salida Deseada** | {target_str} |\n\n")
            
            self._append_results("## 1. Propagación Hacia Adelante (Feedforward)\n\n")
            self._append_results("### 🚀 Capa Oculta\n\n")
            
            # Mostrar cálculos de capa oculta
            for h in range(1, self.num_hidden + 1):
                self._append_results(f"#### 🎯 Neurona $N_{h}$\n\n")
                
                # Separador NET
                self._append_results("--- **NET** ---\n\n")
                
                # Fórmula
                net_terms = " + ".join([f"x_{i} \\cdot W_{{{h}{i}}}" for i in range(1, self.num_inputs + 1)])
                self._append_results(f"**Fórmula:**\n")
                self._append_results(f"$$Net_{{{h}}} = {net_terms}$$\n\n")
                
                # Reemplazo
                calc_terms = []
                for i in range(1, self.num_inputs + 1):
                    calc_terms.append(f"{inputs[f'x{i}']:.4f} \\cdot {weights_input_hidden[f'h{h}'][f'x{i}']:.4f}")
                calc_str = " + ".join(calc_terms)
                self._append_results(f"**Reemplazo:**\n")
                self._append_results(f"$$Net_{{{h}}} = {calc_str}$$\n\n")
                
                # Resultado
                result = hidden_nets[f'h{h}']
                self._append_results(f"**Resultado:**\n")
                self._append_results(f"$$Net_{{{h}}} = {result:.4f}$$\n\n")
                
                # Separador SALIDA
                self._append_results("--- **SALIDA** ---\n\n")
                
                # Activación
                act_type = self.activation_vars[f'N{h}'].get()
                if act_type == "Lineal":
                    self._append_results(f"**Función de Activación:** Lineal\n")
                    self._append_results(f"**Fórmula:**\n")
                    self._append_results(f"$$O_{{{h}}} = Net_{{{h}}}$$\n\n")
                    self._append_results(f"**Reemplazo:**\n")
                    self._append_results(f"$$O_{{{h}}} = {result:.4f}$$\n\n")
                    self._append_results(f"**Resultado:**\n")
                    self._append_results(f"$$O_{{{h}}} = {result:.4f}$$\n\n")
                else:
                    self._append_results(f"**Función de Activación:** Sigmoidal\n")
                    self._append_results(f"**Fórmula:**\n")
                    self._append_results(f"$$O_{{{h}}} = \\frac{{1}}{{1 + e^{{-Net_{{{h}}}}}}}$$\n\n")
                    output_val = hidden_outputs[f'h{h}']
                    self._append_results(f"**Reemplazo:**\n")
                    self._append_results(f"$$O_{{{h}}} = \\frac{{1}}{{1 + e^{{-{result:.4f}}}}}}}$$\n\n")
                    self._append_results(f"**Resultado:**\n")
                    self._append_results(f"$$O_{{{h}}} = {output_val:.4f}$$\n\n")
            
            self._append_results("### 🚀 Capa de Salida\n\n")
            
            # Mostrar cálculos de capa de salida
            for o in range(1, self.num_outputs + 1):
                self._append_results(f"#### 🎯 Neurona $N_{self.num_hidden+o}$\n\n")
                
                # Separador NET
                self._append_results("--- **NET** ---\n\n")
                
                # Fórmula
                net_terms = " + ".join([f"O_{{{h}}} \\cdot W_{{{self.num_hidden+o}{h}}}" for h in range(1, self.num_hidden + 1)])
                self._append_results(f"**Fórmula:**\n")
                self._append_results(f"$$Net_{{{self.num_hidden+o}}} = {net_terms}$$\n\n")
                
                # Reemplazo
                calc_terms = []
                for h in range(1, self.num_hidden + 1):
                    calc_terms.append(f"{hidden_outputs[f'h{h}']:.4f} \\cdot {weights_hidden_output[f'o{o}'][f'h{h}']:.4f}")
                calc_str = " + ".join(calc_terms)
                self._append_results(f"**Reemplazo:**\n")
                self._append_results(f"$$Net_{{{self.num_hidden+o}}} = {calc_str}$$\n\n")
                
                # Resultado
                result = output_nets[f'o{o}']
                self._append_results(f"**Resultado:**\n")
                self._append_results(f"$$Net_{{{self.num_hidden+o}}} = {result:.4f}$$\n\n")
                
                # Separador SALIDA
                self._append_results("--- **SALIDA** ---\n\n")
                
                # Activación
                act_type = self.activation_vars[f'N{self.num_hidden+o}'].get()
                if act_type == "Lineal":
                    self._append_results(f"**Función de Activación:** Lineal\n")
                    self._append_results(f"**Fórmula:**\n")
                    self._append_results(f"$$O_{{{self.num_hidden+o}}} = Net_{{{self.num_hidden+o}}}$$\n\n")
                    self._append_results(f"**Reemplazo:**\n")
                    self._append_results(f"$$O_{{{self.num_hidden+o}}} = {result:.4f}$$\n\n")
                    self._append_results(f"**Resultado:**\n")
                    self._append_results(f"$$O_{{{self.num_hidden+o}}} = {result:.4f}$$\n\n")
                else:
                    self._append_results(f"**Función de Activación:** Sigmoidal\n")
                    self._append_results(f"**Fórmula:**\n")
                    self._append_results(f"$$O_{{{self.num_hidden+o}}} = \\frac{{1}}{{1 + e^{{-Net_{{{self.num_hidden+o}}}}}}}$$\n\n")
                    output_val = outputs[f'o{o}']
                    self._append_results(f"**Reemplazo:**\n")
                    self._append_results(f"$$O_{{{self.num_hidden+o}}} = \\frac{{1}}{{1 + e^{{-{result:.4f}}}}}}}$$\n\n")
                    self._append_results(f"**Resultado:**\n")
                    self._append_results(f"$$O_{{{self.num_hidden+o}}} = {output_val:.4f}$$\n\n")
            
            # Tabla resumen
            self._append_results("| Neurona | Entrada Neta ($Net_i$) | Salida ($O_i$) |\n")
            self._append_results("|:---|:---|:---|\n")
            for h in range(1, self.num_hidden + 1):
                self._append_results(f"| $N_{h}$ | ${hidden_nets[f'h{h}']}$ | ${hidden_outputs[f'h{h}']:.4f}$ |\n")
            for o in range(1, self.num_outputs + 1):
                self._append_results(f"| $N_{self.num_hidden+o}$ | ${output_nets[f'o{o}']:.4f}$ | ${outputs[f'o{o}']:.4f}$ |\n")
            self._append_results("\n")
            
            # Error del patrón
            self._append_results("## 2. Cálculo del Error del Patrón ($E_p$)\n\n")
            
            self._append_results("--- **ERROR** ---\n\n")
            self._append_results("**Fórmula:**\n")
            error_sum = " + ".join([f"(t_{{{i}}} - O_{{{self.num_hidden+i}}})^{{2}}" for i in range(1, self.num_outputs + 1)])
            self._append_results(f"$$E_{{p}} = \\frac{{1}}{{2}} \\sum_{{k={self.num_hidden+1}}}^{{{self.num_hidden+self.num_outputs}}} (t_{{k}} - O_{{k}})^{{2}}$$\n\n")
            self._append_results(f"$$E_{{p}} = \\frac{{1}}{{2}} [ {error_sum} ]$$\n\n")
            
            self._append_results("**Reemplazo:**\n")
            error_calc = []
            for o in range(1, self.num_outputs + 1):
                error_calc.append(f"({targets[f't{o}']} - {outputs[f'o{o}']:.4f})^{{2}}")
            error_calc_str = " + ".join(error_calc)
            self._append_results(f"$$E_{{p}} = \\frac{{1}}{{2}} [ {error_calc_str} ]$$\n\n")
            
            self._append_results("**Cálculo:**\n")
            error_vals = []
            for o in range(1, self.num_outputs + 1):
                error_vals.append(f"{error_terms[o-1]:.4f}")
            error_vals_str = " + ".join(error_vals)
            self._append_results(f"$$E_{{p}} = \\frac{{1}}{{2}} [ {error_vals_str} ]$$\n\n")
            
            self._append_results("**Resultado:**\n")
            self._append_results(f"$$E_{{p}} = \\frac{{1}}{{2}} \\cdot {sum(error_terms):.4f}$$\n\n")
            self._append_results(f"$$E_{{p}} = {error_p:.4f}$$\n\n")
            
            # Guardar valores para backpropagation
            self.last_results = {
                'inputs': inputs,
                'targets': targets,
                'weights_input_hidden': weights_input_hidden,
                'weights_hidden_output': weights_hidden_output,
                'hidden_nets': hidden_nets,
                'hidden_outputs': hidden_outputs,
                'output_nets': output_nets,
                'outputs': outputs,
                'error_p': error_p,
                'error_terms': error_terms
            }
            
        except ValueError as e:
            messagebox.showerror("Error", f"Por favor ingrese valores numéricos válidos.\n{e}")
        except Exception as e:
            import traceback
            messagebox.showerror("Error", f"Error en el cálculo: {e}\n\n{traceback.format_exc()}")
    
    def calculate_backprop(self):
        """Calcula backpropagation y actualización de pesos."""
        if not hasattr(self, 'last_results'):
            messagebox.showwarning("Advertencia", "Primero debe calcular Forward Propagation.")
            return
        
        try:
            r = self.last_results
            c = float(self.c_var.get())
            
            # Calcular deltas de capa de salida
            output_deltas = {}
            for o in range(1, self.num_outputs + 1):
                t = r['targets'][f't{o}']
                output = r['outputs'][f'o{o}']
                delta = (t - output) * output * (1 - output)
                output_deltas[f'o{o}'] = delta
            
            # Calcular deltas de capa oculta
            hidden_deltas = {}
            for h in range(1, self.num_hidden + 1):
                delta = 0.0
                for o in range(1, self.num_outputs + 1):
                    delta += output_deltas[f'o{o}'] * r['weights_hidden_output'][f'o{o}'][f'h{h}']
                hidden_deltas[f'h{h}'] = delta
            
            # Actualizar pesos oculta -> salida
            new_weights_hidden_output = {}
            for o in range(1, self.num_outputs + 1):
                new_weights_hidden_output[f'o{o}'] = {}
                for h in range(1, self.num_hidden + 1):
                    old_weight = r['weights_hidden_output'][f'o{o}'][f'h{h}']
                    delta_w = c * output_deltas[f'o{o}'] * r['hidden_outputs'][f'h{h}']
                    new_weight = old_weight + delta_w
                    new_weights_hidden_output[f'o{o}'][f'h{h}'] = new_weight
            
            # Actualizar pesos entrada -> oculta
            new_weights_input_hidden = {}
            for h in range(1, self.num_hidden + 1):
                new_weights_input_hidden[f'h{h}'] = {}
                for i in range(1, self.num_inputs + 1):
                    old_weight = r['weights_input_hidden'][f'h{h}'][f'x{i}']
                    delta_w = c * hidden_deltas[f'h{h}'] * r['inputs'][f'x{i}']
                    new_weight = old_weight + delta_w
                    new_weights_input_hidden[f'h{h}'][f'x{i}'] = new_weight
            
            # Mostrar resultados
            self._append_results("\n" + "="*70 + "\n")
            self._append_results("ACTUALIZACIÓN DE PESOS (BACKPROPAGATION)\n")
            self._append_results("="*70 + "\n\n")
            
            self._append_results("## 3. Actualización de Pesos (Backpropagation)\n\n")
            self._append_results("### 🎯 3.1. Cálculo del Factor $\\delta$ de la Capa de Salida\n\n")
            self._append_results("--- **DELTAS SALIDA** ---\n\n")
            self._append_results("La función de activación es **Sigmoidal**.\n\n")
            self._append_results("$$\\delta_{k} = (t_{k} - O_{k}) \\cdot O_{k} \\cdot (1 - O_{k})$$\n\n")
            
            for o in range(1, self.num_outputs + 1):
                self._append_results(f"#### $\\delta_{{{self.num_hidden+o}}}$\n\n")
                t = r['targets'][f't{o}']
                output = r['outputs'][f'o{o}']
                delta = output_deltas[f'o{o}']
                
                self._append_results("**Fórmula:**\n")
                self._append_results(f"$$\\delta_{{{self.num_hidden+o}}} = (t_{{{self.num_hidden+o}}} - O_{{{self.num_hidden+o}}}) \\cdot O_{{{self.num_hidden+o}}} \\cdot (1 - O_{{{self.num_hidden+o}}})$$\n\n")
                
                self._append_results("**Reemplazo:**\n")
                self._append_results(f"$$\\delta_{{{self.num_hidden+o}}} = ({t} - {output:.4f}) \\cdot {output:.4f} \\cdot (1 - {output:.4f})$$\n\n")
                
                self._append_results("**Resultado:**\n")
                self._append_results(f"$$\\delta_{{{self.num_hidden+o}}} = {delta:.4f}$$\n\n")
            
            # Actualización pesos oculta -> salida
            self._append_results("### 🎯 3.2. Actualización de Pesos de la Capa Oculta a la Salida ($W_{kj}$)\n\n")
            self._append_results("--- **ACTUALIZACIÓN PESOS** ---\n\n")
            self._append_results("**Fórmula de Actualización:**\n\n")
            self._append_results("$$\\Delta W_{kj} = c \\cdot \\delta_{k} \\cdot O_{j}$$\n\n")
            self._append_results("$$W_{kj}^{nuevo} = W_{kj}^{viejo} + \\Delta W_{kj}$$\n\n")
            
            self._append_results("| Peso | $\\Delta W_{kj} = c \\cdot \\delta_k \\cdot O_j$ | $\\Delta W_{kj}$ | $W_{kj}^{viejo}$ | $W_{kj}^{nuevo}$ |\n")
            self._append_results("|:---|:---|:---|:---|:---|\n")
            
            for o in range(1, self.num_outputs + 1):
                for h in range(1, self.num_hidden + 1):
                    old_w = r['weights_hidden_output'][f'o{o}'][f'h{h}']
                    delta_w = c * output_deltas[f'o{o}'] * r['hidden_outputs'][f'h{h}']
                    new_w = new_weights_hidden_output[f'o{o}'][f'h{h}']
                    self._append_results(f"| $\\mathbf{{W_{{{self.num_hidden+o}{h}}}}}$ | ${c} \\cdot {output_deltas[f'o{o}']:.4f} \\cdot ({r['hidden_outputs'][f'h{h}']:.4f})$ | ${delta_w:.4f}$ | ${old_w}$ | ${new_w:.4f}$ |\n")
            self._append_results("\n")
            
            # Deltas capa oculta
            self._append_results("### 🎯 3.3. Cálculo del Factor $\\delta$ de la Capa Oculta\n\n")
            self._append_results("La función de activación es **Lineal**, por lo que su derivada es $f'(Net_i) = 1$.\n\n")
            self._append_results(f"$$\\delta_{{j}} = \\sum_{{k={self.num_hidden+1}}}^{{{self.num_hidden+self.num_outputs}}} \\delta_{{k}} W_{{kj}}$$\n\n")
            
            for h in range(1, self.num_hidden + 1):
                self._append_results(f"#### $\\delta_{{{h}}}$\n\n")
                delta = hidden_deltas[f'h{h}']
                
                self._append_results("**Fórmula:**\n")
                delta_calc_parts = []
                for o in range(1, self.num_outputs + 1):
                    k_val = self.num_hidden + o
                    delta_calc_parts.append(f"\\delta_{{{k_val}}} \\cdot W_{{{k_val}{h}}}")
                delta_calc = " + ".join(delta_calc_parts)
                self._append_results(f"$$\\delta_{{{h}}} = {delta_calc}$$\n\n")
                
                self._append_results("**Reemplazo:**\n")
                delta_calc_vals = " + ".join([f"{output_deltas[f'o{o}']:.4f} \\cdot {r['weights_hidden_output'][f'o{o}'][f'h{h}']:.4f}" for o in range(1, self.num_outputs + 1)])
                self._append_results(f"$$\\delta_{{{h}}} = {delta_calc_vals}$$\n\n")
                
                self._append_results("**Resultado:**\n")
                self._append_results(f"$$\\delta_{{{h}}} = {delta:.4f}$$\n\n")
            
            # Actualización pesos entrada -> oculta
            self._append_results("### 🎯 3.4. Actualización de Pesos de la Entrada a la Oculta ($W_{ji}$)\n\n")
            self._append_results("**Fórmula de Actualización:**\n\n")
            self._append_results("$$\\Delta W_{ji} = c \\cdot \\delta_{j} \\cdot x_{i}$$\n\n")
            self._append_results("$$W_{ji}^{nuevo} = W_{ji}^{viejo} + \\Delta W_{ji}$$\n\n")
            
            self._append_results("| Peso | $\\Delta W_{ji} = c \\cdot \\delta_j \\cdot x_i$ | $\\Delta W_{ji}$ | $W_{ji}^{viejo}$ | $W_{ji}^{nuevo}$ |\n")
            self._append_results("|:---|:---|:---|:---|:---|\n")
            
            for h in range(1, self.num_hidden + 1):
                for i in range(1, self.num_inputs + 1):
                    old_w = r['weights_input_hidden'][f'h{h}'][f'x{i}']
                    delta_w = c * hidden_deltas[f'h{h}'] * r['inputs'][f'x{i}']
                    new_w = new_weights_input_hidden[f'h{h}'][f'x{i}']
                    self._append_results(f"| $\\mathbf{{W_{{{h}{i}}}}}$ | ${c} \\cdot ({hidden_deltas[f'h{h}']:.4f}) \\cdot {r['inputs'][f'x{i}']}$ | ${delta_w:.4f}$ | ${old_w}$ | ${new_w:.4f}$ |\n")
            self._append_results("\n")
            
            # Resumen
            self._append_results("## 📋 Resumen de Pesos Actualizados\n\n")
            self._append_results("### 💡 Pesos de Entrada a la Capa Oculta ($W_{ji}$)\n\n")
            self._append_results("| Peso | Valor Actualizado |\n")
            self._append_results("|:---|:---|\n")
            for h in range(1, self.num_hidden + 1):
                for i in range(1, self.num_inputs + 1):
                    new_w = new_weights_input_hidden[f'h{h}'][f'x{i}']
                    self._append_results(f"| $\\mathbf{{W_{{{h}{i}}}}}$ | ${new_w:.4f}$ |\n")
            self._append_results("\n")
            
            self._append_results("### 💡 Pesos de la Capa Oculta a la Salida ($W_{kj}$)\n\n")
            self._append_results("| Peso | Valor Actualizado |\n")
            self._append_results("|:---|:---|\n")
            for o in range(1, self.num_outputs + 1):
                for h in range(1, self.num_hidden + 1):
                    new_w = new_weights_hidden_output[f'o{o}'][f'h{h}']
                    self._append_results(f"| $\\mathbf{{W_{{{self.num_hidden+o}{h}}}}}$ | ${new_w:.4f}$ |\n")
            self._append_results("\n")
            
            # Tabla resumen simple de todos los pesos (para fácil transcripción)
            self._append_results("--- **TABLA RESUMEN FINAL DE PESOS** ---\n\n")
            self._append_results("| Tipo | Peso | Valor Final |\n")
            self._append_results("|:---|:---|:---|\n")
            for h in range(1, self.num_hidden + 1):
                for i in range(1, self.num_inputs + 1):
                    new_w = new_weights_input_hidden[f'h{h}'][f'x{i}']
                    self._append_results(f"| Entrada→Oculta | $W_{{{h}{i}}}$ | ${new_w:.4f}$ |\n")
            for o in range(1, self.num_outputs + 1):
                for h in range(1, self.num_hidden + 1):
                    new_w = new_weights_hidden_output[f'o{o}'][f'h{h}']
                    self._append_results(f"| Oculta→Salida | $W_{{{self.num_hidden+o}{h}}}$ | ${new_w:.4f}$ |\n")
            self._append_results("\n")
            
        except Exception as e:
            import traceback
            messagebox.showerror("Error", f"Error en backpropagation: {e}\n\n{traceback.format_exc()}")
    
    def calculate_all(self):
        """Calcula forward y backpropagation completos."""
        self.calculate_forward()
        if hasattr(self, 'last_results'):
            self.calculate_backprop()
    
    def update_font_size(self):
        """Actualiza el tamaño de fuente del área de resultados."""
        font_size = self.font_size_var.get()
        self.results_text.config(font=('Courier', font_size))
    
    def _append_results(self, text):
        """Agrega texto a los resultados, formateando fórmulas matemáticas."""
        formatted_text = format_math_text(text)
        self.results_text.insert(tk.END, formatted_text)
        self.results_text.see(tk.END)
    
    def copy_results(self):
        """Copia los resultados al portapapeles y los guarda en el menú principal."""
        try:
            content = self.results_text.get("1.0", tk.END)
            self.window.clipboard_clear()
            self.window.clipboard_append(content)
            
            # Guardar en el menú principal si está disponible
            try:
                # Buscar la instancia del menú principal a través del master
                if hasattr(self.master, 'last_result'):
                    self.master.last_result = content
                # También intentar buscar en la jerarquía de ventanas
                current = self.window
                while current:
                    if hasattr(current, 'last_result'):
                        current.last_result = content
                        break
                    current = current.master if hasattr(current, 'master') else None
            except:
                pass
            
            messagebox.showinfo("Copiado", "Resultados copiados al portapapeles.")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo copiar: {e}")
    
    def clear_results(self):
        """Limpia los resultados."""
        self.results_text.delete("1.0", tk.END)


def open_mlp_exercise_view(master):
    """Helper para abrir la vista desde el menú principal."""
    view = MLPExerciseView(master)
    # Guardar referencia del master para integración con menú principal
    view.master = master
    return view


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    MLPExerciseView(root)
    root.mainloop()
