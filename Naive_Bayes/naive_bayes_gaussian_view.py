"""
Vista de Naive Bayes con Distribuciones Gaussianas
Permite resolver ejercicios de clasificación usando Naive Bayes con atributos continuos.
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog, simpledialog
import math
import json
import uuid
from Common.math_formatter import format_math_text
from Common.example_data import add_example
from Common.example_selector import ExampleSelectorDialog
from Common.theory_dialog import open_theory_dialog


class NaiveBayesGaussianView:
    """Vista para Naive Bayes con distribuciones Gaussianas."""
    
    def __init__(self, master):
        self.master = master
        self.window = tk.Toplevel(master)
        self.window.title("Naive Bayes - Distribuciones Gaussianas")
        from Common.window_utils import maximize_window, set_discreet_icon
        maximize_window(self.window)
        set_discreet_icon(self.window)
        self.window.minsize(1400, 800)
        
        # Datos del ejercicio
        self.classes = []  # Lista de nombres de clases
        self.attributes = []  # Lista de nombres de atributos
        self.class_counts = {}  # {class_name: count}
        self.gaussian_params = {}  # {class_name: {attribute: {'mu': float, 'sigma': float}}}
        self.instances = []  # Lista de instancias a clasificar
        
        self._setup_ui()
    
    def _setup_ui(self):
        """Configura la interfaz de usuario."""
        # Frame principal con paned window
        main_paned = ttk.PanedWindow(self.window, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Panel izquierdo: Configuración
        left_panel = ttk.Frame(main_paned)
        main_paned.add(left_panel, weight=1)
        self._setup_left_panel(left_panel)
        
        # Panel derecho: Resultados
        right_panel = ttk.Frame(main_paned)
        main_paned.add(right_panel, weight=2)
        self._setup_right_panel(right_panel)
    
    def _setup_left_panel(self, parent):
        """Panel izquierdo: Configuración de clases, atributos y parámetros."""
        # Frame con scroll
        scroll_frame = ttk.Frame(parent)
        scroll_frame.pack(fill=tk.BOTH, expand=True)
        
        canvas = tk.Canvas(scroll_frame, bg='white', highlightthickness=0)
        scrollbar = ttk.Scrollbar(scroll_frame, orient="vertical", command=canvas.yview)
        scrollable = ttk.Frame(canvas)
        
        def configure_scroll_region(event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))
        
        scrollable.bind("<Configure>", configure_scroll_region)
        
        canvas.create_window((0, 0), window=scrollable, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        def on_canvas_configure(event):
            canvas_width = event.width
            items = canvas.find_all()
            if items:
                canvas.itemconfig(items[0], width=canvas_width)
        
        canvas.bind('<Configure>', on_canvas_configure)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Guardar referencia
        self.left_canvas = canvas
        self.left_scrollable = scrollable
        
        # Sección: Clases
        classes_frame = ttk.LabelFrame(scrollable, text="Clases", padding=10)
        classes_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Label(classes_frame, text="Número de clases:").pack(anchor=tk.W, pady=2)
        self.num_classes_var = tk.StringVar(value="2")
        ttk.Entry(classes_frame, textvariable=self.num_classes_var, width=10).pack(anchor=tk.W, pady=2)
        ttk.Button(classes_frame, text="Configurar Clases", command=self._setup_classes).pack(anchor=tk.W, pady=5)
        
        self.classes_container = ttk.Frame(classes_frame)
        self.classes_container.pack(fill=tk.X, pady=5)
        
        # Sección: Atributos
        attrs_frame = ttk.LabelFrame(scrollable, text="Atributos", padding=10)
        attrs_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Label(attrs_frame, text="Número de atributos:").pack(anchor=tk.W, pady=2)
        self.num_attrs_var = tk.StringVar(value="2")
        ttk.Entry(attrs_frame, textvariable=self.num_attrs_var, width=10).pack(anchor=tk.W, pady=2)
        ttk.Button(attrs_frame, text="Configurar Atributos", command=self._setup_attributes).pack(anchor=tk.W, pady=5)
        
        self.attrs_container = ttk.Frame(attrs_frame)
        self.attrs_container.pack(fill=tk.X, pady=5)
        
        # Sección: Parámetros Gaussianos (NUEVO FORMATO)
        params_frame = ttk.LabelFrame(scrollable, text="Parámetros Gaussianos (μ, σ) - Formato Tabla", padding=10)
        params_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Button(params_frame, text="🔄 Actualizar Tabla de Parámetros", command=self._setup_gaussian_params_table).pack(anchor=tk.W, pady=5)
        
        # Frame con scroll para la tabla
        table_scroll_frame = ttk.Frame(params_frame)
        table_scroll_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Canvas para scroll horizontal y vertical
        table_canvas = tk.Canvas(table_scroll_frame, bg='white', highlightthickness=0)
        table_h_scrollbar = ttk.Scrollbar(table_scroll_frame, orient="horizontal", command=table_canvas.xview)
        table_v_scrollbar = ttk.Scrollbar(table_scroll_frame, orient="vertical", command=table_canvas.yview)
        
        self.params_container = ttk.Frame(table_canvas)
        
        def configure_table_scroll(event=None):
            table_canvas.configure(scrollregion=table_canvas.bbox("all"))
        
        self.params_container.bind("<Configure>", configure_table_scroll)
        
        table_canvas.create_window((0, 0), window=self.params_container, anchor="nw")
        table_canvas.configure(xscrollcommand=table_h_scrollbar.set, yscrollcommand=table_v_scrollbar.set)
        
        table_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        table_v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        table_h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Guardar referencia
        self.table_canvas = table_canvas
        
        # Sección: Instancias
        instances_frame = ttk.LabelFrame(scrollable, text="Instancias a Clasificar", padding=10)
        instances_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Label(instances_frame, text="Número de instancias:").pack(anchor=tk.W, pady=2)
        self.num_instances_var = tk.StringVar(value="1")
        ttk.Entry(instances_frame, textvariable=self.num_instances_var, width=10).pack(anchor=tk.W, pady=2)
        ttk.Button(instances_frame, text="Configurar Instancias", command=self._setup_instances).pack(anchor=tk.W, pady=5)
        
        self.instances_container = ttk.Frame(instances_frame)
        self.instances_container.pack(fill=tk.X, pady=5)
        
        # Botones de acción
        action_frame = ttk.Frame(scrollable)
        action_frame.pack(fill=tk.X, pady=10, padx=5)
        
        ttk.Button(action_frame, text="▶ Calcular", command=self.calculate_all).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="💾 Guardar Configuración", command=self.save_configuration).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="⭐ Guardar como ejemplo", command=self.save_as_example).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="📂 Cargar Configuración", command=self.load_configuration).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="📘 Ejercicios de ejemplo", command=self.open_examples).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="📖 Apuntes / Teoría", command=self.open_theory).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="📋 Copiar Resultados", command=self.copy_results).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="🗑️ Limpiar", command=self.clear_all).pack(fill=tk.X, pady=2)
        
        # Bind mousewheel
        def _on_mousewheel(event):
            try:
                canvas.yview_scroll(int(-1*(event.delta/120)), "units")
            except:
                pass
        canvas.bind("<MouseWheel>", _on_mousewheel)
        scrollable.bind("<MouseWheel>", _on_mousewheel)
    
    def _setup_right_panel(self, parent):
        """Panel derecho: Resultados."""
        results_frame = ttk.LabelFrame(parent, text="Resultados y Cálculos", padding=10)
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
    
    def _setup_classes(self):
        """Configura las clases."""
        try:
            num = int(self.num_classes_var.get())
            if num < 2:
                messagebox.showerror("Error", "Debe haber al menos 2 clases.")
                return
            
            # Limpiar contenedor
            for widget in self.classes_container.winfo_children():
                widget.destroy()
            
            self.classes = []
            self.class_counts = {}
            self.class_vars = {}  # Variables para los nombres
            self.count_vars = {}  # Variables para las cuentas
            
            for i in range(1, num + 1):
                class_name = f"C{i}"
                self.classes.append(class_name)
                
                row = ttk.Frame(self.classes_container)
                row.pack(fill=tk.X, pady=2)
                
                name_var = tk.StringVar(value=class_name)
                count_var = tk.StringVar(value="0")
                
                self.class_vars[class_name] = name_var
                self.count_vars[class_name] = count_var
                
                ttk.Label(row, text=f"Clase {i}:").pack(side=tk.LEFT, padx=2)
                ttk.Entry(row, textvariable=name_var, width=10).pack(side=tk.LEFT, padx=2)
                ttk.Label(row, text="Cuenta:").pack(side=tk.LEFT, padx=2)
                ttk.Entry(row, textvariable=count_var, width=10).pack(side=tk.LEFT, padx=2)
            
            self._update_scroll()
        except ValueError:
            messagebox.showerror("Error", "Ingrese un número válido.")
    
    def _setup_attributes(self):
        """Configura los atributos."""
        try:
            num = int(self.num_attrs_var.get())
            if num < 1:
                messagebox.showerror("Error", "Debe haber al menos 1 atributo.")
                return
            
            # Limpiar contenedor
            for widget in self.attrs_container.winfo_children():
                widget.destroy()
            
            self.attributes = []
            self.attr_vars = {}  # Variables para los nombres
            
            for i in range(1, num + 1):
                attr_name = f"d{i}"
                self.attributes.append(attr_name)
                
                row = ttk.Frame(self.attrs_container)
                row.pack(fill=tk.X, pady=2)
                
                name_var = tk.StringVar(value=attr_name)
                self.attr_vars[attr_name] = name_var
                
                ttk.Label(row, text=f"Atributo {i}:").pack(side=tk.LEFT, padx=2)
                ttk.Entry(row, textvariable=name_var, width=10).pack(side=tk.LEFT, padx=2)
            
            self._update_scroll()
        except ValueError:
            messagebox.showerror("Error", "Ingrese un número válido.")
    
    def _setup_gaussian_params_table(self):
        """Configura la tabla de parámetros Gaussianos en formato horizontal (como CSV)."""
        # Actualizar datos primero para obtener nombres actuales
        self._update_data()
        
        if not self.classes or not self.attributes:
            messagebox.showwarning("Advertencia", "Configure primero las clases y atributos.")
            return
        
        # Limpiar contenedor
        for widget in self.params_container.winfo_children():
            widget.destroy()
        
        # Inicializar estructura usando claves originales (C1, C2, etc. y d1, d2, etc.)
        if not hasattr(self, 'gaussian_vars'):
            self.gaussian_vars = {}
        
        # Crear mapeo de nombres actuales a claves originales
        class_key_map = {}  # {nombre_actual: clave_original}
        for i, class_name in enumerate(self.classes, 1):
            orig_key = f"C{i}"
            class_key_map[class_name] = orig_key
            if orig_key not in self.gaussian_vars:
                self.gaussian_vars[orig_key] = {}
        
        attr_key_map = {}  # {nombre_actual: clave_original}
        for i, attr_name in enumerate(self.attributes, 1):
            orig_key = f"d{i}"
            attr_key_map[attr_name] = orig_key
        
        # Crear tabla en formato horizontal
        table_frame = ttk.Frame(self.params_container)
        table_frame.pack(fill=tk.BOTH, expand=True)
        
        # Fila 1: Encabezado de clases (primera celda vacía, luego nombres de clases)
        header_row1 = ttk.Frame(table_frame)
        header_row1.pack(fill=tk.X, pady=2)
        empty_label = tk.Label(header_row1, text="", width=12, relief=tk.SUNKEN, bg='#e0e0e0')
        empty_label.pack(side=tk.LEFT, padx=1)
        
        for class_name in self.classes:
            class_header = tk.Label(header_row1, text=class_name, width=12, relief=tk.SUNKEN, 
                                   anchor=tk.CENTER, bg='#e0e0e0', font=('Arial', 9, 'bold'))
            class_header.pack(side=tk.LEFT, padx=1)
        
        # Fila 2: Headers μ,σ para cada clase
        header_row2 = ttk.Frame(table_frame)
        header_row2.pack(fill=tk.X, pady=2)
        empty_label2 = tk.Label(header_row2, text="", width=12, relief=tk.SUNKEN, bg='#e0e0e0')
        empty_label2.pack(side=tk.LEFT, padx=1)
        
        for class_name in self.classes:
            mu_sigma_header = ttk.Frame(header_row2)
            mu_sigma_header.pack(side=tk.LEFT, padx=1)
            mu_label = tk.Label(mu_sigma_header, text="μ", width=6, relief=tk.SUNKEN, 
                               anchor=tk.CENTER, bg='#f0f0f0')
            mu_label.pack(side=tk.LEFT)
            sigma_label = tk.Label(mu_sigma_header, text="σ", width=6, relief=tk.SUNKEN, 
                                 anchor=tk.CENTER, bg='#f0f0f0')
            sigma_label.pack(side=tk.LEFT)
        
        # Filas de atributos
        for attr_name in self.attributes:
            row = ttk.Frame(table_frame)
            row.pack(fill=tk.X, pady=2)
            
            # Nombre del atributo (usar nombre actual)
            attr_label_frame = tk.Frame(row, width=12, relief=tk.SUNKEN, bg='#f0f0f0')
            attr_label_frame.pack(side=tk.LEFT, padx=1)
            attr_label = tk.Label(attr_label_frame, text=attr_name, anchor=tk.W, bg='#f0f0f0')
            attr_label.pack(side=tk.LEFT, padx=5)
            
            # Valores μ,σ para cada clase
            for class_name in self.classes:
                # Usar claves originales para gaussian_vars
                orig_class_key = class_key_map[class_name]
                orig_attr_key = attr_key_map[attr_name]
                
                if orig_class_key not in self.gaussian_vars:
                    self.gaussian_vars[orig_class_key] = {}
                
                if orig_attr_key not in self.gaussian_vars[orig_class_key]:
                    self.gaussian_vars[orig_class_key][orig_attr_key] = {
                        'mu': tk.StringVar(value="0.0"),
                        'sigma': tk.StringVar(value="1.0")
                    }
                
                cell = ttk.Frame(row)
                cell.pack(side=tk.LEFT, padx=1)
                
                mu_entry = ttk.Entry(cell, textvariable=self.gaussian_vars[orig_class_key][orig_attr_key]['mu'], width=8)
                mu_entry.pack(side=tk.LEFT, padx=1)
                
                sigma_entry = ttk.Entry(cell, textvariable=self.gaussian_vars[orig_class_key][orig_attr_key]['sigma'], width=8)
                sigma_entry.pack(side=tk.LEFT, padx=1)
        
        # Actualizar scroll del canvas de la tabla
        if hasattr(self, 'table_canvas'):
            self.table_canvas.update_idletasks()
            self.table_canvas.configure(scrollregion=self.table_canvas.bbox("all"))
        
        self._update_scroll()
    
    def _setup_instances(self):
        """Configura las instancias a clasificar."""
        try:
            num = int(self.num_instances_var.get())
            if num < 1:
                messagebox.showerror("Error", "Debe haber al menos 1 instancia.")
                return
            
            if not self.attributes:
                messagebox.showwarning("Advertencia", "Configure primero los atributos.")
                return
            
            # Limpiar contenedor
            for widget in self.instances_container.winfo_children():
                widget.destroy()
            
            self.instances = []
            self.instance_vars = {}  # {instance_idx: {attr: StringVar}}
            
            for i in range(1, num + 1):
                inst_frame = ttk.LabelFrame(self.instances_container, text=f"Instancia In{i}", padding=5)
                inst_frame.pack(fill=tk.X, pady=2)
                
                self.instance_vars[i] = {}
                
                for attr in self.attributes:
                    row = ttk.Frame(inst_frame)
                    row.pack(fill=tk.X, pady=1)
                    
                    var = tk.StringVar(value="0.0")
                    self.instance_vars[i][attr] = var
                    
                    ttk.Label(row, text=f"{attr}:").pack(side=tk.LEFT, padx=2)
                    ttk.Entry(row, textvariable=var, width=10).pack(side=tk.LEFT, padx=2)
            
            self._update_scroll()
        except ValueError:
            messagebox.showerror("Error", "Ingrese un número válido.")
    
    def _update_scroll(self):
        """Actualiza el scroll del panel izquierdo."""
        if hasattr(self, 'left_canvas'):
            self.left_canvas.update_idletasks()
            self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"))
    
    def _gaussian_pdf(self, x, mu, sigma):
        """Calcula la función de densidad de probabilidad Gaussiana."""
        if sigma <= 0:
            return 1e-10
        coefficient = 1.0 / (math.sqrt(2 * math.pi) * sigma)
        exponent = -((x - mu) ** 2) / (2 * sigma ** 2)
        return coefficient * math.exp(exponent)
    
    def _calculate_priors(self):
        """Calcula las probabilidades a priori."""
        priors = {}
        total = sum(self.class_counts.values())
        
        if total == 0:
            # Si no hay cuentas, usar distribución uniforme
            for class_name in self.classes:
                priors[class_name] = 1.0 / len(self.classes)
        else:
            for class_name in self.classes:
                priors[class_name] = self.class_counts[class_name] / total
        
        return priors
    
    def _calculate_classification(self, instance, instance_name):
        """Calcula la clasificación de una instancia."""
        # Obtener datos actualizados
        self._update_data()
        
        if not self.classes or not self.attributes:
            return None
        
        priors = self._calculate_priors()
        
        results = {}
        
        for class_name in self.classes:
            # Calcular P(D | C_k) = producto de P(d_i | C_k)
            likelihood = 1.0
            conditional_probs = {}
            
            for attr in self.attributes:
                mu = self.gaussian_params[class_name][attr]['mu']
                sigma = self.gaussian_params[class_name][attr]['sigma']
                value = instance[attr]
                
                cond_prob = self._gaussian_pdf(value, mu, sigma)
                conditional_probs[attr] = cond_prob
                likelihood *= cond_prob
            
            # Calcular P*(C_k) = P(C_k) * P(D | C_k)
            posterior = priors[class_name] * likelihood
            
            results[class_name] = {
                'prior': priors[class_name],
                'conditional_probs': conditional_probs,
                'likelihood': likelihood,
                'posterior': posterior
            }
        
        # Encontrar la clase con mayor probabilidad a posteriori
        predicted_class = max(results.keys(), key=lambda k: results[k]['posterior'])
        
        return {
            'instance': instance,
            'instance_name': instance_name,
            'results': results,
            'predicted_class': predicted_class
        }
    
    def _update_data(self):
        """Actualiza los datos desde la UI."""
        # Actualizar nombres de clases y cuentas
        new_classes = []
        new_class_counts = {}
        
        # Obtener clases actuales desde las variables
        if hasattr(self, 'class_vars'):
            for i in range(1, len(self.classes) + 1):
                orig_key = f"C{i}"
                if orig_key in self.class_vars:
                    new_name = self.class_vars[orig_key].get().strip()
                    if not new_name:
                        new_name = f"C{i}"
                    new_classes.append(new_name)
                    
                    try:
                        count = float(self.count_vars[orig_key].get())
                        new_class_counts[new_name] = count
                    except:
                        new_class_counts[new_name] = 0.0
                else:
                    # Si no existe la variable, usar el nombre original
                    if i <= len(self.classes):
                        class_name = self.classes[i-1]
                        new_classes.append(class_name)
                        new_class_counts[class_name] = self.class_counts.get(class_name, 0.0)
        else:
            # Si no hay variables, mantener las clases actuales
            new_classes = self.classes[:]
            new_class_counts = self.class_counts.copy()
        
        self.classes = new_classes
        self.class_counts = new_class_counts
        
        # Actualizar nombres de atributos
        new_attributes = []
        if hasattr(self, 'attr_vars'):
            for i in range(1, len(self.attributes) + 1):
                orig_key = f"d{i}"
                if orig_key in self.attr_vars:
                    new_name = self.attr_vars[orig_key].get().strip()
                    if not new_name:
                        new_name = f"d{i}"
                    new_attributes.append(new_name)
                else:
                    # Si no existe la variable, usar el nombre original
                    if i <= len(self.attributes):
                        attr_name = self.attributes[i-1]
                        new_attributes.append(attr_name)
        else:
            # Si no hay variables, mantener los atributos actuales
            new_attributes = self.attributes[:]
        
        self.attributes = new_attributes
        
        # Actualizar parámetros Gaussianos
        if hasattr(self, 'gaussian_vars'):
            self.gaussian_params = {}
            
            # Crear mapeo de índices a nombres actuales
            for i, class_name in enumerate(self.classes, 1):
                self.gaussian_params[class_name] = {}
                orig_class_key = f"C{i}"
                
                for j, attr_name in enumerate(self.attributes, 1):
                    orig_attr_key = f"d{j}"
                    
                    # Obtener valores desde gaussian_vars usando claves originales
                    if orig_class_key in self.gaussian_vars and orig_attr_key in self.gaussian_vars[orig_class_key]:
                        try:
                            mu = float(self.gaussian_vars[orig_class_key][orig_attr_key]['mu'].get())
                            sigma = float(self.gaussian_vars[orig_class_key][orig_attr_key]['sigma'].get())
                        except:
                            mu = 0.0
                            sigma = 1.0
                    else:
                        mu = 0.0
                        sigma = 1.0
                    
                    # Guardar usando nombres actuales
                    self.gaussian_params[class_name][attr_name] = {'mu': mu, 'sigma': sigma}
    
    def calculate_all(self):
        """Calcula la clasificación de todas las instancias."""
        self.results_text.delete("1.0", tk.END)
        
        try:
            self._update_data()
            
            if not self.classes or not self.attributes:
                messagebox.showwarning("Advertencia", "Configure clases y atributos primero.")
                return
            
            if not hasattr(self, 'instance_vars') or not self.instance_vars:
                messagebox.showwarning("Advertencia", "Configure instancias a clasificar primero.")
                return
            
            # Obtener instancias
            instances_to_classify = []
            for i in sorted(self.instance_vars.keys()):
                instance = {}
                valid = True
                for attr in self.attributes:
                    try:
                        value = float(self.instance_vars[i][attr].get())
                        instance[attr] = value
                    except:
                        valid = False
                        break
                
                if valid:
                    instances_to_classify.append((f"In{i}", instance))
            
            if not instances_to_classify:
                messagebox.showwarning("Advertencia", "Ingrese valores válidos para las instancias.")
                return
            
            # Calcular priors
            priors = self._calculate_priors()
            total_samples = sum(self.class_counts.values())
            
            # Mostrar información inicial
            self._append_results("="*70 + "\n")
            self._append_results("NAIVE BAYES - DISTRIBUCIONES GAUSSIANAS\n")
            self._append_results("="*70 + "\n\n")
            
            # Mostrar configuración
            self._append_results("=== CONFIGURACIÓN ===\n\n")
            self._append_results(f"Clases: {', '.join(self.classes)}\n")
            self._append_results(f"Atributos: {', '.join(self.attributes)}\n")
            
            # Mostrar probabilidades a priori
            for class_name in self.classes:
                prior = priors[class_name]
                self._append_results(f"P({class_name}) = {prior:.6f}\n")
            
            self._append_results("\n" + "="*70 + "\n\n")
            
            # Clasificar cada instancia
            for instance_name, instance in instances_to_classify:
                result = self._calculate_classification(instance, instance_name)
                if result:
                    self._display_classification(result, priors)
            
        except Exception as e:
            import traceback
            messagebox.showerror("Error", f"Error en el cálculo: {e}\n\n{traceback.format_exc()}")
    
    def _display_classification(self, result, priors):
        """Muestra los resultados de clasificación de una instancia."""
        instance = result['instance']
        instance_name = result['instance_name']
        results = result['results']
        predicted_class = result['predicted_class']
        
        # Mostrar valores de la instancia
        instance_str = ", ".join([f"{attr}={instance[attr]}" for attr in self.attributes])
        self._append_results(f"=== CLASIFICACIÓN DE {instance_name} ({instance_str}) ===\n\n")
        
        # Para cada clase, mostrar los cálculos paso a paso
        for class_name in self.classes:
            self._append_results(f"--- CLASE {class_name} ---\n")
            
            class_result = results[class_name]
            
            # Paso 1: Prior
            self._append_results(f"Paso 1: P({class_name}) = {class_result['prior']:.6f}\n\n")
            
            # Paso 2: Probabilidades condicionales
            self._append_results("Paso 2: Probabilidades Condicionales\n")
            conditional_probs_full = {}  # Guardar valores completos para usar después
            for attr in self.attributes:
                value = instance[attr]
                mu = self.gaussian_params[class_name][attr]['mu']
                sigma = self.gaussian_params[class_name][attr]['sigma']
                cond_prob = class_result['conditional_probs'][attr]
                conditional_probs_full[attr] = cond_prob  # Guardar valor completo
                
                coefficient = 1.0 / (math.sqrt(2 * math.pi) * sigma)
                exponent_val = -((value - mu) ** 2) / (2 * sigma ** 2)
                exp_result = math.exp(exponent_val)
                
                # Mostrar valor redondeado para visualización
                cond_prob_display = round(cond_prob, 6)
                coefficient_display = round(coefficient, 6)
                exp_result_display = round(exp_result, 6)
                
                # Si el valor redondeado es 0, mostrar en notación científica (formato x 10^n)
                if cond_prob_display == 0.0 and cond_prob != 0.0:
                    # Convertir a formato "3.43 x 10^-8"
                    mantissa, exponent = f"{cond_prob:.2e}".split('e')
                    exp_num = int(exponent)
                    cond_prob_str = f"{float(mantissa):.2f} x 10^{exp_num}"
                else:
                    cond_prob_str = f"{cond_prob_display:.6f}"
                
                if exp_result_display == 0.0 and exp_result != 0.0:
                    # Convertir a formato "3.43 x 10^-8"
                    mantissa, exponent = f"{exp_result:.2e}".split('e')
                    exp_num = int(exponent)
                    exp_result_str = f"{float(mantissa):.2f} x 10^{exp_num}"
                else:
                    exp_result_str = f"{exp_result_display:.6f}"
                
                self._append_results(f"  P({attr}={value:.1f} | {class_name}) = {cond_prob_str}\n")
                self._append_results(f"    Formula: P({attr}={value:.1f} | {class_name}) = (1 / (sqrt(2pi) * {sigma:.4f})) * exp(-(({value:.4f} - {mu:.4f})^2 / (2 * {sigma:.4f}^2)))\n")
                self._append_results(f"    Calculo: {coefficient_display:.6f} * {exp_result_str}\n")
            
            self._append_results("\n")
            
            # Paso 3: Verosimilitud
            self._append_results(f"Paso 3: Verosimilitud P(D | {class_name})\n")
            # Calcular likelihood usando valores completos (sin redondear)
            likelihood_calc = 1.0
            for attr in self.attributes:
                likelihood_calc *= conditional_probs_full[attr]
            
            # Mostrar reemplazo con valores redondeados a 6 decimales, o notación científica si es 0
            cond_vals_str_parts = []
            for attr in self.attributes:
                val = conditional_probs_full[attr]
                val_rounded = round(val, 6)
                if val_rounded == 0.0 and val != 0.0:
                    # Convertir a formato "3.43 x 10^-8"
                    mantissa, exponent = f"{val:.2e}".split('e')
                    exp_num = int(exponent)
                    cond_vals_str_parts.append(f"{float(mantissa):.2f} x 10^{exp_num}")
                else:
                    cond_vals_str_parts.append(f"{val_rounded:.6f}")
            
            cond_vals_str = " * ".join(cond_vals_str_parts)
            attr_formula_str = " * ".join([f"P({attr}|{class_name})" for attr in self.attributes])
            self._append_results(f"  Formula: P(D | {class_name}) = {attr_formula_str}\n")
            self._append_results(f"  Reemplazo: {cond_vals_str}\n")
            self._append_results(f"  Resultado: {likelihood_calc:.6e}\n\n")
            
            # Paso 4: Probabilidad a posteriori
            self._append_results(f"Paso 4: Probabilidad a Posteriori P*({class_name})\n")
            prior = class_result['prior']
            
            # Calcular posterior usando valores completos (likelihood_calc ya usa valores completos)
            posterior_calc = prior * likelihood_calc
            
            # Redondear likelihood para visualización en reemplazo, usar notación científica si es 0
            likelihood_rounded = round(likelihood_calc, 6)
            if likelihood_rounded == 0.0 and likelihood_calc != 0.0:
                # Convertir a formato "3.43 x 10^-8"
                mantissa, exponent = f"{likelihood_calc:.2e}".split('e')
                exp_num = int(exponent)
                likelihood_display_str = f"{float(mantissa):.2f} x 10^{exp_num}"
            else:
                likelihood_display_str = f"{likelihood_rounded:.6f}"
            
            self._append_results(f"  Formula: P*({class_name}) = P({class_name}) * P(D | {class_name})\n")
            self._append_results(f"  Reemplazo: {prior:.6f} * {likelihood_display_str}\n")
            self._append_results(f"  Resultado: {posterior_calc:.6e}\n\n")
            
            # Actualizar resultados con valores calculados usando valores completos
            class_result['likelihood'] = likelihood_calc
            class_result['posterior'] = posterior_calc
        
        # Sección CSV para fácil copia
        # Recalcular likelihoods y posteriors usando valores completos para CSV
        self._append_results(f"--- RESULTADO {instance_name} (FÁCIL COPIA CSV) ---\n")
        self._append_results("# Instancia, Clase, P_Posteriori, P_Prior, P_Likelihood\n")
        for class_name in self.classes:
            class_result = results[class_name]
            # Calcular likelihood completo
            likelihood_full = 1.0
            for attr in self.attributes:
                likelihood_full *= class_result['conditional_probs'][attr]
            # Calcular posterior completo
            posterior_full = class_result['prior'] * likelihood_full
            self._append_results(f"{instance_name}, {class_name}, {posterior_full:.6e}, {class_result['prior']:.6f}, {likelihood_full:.6e}\n")
        
        self._append_results("\n")
        
        # Decisión final
        self._append_results("--- DECISIÓN FINAL ---\n")
        self._append_results(f"Clase asignada: {predicted_class}\n")
        self._append_results(f"Razón: P*({predicted_class}) es la mayor probabilidad a posteriori.\n")
    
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
        except Exception as e:
            pass
    
    def clear_all(self):
        """Limpia todos los datos."""
        self.results_text.delete("1.0", tk.END)
        # Opcional: limpiar también los campos de entrada
        # Por ahora solo limpiamos resultados
    
    def save_configuration(self):
        """Guarda la configuración actual en un archivo JSON."""
        try:
            self._update_data()
            
            if not self.classes or not self.attributes:
                messagebox.showwarning("Advertencia", "No hay configuración para guardar. Configure clases y atributos primero.")
                return
            
            filename = filedialog.asksaveasfilename(
                defaultextension=".json",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
                parent=self.window
            )
            
            if filename:
                config = {
                    'classes': self.classes,
                    'class_counts': self.class_counts,
                    'attributes': self.attributes,
                    'gaussian_params': self.gaussian_params,
                    'instances': []
                }
                
                # Guardar instancias si existen
                if hasattr(self, 'instance_vars') and self.instance_vars:
                    for i in sorted(self.instance_vars.keys()):
                        instance = {}
                        valid = True
                        for attr in self.attributes:
                            try:
                                value = float(self.instance_vars[i][attr].get())
                                instance[attr] = value
                            except:
                                valid = False
                                break
                        if valid:
                            config['instances'].append({
                                'name': f"In{i}",
                                'values': instance
                            })
                
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(config, f, indent=2, ensure_ascii=False)
                
                messagebox.showinfo("Éxito", f"Configuración guardada en:\n{filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Error al guardar configuración:\n{e}")

    def save_as_example(self):
        """Guarda la configuración actual como un ejemplo reutilizable."""
        try:
            config = self._collect_configuration_dict()
        except ValueError as exc:
            messagebox.showwarning("Advertencia", str(exc))
            return

        title = simpledialog.askstring("Título del ejemplo", "Ingrese un título para el ejemplo:", parent=self.window)
        if not title:
            return

        description = simpledialog.askstring(
            "Descripción (opcional)",
            "Agregue una breve descripción del escenario:",
            parent=self.window
        )

        example = {
            "key": f"user_nbg_{uuid.uuid4().hex[:8]}",
            "title": title,
            "description": description or "Ejemplo guardado desde Naive Bayes Gaussianas.",
            "data": config,
        }

        try:
            add_example("naive_bayes_gaussian", example)
            messagebox.showinfo("Ejemplo guardado", "El ejercicio se agregó a los ejemplos disponibles.")
        except Exception as err:
            messagebox.showerror("Error", f"No se pudo guardar el ejemplo:\n{err}")

    def _collect_configuration_dict(self):
        """Construye el diccionario completo que representa la configuración actual."""
        self._update_data()

        if not self.classes or not self.attributes:
            raise ValueError("Configure clases y atributos antes de guardar el ejemplo.")

        if not self.gaussian_params:
            raise ValueError("Configure los parámetros gaussianos primero.")

        if not hasattr(self, 'instance_vars') or not self.instance_vars:
            raise ValueError("Configure al menos una instancia para clasificar.")

        instances = []
        for i in sorted(self.instance_vars.keys()):
            instance_vals = {}
            valid = True
            for attr in self.attributes:
                try:
                    instance_vals[attr] = float(self.instance_vars[i][attr].get())
                except:
                    valid = False
                    break
            if valid:
                instances.append({'name': f"In{i}", 'values': instance_vals})

        if not instances:
            raise ValueError("Ingrese al menos una instancia válida para clasificar.")

        return {
            'classes': self.classes,
            'attributes': self.attributes,
            'class_counts': self.class_counts,
            'gaussian_params': self.gaussian_params,
            'instances': instances,
        }
    
    def _apply_configuration_data(self, config):
        """Aplica una configuración ya cargada en memoria."""
        if 'classes' in config:
            self.classes = config['classes']
            self.num_classes_var.set(str(len(self.classes)))
            self._setup_classes()
            
            if 'class_counts' in config:
                self.class_counts = config['class_counts']
                for i, class_name in enumerate(self.classes, 1):
                    orig_key = f"C{i}"
                    if orig_key in self.class_vars:
                        self.class_vars[orig_key].set(class_name)
                    if orig_key in self.count_vars and class_name in config['class_counts']:
                        self.count_vars[orig_key].set(str(config['class_counts'][class_name]))
        
        if 'attributes' in config:
            self.attributes = config['attributes']
            self.num_attrs_var.set(str(len(self.attributes)))
            self._setup_attributes()
            
            for i, attr_name in enumerate(self.attributes, 1):
                orig_key = f"d{i}"
                if orig_key in self.attr_vars:
                    self.attr_vars[orig_key].set(attr_name)
        
        if 'gaussian_params' in config:
            self._setup_gaussian_params_table()
            for class_name, attrs in config['gaussian_params'].items():
                for attr, params in attrs.items():
                    orig_class_key = None
                    for i, c in enumerate(self.classes, 1):
                        if c == class_name:
                            orig_class_key = f"C{i}"
                            break
                    orig_attr_key = None
                    for i, a in enumerate(self.attributes, 1):
                        if a == attr:
                            orig_attr_key = f"d{i}"
                            break
                    if orig_class_key and orig_attr_key:
                        if orig_class_key in self.gaussian_vars and orig_attr_key in self.gaussian_vars[orig_class_key]:
                            self.gaussian_vars[orig_class_key][orig_attr_key]['mu'].set(str(params.get('mu', 0.0)))
                            self.gaussian_vars[orig_class_key][orig_attr_key]['sigma'].set(str(params.get('sigma', 1.0)))
        
        if 'instances' in config and config['instances']:
            self.num_instances_var.set(str(len(config['instances'])))
            self._setup_instances()
            for idx, inst_data in enumerate(config['instances'], 1):
                if idx in self.instance_vars and 'values' in inst_data:
                    for attr, value in inst_data['values'].items():
                        for orig_attr_key, attr_var in self.attr_vars.items():
                            if attr_var.get().strip() == attr and attr in self.instance_vars[idx]:
                                self.instance_vars[idx][attr].set(str(value))
                                break
        
        self._update_scroll()

    def load_configuration(self):
        """Carga una configuración desde un archivo JSON."""
        try:
            filename = filedialog.askopenfilename(
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
                parent=self.window
            )
            
            if filename:
                with open(filename, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                
                self._apply_configuration_data(config)
                messagebox.showinfo("Éxito", f"Configuración cargada desde:\n{filename}")
                
        except Exception as e:
            import traceback
            messagebox.showerror("Error", f"Error al cargar configuración:\n{e}\n\n{traceback.format_exc()}")

    def open_examples(self):
        """Abre el selector de ejercicios de ejemplo."""
        ExampleSelectorDialog(
            self.window,
            "naive_bayes_gaussian",
            self._apply_configuration_data,
            validator=self._validate_example_data,
        )

    def _validate_example_data(self, data):
        required = ['classes', 'attributes', 'gaussian_params', 'class_counts', 'instances']
        for field in required:
            if field not in data:
                raise ValueError(f"Falta el campo '{field}' en el ejemplo.")
        if not data['classes'] or not data['attributes']:
            raise ValueError("El ejemplo debe incluir al menos 1 clase y 1 atributo.")

    def open_theory(self):
        """Muestra el contenido teórico asociado."""
        open_theory_dialog(self.window, "naive_bayes_gaussian")


def open_naive_bayes_gaussian(master):
    """Helper para abrir la vista desde el menú principal."""
    return NaiveBayesGaussianView(master)


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    NaiveBayesGaussianView(root)
    root.mainloop()

