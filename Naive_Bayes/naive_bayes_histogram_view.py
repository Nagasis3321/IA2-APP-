"""
Vista de Naive Bayes con Histogramas
Permite resolver ejercicios de clasificación usando Naive Bayes con histogramas.
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog, simpledialog
import json
import uuid
from Naive_Bayes.naive_bayes_histogram import NaiveBayesHistogram
from Common.math_formatter import format_math_text
from Common.example_selector import ExampleSelectorDialog
from Common.example_data import add_example
from Common.theory_dialog import open_theory_dialog


class NaiveBayesHistogramView:
    """Vista para Naive Bayes con histogramas."""
    
    def __init__(self, master):
        self.master = master
        self.window = tk.Toplevel(master)
        self.window.title("Naive Bayes - Histogramas")
        from Common.window_utils import maximize_window, set_discreet_icon
        maximize_window(self.window)
        set_discreet_icon(self.window)
        self.window.minsize(1600, 900)
        
        # Datos del ejercicio
        self.classes = []  # Lista de nombres de clases
        self.attributes = []  # Lista de nombres de atributos
        self.class_priors = {}  # {class_name: prior} (probabilidades a priori)
        self.total_samples = 0  # Total de muestras
        self.histogram_data = {}  # {attribute: {class_name: [freq1, freq2, ...], 'ranges': [...]}}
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
        """Panel izquierdo: Configuración de clases, atributos y histogramas."""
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
        
        # Sección: Total de muestras
        samples_frame = ttk.LabelFrame(scrollable, text="Total de Muestras", padding=10)
        samples_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Label(samples_frame, text="Total:").pack(side=tk.LEFT, padx=2)
        self.total_samples_var = tk.StringVar(value="250000")
        ttk.Entry(samples_frame, textvariable=self.total_samples_var, width=15).pack(side=tk.LEFT, padx=2)
        
        # Sección: Clases
        classes_frame = ttk.LabelFrame(scrollable, text="Clases", padding=10)
        classes_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Label(classes_frame, text="Número de clases:").pack(anchor=tk.W, pady=2)
        self.num_classes_var = tk.StringVar(value="3")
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
        
        # Sección: Rangos de Histogramas
        ranges_frame = ttk.LabelFrame(scrollable, text="Rangos de Histogramas", padding=10)
        ranges_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Button(ranges_frame, text="🔄 Configurar Rangos", command=self._setup_ranges).pack(anchor=tk.W, pady=5)
        
        self.ranges_container = ttk.Frame(ranges_frame)
        self.ranges_container.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Sección: Frecuencias del Histograma
        freq_frame = ttk.LabelFrame(scrollable, text="Frecuencias del Histograma", padding=10)
        freq_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Button(freq_frame, text="🔄 Actualizar Tabla de Frecuencias", command=self._setup_frequencies_table).pack(anchor=tk.W, pady=5)
        
        # Frame con scroll para la tabla
        table_scroll_frame = ttk.Frame(freq_frame)
        table_scroll_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Canvas para scroll horizontal y vertical
        table_canvas = tk.Canvas(table_scroll_frame, bg='white', highlightthickness=0)
        table_h_scrollbar = ttk.Scrollbar(table_scroll_frame, orient="horizontal", command=table_canvas.xview)
        table_v_scrollbar = ttk.Scrollbar(table_scroll_frame, orient="vertical", command=table_canvas.yview)
        
        self.freq_container = ttk.Frame(table_canvas)
        
        def configure_table_scroll(event=None):
            table_canvas.configure(scrollregion=table_canvas.bbox("all"))
        
        self.freq_container.bind("<Configure>", configure_table_scroll)
        
        table_canvas.create_window((0, 0), window=self.freq_container, anchor="nw")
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
        ttk.Button(action_frame, text="📂 Cargar Configuración", command=self.load_configuration).pack(fill=tk.X, pady=2)
        ttk.Button(action_frame, text="⭐ Guardar como ejemplo", command=self.save_as_example).pack(fill=tk.X, pady=2)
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
            self.class_priors = {}
            self.class_vars = {}  # Variables para los nombres
            self.prior_vars = {}  # Variables para las probabilidades a priori
            
            for i in range(1, num + 1):
                class_name = f"C{i}"
                self.classes.append(class_name)
                
                row = ttk.Frame(self.classes_container)
                row.pack(fill=tk.X, pady=2)
                
                name_var = tk.StringVar(value=class_name)
                prior_var = tk.StringVar(value="0.0")
                
                self.class_vars[class_name] = name_var
                self.prior_vars[class_name] = prior_var
                
                ttk.Label(row, text=f"Clase {i}:").pack(side=tk.LEFT, padx=2)
                ttk.Entry(row, textvariable=name_var, width=10).pack(side=tk.LEFT, padx=2)
                ttk.Label(row, text="Prior (%):").pack(side=tk.LEFT, padx=2)
                ttk.Entry(row, textvariable=prior_var, width=10).pack(side=tk.LEFT, padx=2)
            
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
    
    def _setup_ranges(self):
        """Configura los rangos para cada atributo."""
        if not self.attributes:
            messagebox.showwarning("Advertencia", "Configure primero los atributos.")
            return
        
        # Limpiar contenedor
        for widget in self.ranges_container.winfo_children():
            widget.destroy()
        
        if not hasattr(self, 'range_vars'):
            self.range_vars = {}  # {attr: {range_idx: {'min': StringVar, 'max': StringVar}}}
        
        for attr in self.attributes:
            attr_frame = ttk.LabelFrame(self.ranges_container, text=f"Rangos de {attr}", padding=5)
            attr_frame.pack(fill=tk.X, pady=5)
            
            if attr not in self.range_vars:
                self.range_vars[attr] = {}
            
            # Botón para agregar rango
            def add_range(attr_name=attr):
                range_idx = len(self.range_vars[attr_name])
                if attr_name not in self.range_vars:
                    self.range_vars[attr_name] = {}
                
                self.range_vars[attr_name][range_idx] = {
                    'min': tk.StringVar(value="-inf" if range_idx == 0 else ""),
                    'max': tk.StringVar(value="")
                }
                self._add_range_row(attr_frame, attr_name, range_idx)
            
            ttk.Button(attr_frame, text="➕ Agregar Rango", command=lambda a=attr: add_range(a)).pack(anchor=tk.W, pady=2)
            
            # Si ya hay rangos cargados, mostrarlos; si no, crear uno inicial
            if self.range_vars[attr]:
                # Ya hay rangos cargados, solo mostrarlos
                for range_idx in sorted(self.range_vars[attr].keys()):
                    self._add_range_row(attr_frame, attr, range_idx)
            else:
                # No hay rangos, crear uno inicial
                add_range(attr)
        
        self._update_scroll()
    
    def _add_range_row(self, parent, attr, range_idx):
        """Agrega una fila de rango."""
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        
        ttk.Label(row, text=f"Rango {range_idx + 1}:").pack(side=tk.LEFT, padx=2)
        ttk.Label(row, text="Min:").pack(side=tk.LEFT, padx=2)
        ttk.Entry(row, textvariable=self.range_vars[attr][range_idx]['min'], width=10).pack(side=tk.LEFT, padx=2)
        ttk.Label(row, text="Max:").pack(side=tk.LEFT, padx=2)
        ttk.Entry(row, textvariable=self.range_vars[attr][range_idx]['max'], width=10).pack(side=tk.LEFT, padx=2)
        
        def remove_range():
            if range_idx in self.range_vars[attr]:
                del self.range_vars[attr][range_idx]
            row.destroy()
        
        ttk.Button(row, text="❌", command=remove_range, width=3).pack(side=tk.LEFT, padx=2)
    
    def _setup_frequencies_table(self):
        """Configura la tabla de frecuencias."""
        # Actualizar datos primero
        self._update_data()
        
        if not self.classes or not self.attributes:
            messagebox.showwarning("Advertencia", "Configure primero las clases y atributos.")
            return
        
        if not hasattr(self, 'range_vars') or not self.range_vars:
            messagebox.showwarning("Advertencia", "Configure primero los rangos para cada atributo.")
            return
        
        # Limpiar contenedor
        for widget in self.freq_container.winfo_children():
            widget.destroy()
        
        if not hasattr(self, 'freq_vars'):
            self.freq_vars = {}  # {attr: {class_name: {range_idx: StringVar}}}
        
        # Crear una tabla por atributo
        for attr in self.attributes:
            if attr not in self.range_vars or not self.range_vars[attr]:
                continue
            
            # Frame para este atributo
            attr_table_frame = ttk.LabelFrame(self.freq_container, text=f"Frecuencias - {attr}", padding=5)
            attr_table_frame.pack(fill=tk.X, pady=5)
            
            # Obtener rangos ordenados
            range_indices = sorted(self.range_vars[attr].keys())
            num_ranges = len(range_indices)
            
            if attr not in self.freq_vars:
                self.freq_vars[attr] = {}
            
            # Fila 1: Encabezado de rangos
            header_row1 = ttk.Frame(attr_table_frame)
            header_row1.pack(fill=tk.X, pady=2)
            
            empty_label = tk.Label(header_row1, text="", width=12, relief=tk.SUNKEN, bg='#e0e0e0')
            empty_label.pack(side=tk.LEFT, padx=1)
            
            for range_idx in range_indices:
                min_val = self.range_vars[attr][range_idx]['min'].get()
                max_val = self.range_vars[attr][range_idx]['max'].get()
                
                # Formatear rango
                if min_val.lower() in ['-inf', 'inf', '']:
                    range_str = f"(-∞, {max_val}]" if max_val else "(-∞, +∞)"
                elif max_val.lower() in ['inf', '+inf', '']:
                    range_str = f"[{min_val}, +∞)"
                else:
                    range_str = f"[{min_val}, {max_val}]"
                
                range_label = tk.Label(header_row1, text=range_str[:15], width=15, relief=tk.SUNKEN, 
                                      anchor=tk.CENTER, bg='#e0e0e0', font=('Arial', 8))
                range_label.pack(side=tk.LEFT, padx=1)
            
            # Filas de clases
            for class_name in self.classes:
                if class_name not in self.freq_vars[attr]:
                    self.freq_vars[attr][class_name] = {}
                
                row = ttk.Frame(attr_table_frame)
                row.pack(fill=tk.X, pady=2)
                
                # Nombre de la clase
                class_label_frame = tk.Frame(row, width=12, relief=tk.SUNKEN, bg='#f0f0f0')
                class_label_frame.pack(side=tk.LEFT, padx=1)
                class_label = tk.Label(class_label_frame, text=class_name, anchor=tk.W, bg='#f0f0f0')
                class_label.pack(side=tk.LEFT, padx=5)
                
                # Frecuencias para cada rango
                for range_idx in range_indices:
                    if range_idx not in self.freq_vars[attr][class_name]:
                        self.freq_vars[attr][class_name][range_idx] = tk.StringVar(value="0")
                    
                    freq_entry = ttk.Entry(row, textvariable=self.freq_vars[attr][class_name][range_idx], width=15)
                    freq_entry.pack(side=tk.LEFT, padx=1)
        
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
                inst_frame = ttk.LabelFrame(self.instances_container, text=f"Instancia N{i}", padding=5)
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
    
    def _update_data(self):
        """Actualiza los datos desde la UI."""
        # Actualizar nombres de clases y priors
        new_classes = []
        new_class_priors = {}
        
        if hasattr(self, 'class_vars'):
            for i in range(1, len(self.classes) + 1):
                orig_key = f"C{i}"
                if orig_key in self.class_vars:
                    new_name = self.class_vars[orig_key].get().strip()
                    if not new_name:
                        new_name = f"C{i}"
                    new_classes.append(new_name)
                    
                    try:
                        prior_pct = float(self.prior_vars[orig_key].get())
                        new_class_priors[new_name] = prior_pct / 100.0  # Convertir porcentaje a probabilidad
                    except:
                        new_class_priors[new_name] = 0.0
                else:
                    if i <= len(self.classes):
                        class_name = self.classes[i-1]
                        new_classes.append(class_name)
                        new_class_priors[class_name] = self.class_priors.get(class_name, 0.0)
        else:
            new_classes = self.classes[:]
            new_class_priors = self.class_priors.copy()
        
        self.classes = new_classes
        self.class_priors = new_class_priors
        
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
                    if i <= len(self.attributes):
                        attr_name = self.attributes[i-1]
                        new_attributes.append(attr_name)
        else:
            new_attributes = self.attributes[:]
        
        self.attributes = new_attributes
        
        # Actualizar total de muestras
        try:
            self.total_samples = float(self.total_samples_var.get())
        except:
            self.total_samples = 0
    
    def _parse_range(self, min_str, max_str):
        """Convierte strings de rango a tuplas (min, max)."""
        try:
            # Manejar min_str
            if min_str is None or (isinstance(min_str, str) and min_str.strip().lower() in ['-inf', 'inf', '']):
                min_val = None
            elif isinstance(min_str, (int, float)):
                min_val = float(min_str)
            else:
                min_str_clean = str(min_str).strip()
                if min_str_clean.lower() in ['-inf', 'inf', '']:
                    min_val = None
                else:
                    min_val = float(min_str_clean)
            
            # Manejar max_str
            if max_str is None or (isinstance(max_str, str) and max_str.strip().lower() in ['inf', '+inf', '']):
                max_val = None
            elif isinstance(max_str, (int, float)):
                max_val = float(max_str)
            else:
                max_str_clean = str(max_str).strip()
                if max_str_clean.lower() in ['inf', '+inf', '']:
                    max_val = None
                else:
                    max_val = float(max_str_clean)
            
            return (min_val, max_val)
        except Exception as e:
            # Si hay error, retornar un rango por defecto que acepte todo
            return (None, None)
    
    def calculate_all(self):
        """Calcula la clasificación de todas las instancias."""
        self.results_text.delete("1.0", tk.END)

        try:
            config = self._build_configuration_dict()
        except ValueError as e:
            messagebox.showwarning("Advertencia", str(e))
            return

        histogram_data = config['histogram_data']
        nb = NaiveBayesHistogram(histogram_data, self.class_priors, self.total_samples)

        instances_to_classify = [(inst['name'], inst['values']) for inst in config['instances']]
        if not instances_to_classify:
            messagebox.showwarning("Advertencia", "Ingrese al menos una instancia válida.")
            return

        self._append_results("=" * 70 + "\n")
        self._append_results("NAIVE BAYES - HISTOGRAMAS\n")
        self._append_results("=" * 70 + "\n\n")
        self._append_configuration_summary(histogram_data)

        for instance_name, instance in instances_to_classify:
            result = nb.classify(instance)
            self._display_classification(instance_name, instance, result, nb)
    
    def _display_classification(self, instance_name, instance, result, nb):
        """Muestra los resultados de clasificación de una instancia."""
        predicted_class = result['predicted_class']
        posterior_probs = result['posterior_probs']
        normalized_probs = result['normalized_probs']
        
        # Mostrar valores de la instancia
        instance_str = ", ".join([f"{attr}={instance[attr]}" for attr in self.attributes])
        self._append_results(f"=== CLASIFICACIÓN DE {instance_name} ({instance_str}) ===\n\n")
        
        # Para cada clase, mostrar los cálculos paso a paso
        for class_name in self.classes:
            self._append_results(f"--- CLASE {class_name} ---\n")
            
            prior = self.class_priors[class_name]
            
            # Paso 1: Prior
            self._append_results(f"Paso 1: P({class_name}) = {prior:.6f} ({prior*100:.2f}%)\n\n")
            
            # Paso 2: Probabilidades condicionales
            self._append_results("Paso 2: Probabilidades Condicionales\n")
            conditional_product = 1.0
            conditional_probs = {}
            
            for attr in self.attributes:
                value = instance[attr]
                cond_prob = nb.calculate_conditional_probability(attr, value, class_name)
                conditional_probs[attr] = cond_prob
                conditional_product *= cond_prob
                
                # Encontrar el rango
                ranges = nb.histogram_data[attr]['ranges']
                range_idx = nb.find_range_index(value, ranges)
                min_val, max_val = ranges[range_idx]
                
                # Formatear rango
                if min_val is None:
                    range_str = f"(-∞, {max_val}]" if max_val else "(-∞, +∞)"
                elif max_val is None:
                    range_str = f"[{min_val}, +∞)"
                else:
                    range_str = f"[{min_val}, {max_val}]"
                
                # Obtener frecuencia
                freq = nb.histogram_data[attr][class_name][range_idx]
                total_class = nb.class_totals[class_name]
                
                self._append_results(f"  P({attr}={value:.1f} | {class_name}) = {cond_prob:.6f}\n")
                self._append_results(f"    Rango: {range_str}\n")
                self._append_results(f"    Frecuencia: {freq} / {total_class:.0f} = {cond_prob:.6f}\n")
            
            self._append_results("\n")
            
            # Paso 3: Verosimilitud
            self._append_results(f"Paso 3: Verosimilitud P(D | {class_name})\n")
            cond_vals_str = " * ".join([f"{conditional_probs[attr]:.6f}" for attr in self.attributes])
            attr_formula_str = " * ".join([f"P({attr}|{class_name})" for attr in self.attributes])
            self._append_results(f"  Formula: P(D | {class_name}) = {attr_formula_str}\n")
            self._append_results(f"  Reemplazo: {cond_vals_str}\n")
            self._append_results(f"  Resultado: {conditional_product:.6e}\n\n")
            
            # Paso 4: Probabilidad a posteriori
            posterior = posterior_probs[class_name]
            self._append_results(f"Paso 4: Probabilidad a Posteriori P*({class_name})\n")
            self._append_results(f"  Formula: P*({class_name}) = P({class_name}) * P(D | {class_name})\n")
            self._append_results(f"  Reemplazo: {prior:.6f} * {conditional_product:.6e}\n")
            self._append_results(f"  Resultado: {posterior:.6e}\n\n")
        
        # Sección CSV para fácil copia
        self._append_results(f"--- RESULTADO {instance_name} (FÁCIL COPIA CSV) ---\n")
        self._append_results("# Instancia, Clase, P_Posteriori, P_Prior, P_Likelihood\n")
        for class_name in self.classes:
            prior = self.class_priors[class_name]
            posterior = posterior_probs[class_name]
            # Calcular likelihood
            likelihood = 1.0
            for attr in self.attributes:
                value = instance[attr]
                likelihood *= nb.calculate_conditional_probability(attr, value, class_name)
            self._append_results(f"{instance_name}, {class_name}, {posterior:.6e}, {prior:.6f}, {likelihood:.6e}\n")
        
        self._append_results("\n")
        
        # Decisión final
        self._append_results("--- DECISIÓN FINAL ---\n")
        self._append_results(f"Clase asignada: {predicted_class}\n")
        self._append_results(f"Razón: P*({predicted_class}) es la mayor probabilidad a posteriori.\n")

    def _append_configuration_summary(self, histogram_data):
        """Agrega el bloque de configuración y resumen del escenario."""
        self._append_results("=== CONFIGURACIÓN ===\n\n")
        self._append_results(f"Total de muestras: {self.total_samples:.0f}\n")
        self._append_results(f"Clases: {', '.join(self.classes)}\n")
        self._append_results(f"Atributos: {', '.join(self.attributes)}\n\n")

        self._append_results("Probabilidades a priori:\n")
        for class_name in self.classes:
            prior = self.class_priors.get(class_name, 0.0)
            self._append_results(f"  P({class_name}) = {prior:.6f} ({prior*100:.2f}%)\n")
        self._append_results("\n")

        self._append_histogram_summary(histogram_data)
        self._append_results("\n" + "="*70 + "\n\n")

    def _append_histogram_summary(self, histogram_data):
        """Describe los rangos y frecuencias que definen el escenario."""
        self._append_results("=== DATOS DEL ESCENARIO ===\n")
        for attr in self.attributes:
            attr_data = histogram_data.get(attr)
            if not attr_data:
                continue

            self._append_results(f"--- Atributo {attr} ---\n")
            ranges = attr_data.get('ranges', [])
            for idx, range_tuple in enumerate(ranges):
                min_val, max_val = range_tuple
                range_str = self._format_range_string(min_val, max_val)

                freq_parts = []
                for class_name in self.classes:
                    class_freqs = attr_data.get(class_name, [])
                    freq = class_freqs[idx] if idx < len(class_freqs) else 0
                    freq_parts.append(f"{class_name}: {freq}")
                freq_line = " | ".join(freq_parts)

                self._append_results(f"  Rango {idx+1}: {range_str}\n")
                self._append_results(f"    Frecuencias: {freq_line}\n")

    def _format_range_string(self, min_val, max_val):
        if min_val is None and max_val is None:
            return "(-∞, +∞)"
        if min_val is None:
            return f"(-∞, {max_val}]"
        if max_val is None:
            return f"[{min_val}, +∞)"
        return f"[{min_val}, {max_val}]"
    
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
    
    def save_configuration(self):
        """Guarda la configuración actual en un archivo JSON."""
        try:
            config = self._build_configuration_dict()
        except ValueError as e:
            messagebox.showwarning("Advertencia", str(e))
            return

        try:
            filename = filedialog.asksaveasfilename(
                defaultextension=".json",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
                parent=self.window
            )

            if filename:
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(config, f, indent=2, ensure_ascii=False)
                messagebox.showinfo("Éxito", f"Configuración guardada en:\n{filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Error al guardar configuración:\n{e}")

    def save_as_example(self):
        """Guarda la configuración actual como un ejemplo reutilizable."""
        try:
            config = self._build_configuration_dict()
            self._validate_example_data(config)
        except Exception as e:
            messagebox.showerror("Error al guardar ejemplo", str(e))
            return

        title = simpledialog.askstring("Título del ejemplo", "Ingrese un título para el ejemplo:", parent=self.window)
        if not title:
            return

        description = simpledialog.askstring(
            "Descripción (opcional)",
            "Ingrese una breve descripción para el ejemplo:",
            parent=self.window
        )

        example = {
            "key": f"user_nbh_{uuid.uuid4().hex[:8]}",
            "title": title,
            "description": description or "Ejemplo guardado desde Naive Bayes - Histogramas.",
            "data": config,
        }

        try:
            add_example("naive_bayes_histogram", example)
            messagebox.showinfo("Ejemplo guardado", "El ejercicio fue agregado a los ejemplos disponibles.")
        except Exception as err:
            messagebox.showerror("Error", f"No se pudo guardar el ejemplo:\n{err}")

    def _build_configuration_dict(self):
        """Construye el diccionario completo del ejercicio actual."""
        self._update_data()

        if not self.classes or not self.attributes:
            raise ValueError("Configure clases y atributos primero.")

        if not hasattr(self, 'range_vars') or not self.range_vars:
            raise ValueError("Configure primero los rangos para cada atributo.")

        if not hasattr(self, 'freq_vars') or not self.freq_vars:
            raise ValueError("Configure primero las frecuencias del histograma.")

        class_counts = {class_name: 0 for class_name in self.classes}
        histogram_data = {}

        for attr in self.attributes:
            if attr not in self.range_vars:
                raise ValueError(f"Faltan rangos para el atributo {attr}.")

            histogram_data[attr] = {'ranges': []}
            range_indices = sorted(self.range_vars[attr].keys())

            for range_idx in range_indices:
                min_str = self.range_vars[attr][range_idx]['min'].get()
                max_str = self.range_vars[attr][range_idx]['max'].get()
                histogram_data[attr]['ranges'].append(self._parse_range(min_str, max_str))

            freq_map = self.freq_vars.get(attr, {})
            for class_name in self.classes:
                frequencies = []
                class_freqs = freq_map.get(class_name, {})

                for range_idx in range_indices:
                    freq_value = 0
                    if range_idx in class_freqs:
                        try:
                            freq_value = int(class_freqs[range_idx].get())
                        except:
                            freq_value = 0

                    frequencies.append(freq_value)

                histogram_data[attr][class_name] = frequencies
                class_counts[class_name] = max(class_counts[class_name], sum(frequencies))

        instances = []
        if not hasattr(self, 'instance_vars') or not self.instance_vars:
            raise ValueError("Configure instancias a clasificar primero.")

        for i in sorted(self.instance_vars.keys()):
            values = {}
            valid = True
            for attr in self.attributes:
                try:
                    values[attr] = float(self.instance_vars[i][attr].get())
                except:
                    valid = False
                    break

            if valid:
                instances.append({'name': f"N{i}", 'values': values})

        if not instances:
            raise ValueError("Ingrese al menos una instancia válida para clasificar.")

        self.histogram_data = histogram_data

        return {
            'total_samples': self.total_samples,
            'classes': self.classes,
            'class_priors': self.class_priors,
            'class_counts': class_counts,
            'attributes': self.attributes,
            'histogram_data': histogram_data,
            'instances': instances
        }
    
    def _apply_configuration_data(self, config):
        """Carga una configuración de histograma desde un dict."""
        # 1. Configurar total_samples primero
        if 'total_samples' in config:
            self.total_samples_var.set(str(int(config['total_samples'])))
            self.total_samples = float(config['total_samples'])
        
        # 2. Configurar clases y priors
        if 'classes' in config:
            self.classes = config['classes']
            self.num_classes_var.set(str(len(self.classes)))
            self._setup_classes()
            self._load_class_information(config)
        
        # 3. Configurar atributos
        if 'attributes' in config:
            self.attributes = config['attributes']
            self.num_attrs_var.set(str(len(self.attributes)))
            self._setup_attributes()
            
            updated_attrs = []
            for i in range(1, len(self.attributes) + 1):
                orig_key = f"d{i}"
                if orig_key in self.attr_vars:
                    attr_name = config['attributes'][i-1] if i-1 < len(config['attributes']) else self.attr_vars[orig_key].get().strip()
                    self.attr_vars[orig_key].set(attr_name)
                    updated_attrs.append(attr_name)
                else:
                    default_attr = self.attributes[i-1] if i-1 < len(self.attributes) else f"d{i}"
                    updated_attrs.append(default_attr)
            self.attributes = updated_attrs
        
        # 4. Cargar histogram_data (rangos y frecuencias)
        if 'histogram_data' in config:
            # Asegurarse de que los atributos estén configurados primero
            if not hasattr(self, 'attributes') or not self.attributes:
                if 'attributes' in config:
                    self.attributes = config['attributes']
                    self.num_attrs_var.set(str(len(self.attributes)))
                    self._setup_attributes()
            
            if not hasattr(self, 'range_vars'):
                self.range_vars = {}
            
            # Limpiar range_vars antes de cargar nuevos
            self.range_vars = {}
            
            # Cargar rangos usando los nombres de atributos actuales
            for attr, attr_data in config['histogram_data'].items():
                # Verificar que el atributo existe en self.attributes
                if attr not in self.attributes:
                    continue
                    
                if 'ranges' in attr_data:
                    self.range_vars[attr] = {}
                    for range_idx, range_tuple in enumerate(attr_data['ranges']):
                        # Manejar diferentes formatos de rangos (list o tuple)
                        if isinstance(range_tuple, (list, tuple)) and len(range_tuple) == 2:
                            min_val, max_val = range_tuple
                        else:
                            continue
                        
                        # Convertir None a string "-inf" o "+inf" para mostrar en UI
                        if min_val is None:
                            min_str = "-inf"
                        elif isinstance(min_val, (int, float)):
                            min_str = str(min_val)
                        else:
                            min_str = str(min_val)
                        
                        if max_val is None:
                            max_str = "+inf"
                        elif isinstance(max_val, (int, float)):
                            max_str = str(max_val)
                        else:
                            max_str = str(max_val)
                        
                        self.range_vars[attr][range_idx] = {
                            'min': tk.StringVar(value=min_str),
                            'max': tk.StringVar(value=max_str),
                        }
            
            # Llamar a _setup_ranges después de cargar todos los rangos
            self._setup_ranges()
            
            # Cargar frecuencias
            if not hasattr(self, 'freq_vars'):
                self.freq_vars = {}
            
            for attr, attr_data in config['histogram_data'].items():
                # Verificar que el atributo existe
                if attr not in self.attributes:
                    continue
                    
                if attr not in self.freq_vars:
                    self.freq_vars[attr] = {}
                
                # Asegurar que las clases estén configuradas
                if not hasattr(self, 'classes') or not self.classes:
                    continue
                
                for class_name in self.classes:
                    if class_name in attr_data:
                        if class_name not in self.freq_vars[attr]:
                            self.freq_vars[attr][class_name] = {}
                        # Asegurar que las frecuencias sean una lista
                        freqs = attr_data[class_name]
                        if isinstance(freqs, list):
                            for range_idx, freq in enumerate(freqs):
                                self.freq_vars[attr][class_name][range_idx] = tk.StringVar(value=str(int(freq)))
            
            # Configurar tabla de frecuencias después de cargar todo
            self._setup_frequencies_table()
        
        # 5. Cargar instancias
        if 'instances' in config and config['instances']:
            self.num_instances_var.set(str(len(config['instances'])))
            self._setup_instances()
            for idx, inst_data in enumerate(config['instances'], 1):
                if idx in self.instance_vars and 'values' in inst_data:
                    for attr_name_in_json, value in inst_data['values'].items():
                        # Buscar el atributo por nombre actual (puede ser diferente al nombre en JSON)
                        # Primero intentar con el nombre exacto
                        if attr_name_in_json in self.instance_vars[idx]:
                            self.instance_vars[idx][attr_name_in_json].set(str(value))
                        else:
                            # Buscar por nombre en attr_vars
                            for orig_attr_key, attr_var in self.attr_vars.items():
                                if attr_var.get().strip() == attr_name_in_json:
                                    # El atributo existe, usar el nombre actual
                                    current_attr_name = attr_var.get().strip()
                                    if current_attr_name in self.instance_vars[idx]:
                                        self.instance_vars[idx][current_attr_name].set(str(value))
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
            "naive_bayes_histogram",
            self._apply_configuration_data,
            validator=self._validate_example_data,
        )

    def _validate_example_data(self, data):
        required = ['classes', 'attributes', 'histogram_data', 'instances']
        for field in required:
            if field not in data:
                raise ValueError(f"Falta el campo '{field}' en el ejemplo.")
        if 'class_priors' not in data and 'class_counts' not in data:
            raise ValueError("El ejemplo debe proporcionar 'class_priors' o 'class_counts'.")
        if not data['histogram_data']:
            raise ValueError("El ejemplo no contiene información de histogramas.")

    def _load_class_information(self, config):
        """Establece los priors y total_samples en base a la configuración."""
        class_counts = config.get('class_counts', {})
        class_priors_cfg = config.get('class_priors', {})
        histogram_data = config.get('histogram_data', {})

        derived_total = self._derive_total_samples(config.get('total_samples'), class_counts, histogram_data)
        self.total_samples = derived_total
        self.total_samples_var.set(str(int(derived_total)) if derived_total else "0")

        priors = {}
        if class_priors_cfg:
            for class_name in self.classes:
                priors[class_name] = float(class_priors_cfg.get(class_name, 0.0))
        elif class_counts and derived_total > 0:
            for class_name in self.classes:
                priors[class_name] = float(class_counts.get(class_name, 0)) / derived_total
        else:
            uniform = 1.0 / max(len(self.classes), 1)
            for class_name in self.classes:
                priors[class_name] = uniform

        priors = self._normalize_priors(priors)
        self.class_priors = priors

        for i, class_name in enumerate(self.classes, 1):
            orig_key = f"C{i}"
            if orig_key in self.class_vars:
                self.class_vars[orig_key].set(class_name)
            if orig_key in self.prior_vars and class_name in priors:
                self.prior_vars[orig_key].set(str(priors[class_name] * 100))

    def _derive_total_samples(self, total_samples_cfg, class_counts, histogram_data):
        if total_samples_cfg is not None:
            try:
                return float(total_samples_cfg)
            except:
                pass

        if class_counts:
            total = 0.0
            for value in class_counts.values():
                try:
                    total += float(value)
                except:
                    continue
            if total > 0:
                return total

        max_sum = 0.0
        for attr_data in histogram_data.values():
            for class_name, freqs in attr_data.items():
                if class_name == 'ranges':
                    continue
                if isinstance(freqs, list):
                    total = sum(float(f) for f in freqs if isinstance(f, (int, float)))
                    max_sum = max(max_sum, total)
        if max_sum > 0:
            return max_sum

        return float(self.total_samples or 0)

    def _normalize_priors(self, priors):
        total = sum(priors.values())
        if total <= 0:
            uniform = 1.0 / max(len(priors), 1)
            return {k: uniform for k in priors}
        return {k: v / total for k, v in priors.items()}

    def open_theory(self):
        """Muestra la teoría asociada."""
        open_theory_dialog(self.window, "naive_bayes_histogram")


def open_naive_bayes_histogram(master):
    """Helper para abrir la vista desde el menú principal."""
    return NaiveBayesHistogramView(master)


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    NaiveBayesHistogramView(root)
    root.mainloop()



