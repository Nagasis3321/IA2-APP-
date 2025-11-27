"""
Vista para ejercicios de k-Nearest Neighbors (kNN)
Incluye clasificación detallada y optimización de k mediante validación cruzada LOOCV
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext, simpledialog
import json
import math
import uuid
from collections import Counter
from copy import deepcopy
from Common.math_formatter import format_math_text
from Common.example_data import add_example
from Common.example_selector import ExampleSelectorDialog
from Common.theory_dialog import open_theory_dialog


class KNNView:
    """Vista para ejercicios de kNN con clasificación y optimización de k."""
    
    def __init__(self, master):
        self.master = master
        self.window = tk.Toplevel(master)
        self.window.title("k-Nearest Neighbors (kNN)")
        from Common.window_utils import maximize_window, set_discreet_icon
        maximize_window(self.window)
        set_discreet_icon(self.window)
        
        # Datos
        self.training_data = []  # Lista de dicts con coordenadas dinámicas y clase
        self.instances_to_classify = []  # Lista de dicts con coordenadas dinámicas
        self.k_initial = 3
        self.num_dimensions = 2  # R2 por defecto
        self.use_weighted = False  # KNN normal por defecto
        
        # Variables de UI
        self.training_vars = {}  # Para almacenar StringVars de datos de entrenamiento
        self.instance_vars = {}  # Para almacenar StringVars de instancias a clasificar
        
        self._setup_ui()
    
    def _on_type_change(self, *args):
        """Se llama cuando cambia el tipo de KNN."""
        self.use_weighted = self.weighted_var.get()
        # Si hay datos configurados, actualizar la visualización
        if hasattr(self, 'training_vars') and self.training_vars:
            self._setup_training_data()
        if hasattr(self, 'instance_vars') and self.instance_vars:
            self._setup_instances()
    
    def _on_dimensions_change(self, *args):
        """Se llama cuando cambia el número de dimensiones."""
        try:
            self.num_dimensions = int(self.dimensions_var.get())
            # Si hay datos configurados, actualizar la visualización
            if hasattr(self, 'training_vars') and self.training_vars:
                self._setup_training_data()
            if hasattr(self, 'instance_vars') and self.instance_vars:
                self._setup_instances()
        except (ValueError, AttributeError):
            pass
    
    def _setup_ui(self):
        """Configura la interfaz de usuario."""
        # PanedWindow para dividir en paneles
        main_paned = tk.PanedWindow(self.window, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Panel izquierdo (configuración)
        left_frame = tk.Frame(main_paned, bg='#f0f0f0')
        main_paned.add(left_frame, width=500)
        
        # Panel derecho (resultados)
        right_frame = tk.Frame(main_paned, bg='white')
        main_paned.add(right_frame, width=700)
        
        self._setup_left_panel(left_frame)
        self._setup_right_panel(right_frame)
    
    def _setup_left_panel(self, parent):
        """Configura el panel izquierdo con controles de entrada."""
        # Canvas con scrollbar para el panel izquierdo
        canvas = tk.Canvas(parent, bg='#f0f0f0', highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#f0f0f0')
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Título
        title = tk.Label(scrollable_frame, text="Configuración kNN", 
                        font=('Arial', 16, 'bold'), bg='#f0f0f0')
        title.pack(pady=10)
        
        # Tipo de KNN
        type_frame = tk.LabelFrame(scrollable_frame, text="Tipo de Algoritmo", 
                                  font=('Arial', 10, 'bold'), bg='#f0f0f0')
        type_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.weighted_var = tk.BooleanVar(value=False)
        tk.Radiobutton(type_frame, text="KNN Normal", variable=self.weighted_var, 
                       value=False, command=lambda: self._on_type_change(), bg='#f0f0f0').pack(side=tk.LEFT, padx=5)
        tk.Radiobutton(type_frame, text="KNN Ponderado", variable=self.weighted_var, 
                       value=True, command=lambda: self._on_type_change(), bg='#f0f0f0').pack(side=tk.LEFT, padx=5)
        
        # Dimensiones
        dim_frame = tk.LabelFrame(scrollable_frame, text="Dimensiones", 
                                 font=('Arial', 10, 'bold'), bg='#f0f0f0')
        dim_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(dim_frame, text="Número de dimensiones (R):", bg='#f0f0f0').pack(side=tk.LEFT, padx=5)
        self.dimensions_var = tk.StringVar(value="2")
        dim_spinbox = tk.Spinbox(dim_frame, from_=2, to=10, textvariable=self.dimensions_var, 
                                width=5, command=lambda: self._on_dimensions_change())
        dim_spinbox.pack(side=tk.LEFT, padx=5)
        
        # Parámetro k
        k_frame = tk.LabelFrame(scrollable_frame, text="Parámetro k", 
                               font=('Arial', 10, 'bold'), bg='#f0f0f0')
        k_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(k_frame, text="k inicial:", bg='#f0f0f0').pack(side=tk.LEFT, padx=5)
        self.k_var = tk.StringVar(value="3")
        tk.Entry(k_frame, textvariable=self.k_var, width=10).pack(side=tk.LEFT, padx=5)
        
        # Datos de entrenamiento
        training_frame = tk.LabelFrame(scrollable_frame, text="Datos de Entrenamiento", 
                                      font=('Arial', 10, 'bold'), bg='#f0f0f0')
        training_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Controles para agregar/eliminar datos de entrenamiento
        training_controls = tk.Frame(training_frame, bg='#f0f0f0')
        training_controls.pack(fill=tk.X, padx=5, pady=5)
        
        tk.Label(training_controls, text="Cantidad:", bg='#f0f0f0').pack(side=tk.LEFT, padx=5)
        self.num_training_var = tk.StringVar(value="0")
        num_training_entry = tk.Entry(training_controls, textvariable=self.num_training_var, width=5)
        num_training_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(training_controls, text="Configurar", 
                  command=self._setup_training_data).pack(side=tk.LEFT, padx=5)
        
        # Frame para los datos de entrenamiento
        self.training_data_frame = tk.Frame(training_frame, bg='#f0f0f0')
        self.training_data_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Instancias a clasificar
        instances_frame = tk.LabelFrame(scrollable_frame, text="Instancias a Clasificar (nombre, x, y)", 
                                        font=('Arial', 10, 'bold'), bg='#f0f0f0')
        instances_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Controles para agregar/eliminar instancias
        instances_controls = tk.Frame(instances_frame, bg='#f0f0f0')
        instances_controls.pack(fill=tk.X, padx=5, pady=5)
        
        tk.Label(instances_controls, text="Cantidad:", bg='#f0f0f0').pack(side=tk.LEFT, padx=5)
        self.num_instances_var = tk.StringVar(value="0")
        num_instances_entry = tk.Entry(instances_controls, textvariable=self.num_instances_var, width=5)
        num_instances_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(instances_controls, text="Configurar", 
                  command=self._setup_instances).pack(side=tk.LEFT, padx=5)
        
        # Frame para las instancias
        self.instances_data_frame = tk.Frame(instances_frame, bg='#f0f0f0')
        self.instances_data_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Botones de acción con scrollbar
        action_label = tk.Label(scrollable_frame, text="Acciones", 
                               font=('Arial', 12, 'bold'), bg='#f0f0f0')
        action_label.pack(pady=(10, 5))
        
        # Frame para botones con scrollbar
        action_canvas = tk.Canvas(scrollable_frame, bg='#f0f0f0', highlightthickness=0, height=150)
        action_scrollbar = ttk.Scrollbar(scrollable_frame, orient="vertical", command=action_canvas.yview)
        action_scrollable = tk.Frame(action_canvas, bg='#f0f0f0')
        
        action_scrollable.bind(
            "<Configure>",
            lambda e: action_canvas.configure(scrollregion=action_canvas.bbox("all"))
        )
        
        action_canvas.create_window((0, 0), window=action_scrollable, anchor="nw")
        action_canvas.configure(yscrollcommand=action_scrollbar.set)
        
        action_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)
        action_scrollbar.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 10))
        
        # Botones dentro del frame scrolleable
        ttk.Button(action_scrollable, text="Clasificar", command=self.classify_all).pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(action_scrollable, text="Optimizar k (LOOCV)", command=self.optimize_k).pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(action_scrollable, text="Guardar Ejercicio", command=self.save_exercise).pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(action_scrollable, text="⭐ Guardar como ejemplo", command=self.save_as_example).pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(action_scrollable, text="Cargar Ejercicio", command=self.load_exercise).pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(action_scrollable, text="📘 Ejercicios de ejemplo", command=self.open_examples).pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(action_scrollable, text="📖 Apuntes / Teoría", command=self.open_theory).pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(action_scrollable, text="Limpiar Todo", command=self.clear_all).pack(fill=tk.X, padx=5, pady=5)
        
        # Guardar referencia para actualizar scroll
        self.action_canvas = action_canvas
        
        # Guardar referencia al canvas para actualizar scroll
        self.left_canvas = canvas
        self.left_scrollable = scrollable_frame
    
    def _setup_right_panel(self, parent):
        """Configura el panel derecho con área de resultados."""
        # Frame para título y controles
        header_frame = tk.Frame(parent, bg='white')
        header_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # Título
        title = tk.Label(header_frame, text="Resultados", font=('Arial', 16, 'bold'), bg='white')
        title.pack(side=tk.LEFT)
        
        # Controles de tamaño de fuente
        font_frame = tk.Frame(header_frame, bg='white')
        font_frame.pack(side=tk.RIGHT)
        
        tk.Label(font_frame, text="Tamaño de fuente:", bg='white').pack(side=tk.LEFT, padx=5)
        self.font_size_var = tk.IntVar(value=10)
        font_size_spinbox = tk.Spinbox(font_frame, from_=8, to=20, textvariable=self.font_size_var, 
                                      width=5, command=self.update_font_size)
        font_size_spinbox.pack(side=tk.LEFT, padx=5)
        ttk.Button(font_frame, text="Aplicar", command=self.update_font_size).pack(side=tk.LEFT, padx=5)
        
        # Área de resultados con scroll
        # Usar fuente que soporte mejor símbolos Unicode matemáticos
        self.results_text = scrolledtext.ScrolledText(parent, wrap=tk.WORD, 
                                                      font=('Courier New', 10), 
                                                      width=80, height=40)
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Botón para copiar resultados
        ttk.Button(parent, text="Copiar Resultados", command=self.copy_results).pack(pady=5)
    
    def update_font_size(self):
        """Actualiza el tamaño de fuente del área de resultados."""
        font_size = self.font_size_var.get()
        self.results_text.config(font=('Courier New', font_size))
    
    def _setup_training_data(self):
        """Configura los campos para datos de entrenamiento."""
        try:
            num = int(self.num_training_var.get())
            if num < 0:
                messagebox.showwarning("Advertencia", "La cantidad debe ser un número positivo.")
                return
            
            # Obtener número de dimensiones actual
            try:
                self.num_dimensions = int(self.dimensions_var.get())
            except ValueError:
                self.num_dimensions = 2
            
            # Limpiar frame anterior
            for widget in self.training_data_frame.winfo_children():
                widget.destroy()
            
            self.training_vars = {}
            
            # Encabezados dinámicos según dimensiones
            header_frame = tk.Frame(self.training_data_frame, bg='#f0f0f0')
            header_frame.pack(fill=tk.X, pady=2)
            
            # Generar nombres de dimensiones (x1, x2, x3, ...)
            for d in range(1, self.num_dimensions + 1):
                tk.Label(header_frame, text=f"x{d}", width=10, bg='#e0e0e0', relief=tk.RAISED).pack(side=tk.LEFT, padx=1)
            tk.Label(header_frame, text="clase", width=10, bg='#e0e0e0', relief=tk.RAISED).pack(side=tk.LEFT, padx=1)
            
            # Campos de entrada
            for i in range(1, num + 1):
                row_frame = tk.Frame(self.training_data_frame, bg='#f0f0f0')
                row_frame.pack(fill=tk.X, pady=2)
                
                tk.Label(row_frame, text=f"P{i}:", width=5, bg='#f0f0f0').pack(side=tk.LEFT, padx=2)
                
                # Crear variables dinámicas para cada dimensión
                dim_vars = {}
                for d in range(1, self.num_dimensions + 1):
                    var = tk.StringVar()
                    dim_vars[f'x{d}'] = var
                    tk.Entry(row_frame, textvariable=var, width=10).pack(side=tk.LEFT, padx=1)
                
                clase_var = tk.StringVar()
                tk.Entry(row_frame, textvariable=clase_var, width=10).pack(side=tk.LEFT, padx=1)
                
                dim_vars['clase'] = clase_var
                self.training_vars[i] = dim_vars
            
            self._update_scroll()
        except ValueError:
            messagebox.showerror("Error", "Ingrese un número válido.")
    
    def _setup_instances(self):
        """Configura los campos para instancias a clasificar."""
        try:
            num = int(self.num_instances_var.get())
            if num < 0:
                messagebox.showwarning("Advertencia", "La cantidad debe ser un número positivo.")
                return
            
            # Obtener número de dimensiones actual
            try:
                self.num_dimensions = int(self.dimensions_var.get())
            except ValueError:
                self.num_dimensions = 2
            
            # Limpiar frame anterior
            for widget in self.instances_data_frame.winfo_children():
                widget.destroy()
            
            self.instance_vars = {}
            
            # Encabezados dinámicos según dimensiones
            header_frame = tk.Frame(self.instances_data_frame, bg='#f0f0f0')
            header_frame.pack(fill=tk.X, pady=2)
            tk.Label(header_frame, text="nombre", width=10, bg='#e0e0e0', relief=tk.RAISED).pack(side=tk.LEFT, padx=1)
            
            # Generar nombres de dimensiones (x1, x2, x3, ...)
            for d in range(1, self.num_dimensions + 1):
                tk.Label(header_frame, text=f"x{d}", width=10, bg='#e0e0e0', relief=tk.RAISED).pack(side=tk.LEFT, padx=1)
            
            # Campos de entrada
            for i in range(1, num + 1):
                row_frame = tk.Frame(self.instances_data_frame, bg='#f0f0f0')
                row_frame.pack(fill=tk.X, pady=2)
                
                tk.Label(row_frame, text=f"In{i}:", width=5, bg='#f0f0f0').pack(side=tk.LEFT, padx=2)
                
                nombre_var = tk.StringVar(value=f"In{i}")
                tk.Entry(row_frame, textvariable=nombre_var, width=10).pack(side=tk.LEFT, padx=1)
                
                # Crear variables dinámicas para cada dimensión
                dim_vars = {'nombre': nombre_var}
                for d in range(1, self.num_dimensions + 1):
                    var = tk.StringVar()
                    dim_vars[f'x{d}'] = var
                    tk.Entry(row_frame, textvariable=var, width=10).pack(side=tk.LEFT, padx=1)
                
                self.instance_vars[i] = dim_vars
            
            self._update_scroll()
        except ValueError:
            messagebox.showerror("Error", "Ingrese un número válido.")
    
    def _update_scroll(self):
        """Actualiza el scroll del panel izquierdo."""
        if hasattr(self, 'left_canvas'):
            self.left_canvas.update_idletasks()
            self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"))
        if hasattr(self, 'action_canvas'):
            self.action_canvas.update_idletasks()
            self.action_canvas.configure(scrollregion=self.action_canvas.bbox("all"))
    
    def _update_data(self):
        """Actualiza los datos desde la UI."""
        # Obtener número de dimensiones
        try:
            self.num_dimensions = int(self.dimensions_var.get())
        except ValueError:
            self.num_dimensions = 2
        
        # Obtener tipo de KNN
        self.use_weighted = self.weighted_var.get()
        
        # Actualizar datos de entrenamiento
        self.training_data = []
        for i in sorted(self.training_vars.keys()):
            try:
                # Obtener todas las coordenadas dinámicamente
                coords = {}
                for d in range(1, self.num_dimensions + 1):
                    coord_key = f'x{d}'
                    if coord_key in self.training_vars[i]:
                        coords[coord_key] = float(self.training_vars[i][coord_key].get())
                
                clase = self.training_vars[i]['clase'].get().strip()
                if clase and len(coords) == self.num_dimensions:
                    point_data = coords.copy()
                    point_data['clase'] = clase
                    self.training_data.append(point_data)
            except (ValueError, KeyError):
                pass
        
        # Actualizar instancias a clasificar
        self.instances_to_classify = []
        for i in sorted(self.instance_vars.keys()):
            try:
                nombre = self.instance_vars[i]['nombre'].get().strip()
                # Obtener todas las coordenadas dinámicamente
                coords = {}
                for d in range(1, self.num_dimensions + 1):
                    coord_key = f'x{d}'
                    if coord_key in self.instance_vars[i]:
                        coords[coord_key] = float(self.instance_vars[i][coord_key].get())
                
                if nombre and len(coords) == self.num_dimensions:
                    instance_data = coords.copy()
                    instance_data['nombre'] = nombre
                    self.instances_to_classify.append(instance_data)
            except (ValueError, KeyError):
                pass
        
        # Actualizar k
        try:
            self.k_initial = int(self.k_var.get())
        except ValueError:
            self.k_initial = 3
    
    def _euclidean_distance(self, p1, p2):
        """Calcula la distancia euclidiana entre dos puntos con dimensiones dinámicas."""
        sum_sq = 0.0
        for d in range(1, self.num_dimensions + 1):
            coord_key = f'x{d}'
            if coord_key in p1 and coord_key in p2:
                diff = p1[coord_key] - p2[coord_key]
                sum_sq += diff ** 2
        return math.sqrt(sum_sq)
    
    def classify_all(self):
        """Clasifica todas las instancias."""
        self.results_text.delete("1.0", tk.END)
        
        try:
            self._update_data()
            
            if not self.training_data:
                messagebox.showwarning("Advertencia", "Ingrese datos de entrenamiento primero.")
                return
            
            if not self.instances_to_classify:
                messagebox.showwarning("Advertencia", "Ingrese instancias a clasificar primero.")
                return
            
            if self.k_initial <= 0:
                messagebox.showwarning("Advertencia", "k debe ser un número positivo.")
                return
            
            if self.k_initial > len(self.training_data):
                messagebox.showwarning("Advertencia", 
                                     f"k ({self.k_initial}) no puede ser mayor que el número de datos de entrenamiento ({len(self.training_data)}).")
                return
            
            # Encabezado
            self._append_results("="*70 + "\n")
            self._append_results("CLASIFICACIÓN k-NN\n")
            self._append_results("="*70 + "\n\n")
            
            self._append_results(f"Parámetro k: {self.k_initial}\n")
            self._append_results(f"Datos de entrenamiento: {len(self.training_data)} puntos\n")
            self._append_results(f"Instancias a clasificar: {len(self.instances_to_classify)}\n\n")
            self._append_results("="*70 + "\n\n")
            
            # Clasificar cada instancia
            for instance in self.instances_to_classify:
                self._classify_instance(instance, self.k_initial)
            
        except Exception as e:
            import traceback
            messagebox.showerror("Error", f"Error en la clasificación:\n{e}\n\n{traceback.format_exc()}")
    
    def _classify_instance(self, instance, k):
        """Clasifica una instancia y muestra los resultados detallados."""
        instance_name = instance['nombre']
        
        # Construir string de coordenadas de la instancia
        instance_coords = []
        for d in range(1, self.num_dimensions + 1):
            coord_key = f'x{d}'
            if coord_key in instance:
                instance_coords.append(f"x{d}={instance[coord_key]}")
        instance_coords_str = ", ".join(instance_coords)
        
        # Encabezado
        algo_type = "KNN PONDERADO" if self.use_weighted else "k-NN"
        self._append_results("="*70 + "\n")
        self._append_results(f"CLASIFICACIÓN {algo_type} (k={k})\n")
        self._append_results("="*70 + "\n\n")
        
        # Configuración
        self._append_results("--- CONFIGURACIÓN ---\n")
        self._append_results(f"Datos de Entrenamiento (Punto, {', '.join([f'x{d}' for d in range(1, self.num_dimensions + 1)])}, Clase):\n")
        
        # Mostrar datos de entrenamiento en formato compacto
        training_str_parts = []
        for i, train_point in enumerate(self.training_data, 1):
            coords = []
            for d in range(1, self.num_dimensions + 1):
                coord_key = f'x{d}'
                if coord_key in train_point:
                    coords.append(str(train_point[coord_key]))
            coords_str = ", ".join(coords)
            training_str_parts.append(f"P{i}: ({coords_str}, {train_point['clase']})")
        
        # Agrupar en líneas de 2 puntos (porque ahora pueden tener más dimensiones)
        for i in range(0, len(training_str_parts), 2):
            line_parts = training_str_parts[i:i+2]
            self._append_results(" | ".join(line_parts) + "\n")
        
        self._append_results(f"\nInstancia a Clasificar (P_test): {instance_name} ({instance_coords_str})\n")
        self._append_results(f"Parámetro k: {k}\n")
        if self.use_weighted:
            self._append_results("Ponderación: Inversa del cuadrado de la distancia (1/d²)\n")
        self._append_results("="*70 + "\n\n")
        
        # Calcular distancias a todos los puntos de entrenamiento
        distances = []
        for i, train_point in enumerate(self.training_data, 1):
            dist = self._euclidean_distance(instance, train_point)
            distances.append({
                'index': i,
                'point': train_point,
                'distance': dist
            })
        
        # Ordenar por distancia (menor a mayor)
        distances.sort(key=lambda x: x['distance'])
        
        # Mostrar cálculo de distancias
        dim_label = f"R{self.num_dimensions}"
        self._append_results(f"=== CÁLCULO DE DISTANCIAS EUCLIDIANAS ({dim_label}) para {instance_name} ({instance_coords_str}) ===\n\n")
        
        for dist_info in distances:
            point = dist_info['point']
            dist = dist_info['distance']
            idx = dist_info['index']
            
            # Construir string de coordenadas del punto
            point_coords = []
            for d in range(1, self.num_dimensions + 1):
                coord_key = f'x{d}'
                if coord_key in point:
                    point_coords.append(f"x{d}={point[coord_key]}")
            point_coords_str = ", ".join(point_coords)
            
            self._append_results(f"--- P{idx} ({point_coords_str}), Clase={point['clase']} ---\n")
            self._append_results("Formula:\n")
            self._append_results("---------\n")
            
            # Construir fórmula dinámicamente
            formula_parts = []
            for d in range(1, self.num_dimensions + 1):
                coord_key = f'x{d}'
                if coord_key in point and coord_key in instance:
                    formula_parts.append(f"(x{d}_i - x{d}_test)²")
            formula = " + ".join(formula_parts)
            self._append_results(f"Distancia = √({formula})\n\n")
            
            self._append_results("Reemplazo:\n")
            self._append_results("-----------\n")
            
            # Construir reemplazo dinámicamente
            reemplazo_parts = []
            for d in range(1, self.num_dimensions + 1):
                coord_key = f'x{d}'
                if coord_key in point and coord_key in instance:
                    reemplazo_parts.append(f"({point[coord_key]} - {instance[coord_key]})²")
            reemplazo = " + ".join(reemplazo_parts)
            self._append_results(f"Distancia = √({reemplazo})\n\n")
            
            # Cálculo detallado
            diff_sq_parts = []
            sum_sq = 0.0
            for d in range(1, self.num_dimensions + 1):
                coord_key = f'x{d}'
                if coord_key in point and coord_key in instance:
                    diff = point[coord_key] - instance[coord_key]
                    diff_sq = diff ** 2
                    sum_sq += diff_sq
                    diff_sq_parts.append(f"({diff})² = {diff_sq:.4f}")
            
            self._append_results("Calculo:\n")
            self._append_results("-----\n")
            calc_text = f"Distancia = √({' + '.join(diff_sq_parts)}) = √({sum_sq:.4f})\n\n"
            self._append_results(calc_text)
            
            self._append_results("Resultado:\n")
            self._append_results("--------\n")
            self._append_results(f"{dist:.4f}\n\n")
        
        self._append_results("="*70 + "\n\n")
        
        # Seleccionar k vecinos más cercanos
        k_neighbors = distances[:k]
        
        # Decisión final
        algo_label = "KNN PONDERADO" if self.use_weighted else "k-NN"
        self._append_results(f"--- DECISIÓN FINAL PARA {instance_name} ({algo_label}, k={k}) ---\n")
        
        if self.use_weighted:
            # KNN Ponderado: calcular pesos (1/d²)
            self._append_results("\n--- CÁLCULO DE PESOS (1/d²) ---\n")
            weights = []
            for neighbor in k_neighbors:
                dist = neighbor['distance']
                if dist == 0:
                    weight = float('inf')
                else:
                    weight = 1.0 / (dist ** 2)
                weights.append(weight)
                idx = neighbor['index']
                clase = neighbor['point']['clase']
                
                self._append_results(f"P{idx} (Clase={clase}, d={dist:.4f}):\n")
                self._append_results(f"  Formula: Peso = 1 / d²\n")
                self._append_results(f"  Reemplazo: Peso = 1 / ({dist:.4f})²\n")
                self._append_results(f"  Calculo: Peso = 1 / {dist**2:.6f}\n")
                self._append_results(f"  Resultado: Peso = {weight:.6f}\n\n")
            
            # Calcular puntuaciones ponderadas por clase
            class_scores = Counter()
            for i, neighbor in enumerate(k_neighbors):
                clase = neighbor['point']['clase']
                class_scores[clase] += weights[i]
            
            # Mostrar vecinos más cercanos con pesos
            self._append_results("\n" + "="*70 + "\n\n")
            self._append_results("CÁLCULO DE PUNTUACIONES PONDERADAS POR CLASE\n")
            self._append_results("="*70 + "\n\n")
            self._append_results(f"--- VECINOS Y PESOS (k={k}) ---\n")
            for i, neighbor in enumerate(k_neighbors):
                idx = neighbor['index']
                clase = neighbor['point']['clase']
                weight = weights[i]
                self._append_results(f"P{idx} (Clase={clase}): Peso = {weight:.6f}\n")
            
            # Mostrar puntuaciones por clase con cálculo detallado
            self._append_results("\n")
            for clase in sorted(class_scores.keys()):
                self._append_results(f"--- PUNTUACIÓN CLASE {clase} ---\n")
                self._append_results("\nFormula:\n")
                self._append_results("---------\n")
                self._append_results(f"Puntuación(C{clase}) = Suma de Pesos de los Vecinos de Clase {clase}\n\n")
                
                # Encontrar todos los vecinos de esta clase
                clase_neighbors = []
                for i, neighbor in enumerate(k_neighbors):
                    if neighbor['point']['clase'] == clase:
                        clase_neighbors.append((i, neighbor['index'], weights[i]))
                
                # Construir reemplazo
                reemplazo_parts = []
                for i, idx, weight in clase_neighbors:
                    reemplazo_parts.append(f"Peso(P{idx})")
                
                self._append_results("Reemplazo:\n")
                self._append_results("-----------\n")
                if len(reemplazo_parts) == 1:
                    self._append_results(f"Puntuación(C{clase}) = {reemplazo_parts[0]}\n\n")
                else:
                    reemplazo_str = " + ".join(reemplazo_parts)
                    self._append_results(f"Puntuación(C{clase}) = {reemplazo_str}\n\n")
                
                # Construir cálculo paso a paso
                calculo_parts = []
                for i, idx, weight in clase_neighbors:
                    calculo_parts.append(f"{weight:.6f}")
                
                self._append_results("Calculo:\n")
                self._append_results("-----\n")
                if len(calculo_parts) == 1:
                    self._append_results(f"Puntuación(C{clase}) = {calculo_parts[0]}\n\n")
                else:
                    calculo_str = " + ".join(calculo_parts)
                    total = class_scores[clase]
                    self._append_results(f"Puntuación(C{clase}) = {calculo_str}\n\n")
                
                self._append_results("Resultado:\n")
                self._append_results("--------\n")
                self._append_results(f"{class_scores[clase]:.6f}\n\n")
            
            # Decisión final
            self._append_results("="*70 + "\n")
            predicted_class = class_scores.most_common(1)[0][0]
            self._append_results(f"\n--- DECISIÓN FINAL PARA {instance_name} (KNN PONDERADO, k={k}) ---\n")
            self._append_results(f"Clase Asignada: {predicted_class}\n")
            self._append_results(f"Razón: Mayor puntuación ponderada ({class_scores[predicted_class]:.6f})\n")
        else:
            # KNN Normal: votación simple
            # Mostrar vecinos más cercanos
            neighbors_str_parts = []
            for neighbor in k_neighbors:
                idx = neighbor['index']
                clase = neighbor['point']['clase']
                neighbors_str_parts.append(f"P{idx}({clase})")
            self._append_results(f"Vecinos Más Cercanos: {', '.join(neighbors_str_parts)}\n")
            
            # Contar votos por clase
            class_votes = Counter([neighbor['point']['clase'] for neighbor in k_neighbors])
            
            # Mostrar votos
            for clase in sorted(class_votes.keys()):
                self._append_results(f"Votos Clase {clase}: {class_votes[clase]}\n")
            
            # Decisión final
            predicted_class = class_votes.most_common(1)[0][0]
            self._append_results(f"\nClase Asignada: {predicted_class}\n")
            self._append_results(f"Razón: Mayoría de votos ({class_votes[predicted_class]}/{k})\n")
        
        self._append_results("\n" + "="*70 + "\n\n")
    
    def optimize_k(self):
        """Optimiza k mediante validación cruzada LOOCV con formato detallado."""
        self.results_text.delete("1.0", tk.END)
        
        try:
            self._update_data()
            
            if not self.training_data:
                messagebox.showwarning("Advertencia", "Ingrese datos de entrenamiento primero.")
                return
            
            if len(self.training_data) < 2:
                messagebox.showwarning("Advertencia", "Se necesitan al menos 2 puntos de entrenamiento para LOOCV.")
                return
            
            total = len(self.training_data)
            
            # Encabezado
            self._append_results("="*70 + "\n")
            self._append_results("OPTIMIZACIÓN DE k MEDIANTE VALIDACIÓN CRUZADA LOOCV\n")
            self._append_results("="*70 + "\n\n")
            
            # Configuración
            dim_label = f"R{self.num_dimensions}"
            self._append_results("--- CONFIGURACIÓN ---\n")
            dim_names = ', '.join([f'x{d}' for d in range(1, self.num_dimensions + 1)])
            self._append_results(f"Datos de Entrenamiento (Punto, {dim_names}, Clase):\n")
            
            # Mostrar datos de entrenamiento en formato compacto
            training_str_parts = []
            for i, train_point in enumerate(self.training_data, 1):
                coords = []
                for d in range(1, self.num_dimensions + 1):
                    coord_key = f'x{d}'
                    if coord_key in train_point:
                        coords.append(str(train_point[coord_key]))
                coords_str = ", ".join(coords)
                training_str_parts.append(f"P{i}: ({coords_str}, {train_point['clase']})")
            
            # Agrupar en líneas de 2 puntos (porque ahora pueden tener más dimensiones)
            for i in range(0, len(training_str_parts), 2):
                line_parts = training_str_parts[i:i+2]
                self._append_results(" | ".join(line_parts) + "\n")
            
            self._append_results(f"\nDimensiones: {dim_label}\n")
            
            self._append_results("\nMétodo: Validación Cruzada Leave-One-Out (LOOCV).\n")
            self._append_results(f"Total de Ejemplos (N): {total}\n")
            self._append_results("="*70 + "\n\n")
            
            # Probar diferentes valores de k
            max_k = min(total, 15)  # Limitar k máximo
            k_values = [i for i in range(1, max_k + 1) if i % 2 == 1]  # Solo k impares
            
            if not k_values:
                k_values = [1]
            
            results_table = []
            
            for k in k_values:
                self._append_results(f"--- CÁLCULO DETALLADO DE TASA DE ERROR PARA K={k} ---\n\n")
                
                if k == 1:
                    self._append_results("Paso: Por cada punto P_i, se encuentra el 1NN entre los N-1 restantes y se clasifica.\n\n")
                else:
                    self._append_results(f"Paso: Por cada punto P_i, se encuentran los {k}NN entre los N-1 restantes y se clasifica por mayoría.\n\n")
                
                self._append_results("Formula:\n")
                self._append_results("---------\n")
                if k == 1:
                    self._append_results("Tasa de Error (k) = (Clasificaciones Incorrectas) / N\n\n")
                else:
                    self._append_results("Predicción_i = Moda(Clases de kNN)\n")
                    self._append_results("Tasa de Error (k) = (Clasificaciones Incorrectas) / N\n\n")
                
                self._append_results("Reemplazo:\n")
                self._append_results("-----------\n")
                
                incorrect = 0
                evaluation_details = []
                
                # LOOCV: dejar cada punto fuera una vez
                for test_idx in range(total):
                    # Crear conjunto de entrenamiento sin el punto de prueba
                    test_point = self.training_data[test_idx]
                    true_class = test_point['clase']
                    test_point_idx = test_idx + 1
                    
                    # Calcular distancias a todos los puntos de entrenamiento (excluyendo el de prueba)
                    distances = []
                    for i in range(total):
                        if i != test_idx:
                            train_point = self.training_data[i]
                            dist = self._euclidean_distance(test_point, train_point)
                            distances.append({
                                'index': i + 1,  # Índice original (1-based)
                                'point': train_point,
                                'distance': dist
                            })
                    
                    # Ordenar por distancia
                    distances.sort(key=lambda x: x['distance'])
                    
                    # Seleccionar k vecinos más cercanos
                    k_neighbors = distances[:k]
                    
                    # Contar votos
                    class_votes = Counter([neighbor['point']['clase'] for neighbor in k_neighbors])
                    predicted_class = class_votes.most_common(1)[0][0]
                    
                    # Verificar si la predicción es correcta
                    is_correct = (predicted_class == true_class)
                    if not is_correct:
                        incorrect += 1
                    
                    # Construir detalles de evaluación
                    if k == 1:
                        neighbor = k_neighbors[0]
                        eval_text = f"Evaluar P{test_point_idx}(Clase={true_class}). 1NN (P{neighbor['index']}): Predicción: {predicted_class}. ({'OK' if is_correct else 'ERROR'})\n"
                        evaluation_details.append(eval_text)
                    else:
                        # Mostrar tabla de distancias
                        dist_str_parts = []
                        for dist_info in distances:
                            dist_str_parts.append(f"P{dist_info['index']}({dist_info['distance']:.2f})")
                        dist_table = ", ".join(dist_str_parts)
                        
                        # Mostrar kNN ordenados
                        nn_str_parts = []
                        for neighbor in k_neighbors:
                            nn_str_parts.append(f"P{neighbor['index']}({neighbor['point']['clase']})")
                        nn_list = ", ".join(nn_str_parts)
                        
                        # Mostrar votos
                        votes_str_parts = []
                        for clase in sorted(class_votes.keys()):
                            votes_str_parts.append(f"{class_votes[clase]} Clase {clase}")
                        votes_str = " y ".join(votes_str_parts)
                        
                        eval_text = f"Punto de Prueba: P{test_point_idx}(Clase={true_class})\n"
                        eval_text += f"Tabla de Distancias (a P{test_point_idx}): {dist_table}\n"
                        eval_text += f"{k}NN (Ordenados): {nn_list}. Votos: {votes_str} -> Predicción: {predicted_class} ({'OK' if is_correct else 'ERROR'})\n\n"
                        evaluation_details.append(eval_text)
                
                # Mostrar todas las evaluaciones
                for eval_text in evaluation_details:
                    self._append_results(eval_text)
                
                self._append_results("\nCalculo:\n")
                self._append_results("-----\n")
                self._append_results(f"Clasificaciones Incorrectas = {incorrect}\n\n")
                
                self._append_results("Resultado:\n")
                self._append_results("--------\n")
                error_rate = incorrect / total
                self._append_results(f"Tasa de Error (k={k}) = {incorrect} / {total} = {error_rate:.4f}\n\n")
                
                self._append_results("="*70 + "\n\n")
                
                results_table.append({
                    'k': k,
                    'incorrect': incorrect,
                    'error_rate': error_rate,
                    'total': total
                })
            
            # Conclusión
            self._append_results("--- CONCLUSIÓN K ÓPTIMO ---\n")
            self._append_results("Tabla de Resultados:\n")
            for result in results_table:
                self._append_results(f"k={result['k']}: Error={result['error_rate']:.4f}\n")
            
            self._append_results("\n")
            
            # Encontrar k óptimo (menor tasa de error)
            best_result = min(results_table, key=lambda x: x['error_rate'])
            optimal_ks = [r['k'] for r in results_table if r['error_rate'] == best_result['error_rate']]
            
            if len(optimal_ks) == 1:
                self._append_results(f"K Óptimo: {optimal_ks[0]}\n")
            else:
                self._append_results(f"K Óptimo: {', '.join(map(str, optimal_ks))}\n")
            
            self._append_results(f"Tasa de Error Mínima: {best_result['error_rate']:.4f}\n")
            
            # Explicación mejorada
            if len(optimal_ks) > 1:
                self._append_results(f"\nExplicación: Los valores **k={', '.join(map(str, optimal_ks))}** minimizan la tasa de error con un {best_result['error_rate']*100:.0f}% de errores.")
                if 3 in optimal_ks:
                    self._append_results(" Se recomienda **k=3** como la opción más estable y robusta")
                self._append_results(".\n")
            else:
                self._append_results(f"\nExplicación: El valor **k={optimal_ks[0]}** minimiza la tasa de error con un {best_result['error_rate']*100:.0f}% de errores.\n")
            
            # Advertencia si hay k con error alto
            worst_k = max(results_table, key=lambda x: x['error_rate'])
            if worst_k['error_rate'] > best_result['error_rate'] and worst_k['error_rate'] > 0.5:
                self._append_results(f"Un valor de k mayor (como k={worst_k['k']}) puede ser demasiado sensible a la influencia de los puntos distantes, causando un sobreajuste o un suavizado excesivo que resulta en una tasa de error del {worst_k['error_rate']*100:.0f}%.\n")
            
        except Exception as e:
            import traceback
            messagebox.showerror("Error", f"Error en la optimización:\n{e}\n\n{traceback.format_exc()}")
    
    def save_exercise(self):
        """Guarda el ejercicio en formato JSON."""
        try:
            self._update_data()
            
            if not self.training_data:
                messagebox.showwarning("Advertencia", "No hay datos para guardar. Configure datos de entrenamiento primero.")
                return
            
            filename = filedialog.asksaveasfilename(
                defaultextension=".json",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
                parent=self.window
            )
            
            if filename:
                exercise_data = {
                    "nombre_ejercicio": f"Clasificacion_R{self.num_dimensions}_KNN",
                    "k_inicial": self.k_initial,
                    "num_dimensions": self.num_dimensions,
                    "use_weighted": self.use_weighted,
                    "datos_entrenamiento": self.training_data,
                    "instancias_a_clasificar": self.instances_to_classify
                }
                
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(exercise_data, f, indent=2, ensure_ascii=False)
                
                messagebox.showinfo("Éxito", f"Ejercicio guardado en:\n{filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Error al guardar ejercicio:\n{e}")

    def _collect_exercise_data(self):
        """Construye la configuración completa del ejercicio para guardarlo o crear un ejemplo."""
        self._update_data()

        if not self.training_data:
            raise ValueError("No hay datos de entrenamiento registrados.")
        if not self.instances_to_classify:
            raise ValueError("No hay instancias para clasificar.")

        return {
            "nombre_ejercicio": f"Clasificacion_R{self.num_dimensions}_KNN",
            "k_inicial": self.k_initial,
            "num_dimensions": self.num_dimensions,
            "use_weighted": self.use_weighted,
            "datos_entrenamiento": deepcopy(self.training_data),
            "instancias_a_clasificar": deepcopy(self.instances_to_classify),
        }

    def save_as_example(self):
        """Guarda el ejercicio actual como un ejemplo reutilizable."""
        try:
            exercise_data = self._collect_exercise_data()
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
            "key": f"user_knn_{uuid.uuid4().hex[:8]}",
            "title": title,
            "description": description or "Ejercicio guardado desde la vista k-NN.",
            "data": exercise_data,
        }

        try:
            add_example("knn", example)
            messagebox.showinfo("Ejemplo guardado", "El ejercicio se añadió a los ejemplos disponibles.")
        except Exception as err:
            messagebox.showerror("Error", f"No se pudo guardar el ejemplo:\n{err}")
    
    def _apply_exercise_data(self, exercise_data):
        """Carga la información de un ejercicio en la UI."""
        # Primero configurar dimensiones y tipo (esto debe hacerse antes de configurar datos)
        if 'num_dimensions' in exercise_data:
            self.dimensions_var.set(str(exercise_data['num_dimensions']))
            self.num_dimensions = exercise_data['num_dimensions']
        
        if 'use_weighted' in exercise_data:
            self.weighted_var.set(exercise_data['use_weighted'])
            self.use_weighted = exercise_data['use_weighted']
            # Asegurar que los campos se reconfiguran si cambió el tipo
            if hasattr(self, 'training_vars') and self.training_vars:
                self._setup_training_data()
            if hasattr(self, 'instance_vars') and self.instance_vars:
                self._setup_instances()
        
        if 'k_inicial' in exercise_data:
            self.k_var.set(str(exercise_data['k_inicial']))
            self.k_initial = exercise_data['k_inicial']
        
        # Configurar datos de entrenamiento
        if 'datos_entrenamiento' in exercise_data:
            training_data = exercise_data['datos_entrenamiento']
            self.num_training_var.set(str(len(training_data)))
            self._setup_training_data()
            for i, point in enumerate(training_data, 1):
                if i in self.training_vars:
                    for d in range(1, self.num_dimensions + 1):
                        coord_key = f'x{d}'
                        if coord_key in self.training_vars[i] and coord_key in point:
                            self.training_vars[i][coord_key].set(str(point[coord_key]))
                    if 'clase' in self.training_vars[i] and 'clase' in point:
                        # Convertir clase a string si viene como número
                        clase_val = point['clase']
                        if isinstance(clase_val, (int, float)):
                            clase_val = str(int(clase_val))
                        else:
                            clase_val = str(clase_val)
                        self.training_vars[i]['clase'].set(clase_val)
        
        # Configurar instancias a clasificar
        if 'instancias_a_clasificar' in exercise_data:
            instances = exercise_data['instancias_a_clasificar']
            self.num_instances_var.set(str(len(instances)))
            self._setup_instances()
            for i, instance in enumerate(instances, 1):
                if i in self.instance_vars:
                    if 'nombre' in self.instance_vars[i] and 'nombre' in instance:
                        self.instance_vars[i]['nombre'].set(str(instance['nombre']))
                    for d in range(1, self.num_dimensions + 1):
                        coord_key = f'x{d}'
                        if coord_key in self.instance_vars[i] and coord_key in instance:
                            self.instance_vars[i][coord_key].set(str(instance[coord_key]))
        
        self._update_scroll()

    def load_exercise(self):
        """Carga un ejercicio desde un archivo JSON."""
        try:
            filename = filedialog.askopenfilename(
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
                parent=self.window
            )
            
            if filename:
                with open(filename, 'r', encoding='utf-8') as f:
                    exercise_data = json.load(f)
                
                self._apply_exercise_data(exercise_data)
                messagebox.showinfo("Éxito", f"Ejercicio cargado desde:\n{filename}")
                
        except Exception as e:
            import traceback
            messagebox.showerror("Error", f"Error al cargar ejercicio:\n{e}\n\n{traceback.format_exc()}")

    def open_examples(self):
        """Abre los ejemplos guiados de kNN."""
        ExampleSelectorDialog(
            self.window,
            "knn",
            self._apply_exercise_data,
            validator=self._validate_example_data,
        )

    def open_theory(self):
        """Muestra las notas teóricas de kNN."""
        open_theory_dialog(self.window, "knn")

    def _validate_example_data(self, data):
        required_fields = ['datos_entrenamiento', 'instancias_a_clasificar', 'k_inicial', 'num_dimensions']
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Falta el campo '{field}' en el ejemplo.")
        if not data['datos_entrenamiento']:
            raise ValueError("El ejemplo no contiene datos de entrenamiento.")
        if not data['instancias_a_clasificar']:
            raise ValueError("El ejemplo no incluye instancias para clasificar.")
    
    def clear_all(self):
        """Limpia todos los datos y resultados."""
        self.results_text.delete("1.0", tk.END)
        self.num_training_var.set("0")
        self.num_instances_var.set("0")
        self.k_var.set("3")
        
        for widget in self.training_data_frame.winfo_children():
            widget.destroy()
        for widget in self.instances_data_frame.winfo_children():
            widget.destroy()
        
        self.training_vars = {}
        self.instance_vars = {}
        self.training_data = []
        self.instances_to_classify = []
    
    def _append_results(self, text):
        """Agrega texto a los resultados, formateando fórmulas matemáticas."""
        # Formatear texto matemático con símbolos Unicode mejorados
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


def open_knn_view(master):
    """Helper para abrir la vista desde el menú principal."""
    return KNNView(master)


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    KNNView(root)
    root.mainloop()

