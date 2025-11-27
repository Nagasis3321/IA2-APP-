"""
Vista de Diseño Visual para MLP - Solo Construcción
Permite diseñar la red visualmente sin cálculos.
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, scrolledtext
import json
import uuid
from copy import deepcopy

from Common.example_data import add_example
from Common.example_selector import ExampleSelectorDialog
from Common.theory_dialog import open_theory_dialog


class Neuron:
    """Representa una neurona en el canvas."""
    
    def __init__(self, canvas, x, y, neuron_type, name, radius=30):
        self.canvas = canvas
        self.x = x  # Coordenadas originales (sin zoom)
        self.y = y
        self.type = neuron_type  # 'input', 'hidden', 'output'
        self.name = name
        self.radius = radius
        self.connections = []  # Lista de conexiones salientes
        self.connections_incoming = []  # Lista de conexiones entrantes
        self.activation = "Lineal"  # Función de activación
        self.id = None
        self.text_id = None
        self.draw()
    
    def draw(self, zoom=1.0, offset_x=0, offset_y=0):
        """Dibuja la neurona en el canvas con zoom y offset."""
        colors = {
            'input': '#4CAF50',      # Verde
            'hidden': '#2196F3',     # Azul
            'output': '#FF9800'       # Naranja
        }
        
        color = colors.get(self.type, '#9E9E9E')
        
        # Aplicar zoom y offset
        x = self.x * zoom + offset_x
        y = self.y * zoom + offset_y
        r = self.radius * zoom
        
        # Eliminar elementos anteriores si existen
        if self.id:
            self.canvas.delete(self.id)
        if self.text_id:
            self.canvas.delete(self.text_id)
        
        # Dibujar círculo
        self.id = self.canvas.create_oval(
            x - r, y - r,
            x + r, y + r,
            fill=color, outline='black', width=2, tags='neuron'
        )
        
        # Dibujar texto
        self.text_id = self.canvas.create_text(
            x, y, text=self.name,
            fill='white', font=('Arial', int(11*zoom), 'bold'), tags='neuron'
        )
    
    def move(self, x, y):
        """Mueve la neurona a una nueva posición (coordenadas originales)."""
        self.x = x
        self.y = y
        
        # Redibujar la neurona y todas sus conexiones
        self.redraw_all()
    
    def redraw_all(self):
        """Redibuja esta neurona y todas sus conexiones."""
        # Obtener zoom y offset del canvas
        zoom = getattr(self.canvas, '_zoom_level', 1.0)
        offset_x = getattr(self.canvas, '_offset_x', 0)
        offset_y = getattr(self.canvas, '_offset_y', 0)
        
        self.draw(zoom, offset_x, offset_y)
        
        # Redibujar todas las conexiones relacionadas
        for conn in self.connections:
            conn.redraw()
        for conn in self.connections_incoming:
            conn.redraw()
    
    def get_position(self):
        """Retorna la posición de la neurona (coordenadas originales)."""
        return (self.x, self.y)
    
    def delete(self):
        """Elimina la neurona del canvas."""
        if self.id:
            self.canvas.delete(self.id)
        if self.text_id:
            self.canvas.delete(self.text_id)
        
        # Eliminar conexiones
        for conn in self.connections[:]:
            conn.delete()
        for conn in self.connections_incoming[:]:
            conn.delete()


class Connection:
    """Representa una conexión entre dos neuronas."""
    
    def __init__(self, canvas, from_neuron, to_neuron, weight=0.5):
        self.canvas = canvas
        self.from_neuron = from_neuron
        self.to_neuron = to_neuron
        # Si es conexión oculta->salida, peso fijo = 1.0 (sin peso)
        if from_neuron.type == 'hidden' and to_neuron.type == 'output':
            self.weight = 1.0
            self.has_weight = False  # No tiene peso, es directo
        else:
            self.weight = weight
            self.has_weight = True
        self.line_id = None
        self.text_id = None
        self.from_neuron.connections.append(self)
        self.to_neuron.connections_incoming.append(self)
        self.draw()
    
    def draw(self):
        """Dibuja la conexión en el canvas."""
        # Obtener zoom y offset
        zoom = getattr(self.canvas, '_zoom_level', 1.0)
        offset_x = getattr(self.canvas, '_offset_x', 0)
        offset_y = getattr(self.canvas, '_offset_y', 0)
        
        x1, y1 = self.from_neuron.get_position()
        x2, y2 = self.to_neuron.get_position()
        
        # Aplicar zoom y offset
        x1 = x1 * zoom + offset_x
        y1 = y1 * zoom + offset_y
        x2 = x2 * zoom + offset_x
        y2 = y2 * zoom + offset_y
        
        # Calcular punto medio para el texto
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        
        # Eliminar elementos anteriores si existen
        if self.line_id:
            self.canvas.delete(self.line_id)
        if self.text_id:
            self.canvas.delete(self.text_id)
        
        # Dibujar línea
        line_color = 'blue' if not self.has_weight else 'gray'
        line_width = max(1, int(3 * zoom)) if not self.has_weight else max(1, int(2 * zoom))
        self.line_id = self.canvas.create_line(
            x1, y1, x2, y2,
            fill=line_color, width=line_width, arrow=tk.LAST, tags='connection'
        )
        
        # Dibujar peso solo si tiene peso
        if self.has_weight:
            self.text_id = self.canvas.create_text(
                mid_x, mid_y - 10,
                text=f"{self.weight:.2f}",
                fill='black', font=('Arial', max(8, int(9*zoom))), tags='connection'
            )
        else:
            # Para conexiones sin peso, mostrar que es directo
            self.text_id = self.canvas.create_text(
                mid_x, mid_y - 10,
                text="→",
                fill='blue', font=('Arial', max(10, int(12*zoom)), 'bold'), tags='connection'
            )
    
    def redraw(self):
        """Redibuja la conexión."""
        self.draw()
    
    def update_position(self):
        """Actualiza la posición de la conexión (alias para redraw)."""
        self.redraw()
    
    def set_weight(self, weight):
        """Establece el peso de la conexión."""
        # No permitir cambiar peso si es conexión oculta->salida
        if not self.has_weight:
            return
        self.weight = weight
        self.redraw()
    
    def delete(self):
        """Elimina la conexión del canvas."""
        if self.line_id:
            self.canvas.delete(self.line_id)
            self.line_id = None
        if self.text_id:
            self.canvas.delete(self.text_id)
            self.text_id = None
        if self in self.from_neuron.connections:
            self.from_neuron.connections.remove(self)
        if self in self.to_neuron.connections_incoming:
            self.to_neuron.connections_incoming.remove(self)


class MLPDesignView:
    """Vista de diseño visual para MLP - Solo construcción."""
    
    def __init__(self, master):
        self.master = master
        self.window = tk.Toplevel(master)
        self.window.title("Diseño Visual MLP - Construcción de Red")
        from Common.window_utils import maximize_window, set_discreet_icon
        maximize_window(self.window)
        set_discreet_icon(self.window)
        self.window.minsize(1600, 900)
        
        self.canvas = None
        self.neurons = []
        self.connections = []
        self.selected_neuron = None
        self.dragging = False
        self.connection_mode = False
        self.connection_start = None
        
        # Variables para zoom y pan
        self.zoom_level = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.pan_start_x = 0
        self.pan_start_y = 0
        self.panning = False
        
        # Variables para datos
        self.input_values = {}  # {neuron_name: StringVar}
        self.target_values = {}  # {neuron_name: StringVar}
        self.connection_weights = {}  # {connection_id: StringVar}
        self.learning_rate_var = tk.StringVar(value="0.5")  # Tasa de aprendizaje
        
        self._setup_ui()
        self._setup_canvas_events()
    
    def _setup_ui(self):
        """Configura la interfaz de usuario."""
        # Frame principal vertical
        main_frame = ttk.Frame(self.window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Panel superior horizontal
        top_paned = ttk.PanedWindow(main_frame, orient=tk.HORIZONTAL)
        top_paned.pack(fill=tk.BOTH, expand=True)
        
        # Panel izquierdo: Creación y configuración
        left_panel = ttk.Frame(top_paned)
        top_paned.add(left_panel, weight=1)
        self._setup_left_panel(left_panel)
        
        # Panel centro: Estructura de la red
        center_panel = ttk.Frame(top_paned)
        top_paned.add(center_panel, weight=2)
        self._setup_center_panel(center_panel)
        
        # Panel derecho: Pesos, entradas y salidas
        right_panel = ttk.Frame(top_paned)
        top_paned.add(right_panel, weight=1)
        self._setup_right_panel(right_panel)
        
        # Panel inferior: Canvas de diseño
        bottom_panel = ttk.LabelFrame(main_frame, text="Canvas de Diseño (Rueda: Zoom, Ctrl+Click: Pan)", padding=5)
        bottom_panel.pack(fill=tk.BOTH, expand=True, pady=(5, 0))
        self._setup_canvas_panel(bottom_panel)
    
    def _setup_left_panel(self, parent):
        """Panel izquierdo: Creación de neuronas y configuración."""
        # Frame con scroll - mejorado con scrollbar visible
        scroll_frame = ttk.Frame(parent)
        scroll_frame.pack(fill=tk.BOTH, expand=True)
        
        left_canvas = tk.Canvas(scroll_frame, bg='white', highlightthickness=0)
        left_scrollbar = ttk.Scrollbar(scroll_frame, orient="vertical", command=left_canvas.yview)
        left_scrollable = ttk.Frame(left_canvas)
        
        def configure_scroll_region(event=None):
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))
        
        left_scrollable.bind("<Configure>", configure_scroll_region)
        
        left_canvas.create_window((0, 0), window=left_scrollable, anchor="nw")
        left_canvas.configure(yscrollcommand=left_scrollbar.set)
        
        def on_canvas_configure(event):
            # Ajustar el ancho del frame scrollable al ancho del canvas
            canvas_width = event.width
            # Buscar la ventana del frame scrollable
            items = left_canvas.find_all()
            if items:
                left_canvas.itemconfig(items[0], width=canvas_width)
        
        left_canvas.bind('<Configure>', on_canvas_configure)
        
        left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Agregar neuronas
        add_frame = ttk.LabelFrame(left_scrollable, text="Agregar Neuronas", padding=10)
        add_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Button(add_frame, text="➕ Entrada (X)", command=self.add_input_neuron).pack(fill=tk.X, pady=2)
        ttk.Button(add_frame, text="➕ Oculta (O)", command=self.add_hidden_neuron).pack(fill=tk.X, pady=2)
        ttk.Button(add_frame, text="➕ Salida (S)", command=self.add_output_neuron).pack(fill=tk.X, pady=2)
        
        # Conexiones
        conn_frame = ttk.LabelFrame(left_scrollable, text="Conexiones", padding=10)
        conn_frame.pack(fill=tk.X, pady=5, padx=5)
        
        self.connect_btn = ttk.Button(conn_frame, text="🔗 Conectar", command=self.toggle_connection_mode)
        self.connect_btn.pack(fill=tk.X, pady=2)
        ttk.Button(conn_frame, text="❌ Eliminar Conexión", command=self.delete_connection_mode).pack(fill=tk.X, pady=2)
        
        # Configuración de neuronas seleccionadas
        config_frame = ttk.LabelFrame(left_scrollable, text="Configuración de Neurona (Selecciona una neurona)", padding=10)
        config_frame.pack(fill=tk.X, pady=5, padx=5)
        
        self.activation_var = tk.StringVar(value="Lineal")
        ttk.Label(config_frame, text="Función de Activación (solo ocultas):").pack(anchor=tk.W, pady=2)
        ttk.Radiobutton(config_frame, text="Lineal", variable=self.activation_var, value="Lineal",
                       command=self.apply_activation_to_selected).pack(anchor=tk.W, padx=20)
        ttk.Radiobutton(config_frame, text="Sigmoidal", variable=self.activation_var, value="Sigmoidal",
                       command=self.apply_activation_to_selected).pack(anchor=tk.W, padx=20)
        
        # Tasa de aprendizaje
        learning_rate_frame = ttk.LabelFrame(left_scrollable, text="Tasa de Aprendizaje (c)", padding=10)
        learning_rate_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Label(learning_rate_frame, text="Valor:").pack(anchor=tk.W, pady=2)
        learning_rate_entry = ttk.Entry(learning_rate_frame, textvariable=self.learning_rate_var, width=15)
        learning_rate_entry.pack(anchor=tk.W, padx=20, pady=2)
        ttk.Label(learning_rate_frame, text="(Ejemplo: 0.5, 0.8, 1.0)", font=('Arial', 8)).pack(anchor=tk.W, padx=20)
        
        # Gestión
        manage_frame = ttk.LabelFrame(left_scrollable, text="Gestión", padding=10)
        manage_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Button(manage_frame, text="🗑️ Eliminar Seleccionado", command=self.delete_selected).pack(fill=tk.X, pady=2)
        ttk.Button(manage_frame, text="🗑️ Limpiar Todo", command=self.clear_canvas).pack(fill=tk.X, pady=2)
        ttk.Button(manage_frame, text="📘 Ejemplos de Redes", command=self.open_examples).pack(fill=tk.X, pady=2)
        ttk.Button(manage_frame, text="⭐ Guardar como ejemplo", command=self.save_as_example).pack(fill=tk.X, pady=2)
        ttk.Button(manage_frame, text="💾 Guardar Red", command=self.save_network).pack(fill=tk.X, pady=2)
        ttk.Button(manage_frame, text="📂 Cargar Red", command=self.load_network).pack(fill=tk.X, pady=2)
        ttk.Button(manage_frame, text="▶ Abrir Vista de Cálculo", command=self.open_calculation_view).pack(fill=tk.X, pady=2)
        ttk.Button(manage_frame, text="📖 Apuntes / Teoría", command=self.open_theory).pack(fill=tk.X, pady=2)
        
        # Bind mousewheel
        def _on_mousewheel(event):
            try:
                left_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
            except:
                pass
        left_canvas.bind("<MouseWheel>", _on_mousewheel)
    
    def _setup_center_panel(self, parent):
        """Panel centro: Estructura de la red."""
        structure_frame = ttk.LabelFrame(parent, text="Estructura de la Red", padding=10)
        structure_frame.pack(fill=tk.BOTH, expand=True)
        
        self.structure_text = scrolledtext.ScrolledText(structure_frame, wrap=tk.WORD, font=('Courier', 9))
        self.structure_text.pack(fill=tk.BOTH, expand=True)
        
        btn_frame = ttk.Frame(structure_frame)
        btn_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(btn_frame, text="🔄 Actualizar", command=self.update_structure).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="📋 Copiar", command=self.copy_structure).pack(side=tk.LEFT, padx=2)
    
    def _setup_right_panel(self, parent):
        """Panel derecho: Pesos, entradas y salidas."""
        # Frame con scroll mejorado
        scroll_frame = ttk.Frame(parent)
        scroll_frame.pack(fill=tk.BOTH, expand=True)
        
        right_canvas = tk.Canvas(scroll_frame, bg='white', highlightthickness=0)
        right_scrollbar = ttk.Scrollbar(scroll_frame, orient="vertical", command=right_canvas.yview)
        right_scrollable = ttk.Frame(right_canvas)
        
        def configure_scroll_region(event=None):
            right_canvas.configure(scrollregion=right_canvas.bbox("all"))
        
        right_scrollable.bind("<Configure>", configure_scroll_region)
        
        right_canvas.create_window((0, 0), window=right_scrollable, anchor="nw")
        right_canvas.configure(yscrollcommand=right_scrollbar.set)
        
        def on_canvas_configure(event):
            # Ajustar el ancho del frame scrollable al ancho del canvas
            canvas_width = event.width
            items = right_canvas.find_all()
            if items:
                right_canvas.itemconfig(items[0], width=canvas_width)
        
        right_canvas.bind('<Configure>', on_canvas_configure)
        
        right_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        right_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Guardar referencia para actualizar scroll
        self.right_canvas = right_canvas
        self.right_scrollable = right_scrollable
        
        # Botón para actualizar campos
        ttk.Button(right_scrollable, text="🔄 Actualizar Campos", command=self.update_data_fields).pack(fill=tk.X, pady=5, padx=5)
        
        # Pesos de conexiones
        self.weights_frame = ttk.LabelFrame(right_scrollable, text="Pesos de Conexiones", padding=5)
        self.weights_frame.pack(fill=tk.X, pady=5, padx=5)
        
        # Valores de entrada
        self.inputs_frame = ttk.LabelFrame(right_scrollable, text="Valores de Entrada", padding=5)
        self.inputs_frame.pack(fill=tk.X, pady=5, padx=5)
        
        # Salidas esperadas
        self.targets_frame = ttk.LabelFrame(right_scrollable, text="Salidas Esperadas (Targets)", padding=5)
        self.targets_frame.pack(fill=tk.X, pady=5, padx=5)
        
        # Bind mousewheel
        def _on_mousewheel(event):
            try:
                right_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
            except:
                pass
        right_canvas.bind("<MouseWheel>", _on_mousewheel)
        right_scrollable.bind("<MouseWheel>", _on_mousewheel)
    
    def _setup_canvas_panel(self, parent):
        """Panel inferior: Canvas de diseño."""
        # Frame para controles de zoom y tamaño
        control_frame = ttk.Frame(parent)
        control_frame.pack(fill=tk.X, pady=2)
        
        zoom_frame = ttk.Frame(control_frame)
        zoom_frame.pack(side=tk.LEFT, padx=5)
        
        ttk.Label(zoom_frame, text="Zoom:").pack(side=tk.LEFT, padx=2)
        ttk.Button(zoom_frame, text="➕", command=lambda: self.zoom_canvas(1.2), width=3).pack(side=tk.LEFT, padx=2)
        ttk.Button(zoom_frame, text="➖", command=lambda: self.zoom_canvas(0.8), width=3).pack(side=tk.LEFT, padx=2)
        ttk.Button(zoom_frame, text="🔍 Reset", command=self.reset_zoom, width=8).pack(side=tk.LEFT, padx=2)
        
        size_frame = ttk.Frame(control_frame)
        size_frame.pack(side=tk.LEFT, padx=5)
        
        ttk.Label(size_frame, text="Tamaño Canvas:").pack(side=tk.LEFT, padx=2)
        self.canvas_width_var = tk.StringVar(value="1200")
        self.canvas_height_var = tk.StringVar(value="400")
        ttk.Label(size_frame, text="Ancho:").pack(side=tk.LEFT, padx=2)
        ttk.Entry(size_frame, textvariable=self.canvas_width_var, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Label(size_frame, text="Alto:").pack(side=tk.LEFT, padx=2)
        ttk.Entry(size_frame, textvariable=self.canvas_height_var, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Button(size_frame, text="Aplicar", command=self.resize_canvas, width=8).pack(side=tk.LEFT, padx=2)
        
        # Frame para el canvas con scrollbars
        canvas_container = ttk.Frame(parent)
        canvas_container.pack(fill=tk.BOTH, expand=True)
        
        # Scrollbars
        h_scrollbar = ttk.Scrollbar(canvas_container, orient=tk.HORIZONTAL)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        
        v_scrollbar = ttk.Scrollbar(canvas_container, orient=tk.VERTICAL)
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.canvas = tk.Canvas(canvas_container, bg='white', width=1200, height=400,
                               xscrollcommand=h_scrollbar.set, yscrollcommand=v_scrollbar.set)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        h_scrollbar.config(command=self.canvas.xview)
        v_scrollbar.config(command=self.canvas.yview)
        
        # Inicializar atributos de zoom/pan en el canvas
        self.canvas._zoom_level = 1.0
        self.canvas._offset_x = 0
        self.canvas._offset_y = 0
    
    def resize_canvas(self):
        """Redimensiona el canvas según los valores ingresados."""
        try:
            width = int(self.canvas_width_var.get())
            height = int(self.canvas_height_var.get())
            if width < 200 or height < 200:
                return  # Tamaño mínimo
            self.canvas.config(width=width, height=height)
            self.redraw_all()
        except ValueError:
            pass  # Ignorar valores inválidos
    
    def _setup_canvas_events(self):
        """Configura los eventos del canvas."""
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.canvas.bind("<Button-3>", self.on_right_click)
        
        # Zoom con rueda del mouse
        self.canvas.bind("<MouseWheel>", self.on_mousewheel)
        # Pan con Ctrl + click izquierdo
        self.canvas.bind("<Control-Button-1>", self.on_pan_start)
        self.canvas.bind("<Control-B1-Motion>", self.on_pan_move)
        self.canvas.bind("<Control-ButtonRelease-1>", self.on_pan_end)
    
    def apply_activation_to_selected(self):
        """Aplica la función de activación seleccionada a la neurona seleccionada."""
        if self.selected_neuron:
            # Las neuronas de salida no tienen activación
            if self.selected_neuron.type == 'output':
                return
            self.selected_neuron.activation = self.activation_var.get()
            self.update_structure()
    
    def add_input_neuron(self):
        """Agrega una neurona de entrada."""
        x, y = 100, 150 + len([n for n in self.neurons if n.type == 'input']) * 80
        name = f"X{len([n for n in self.neurons if n.type == 'input']) + 1}"
        neuron = Neuron(self.canvas, x, y, 'input', name)
        self.neurons.append(neuron)
        neuron.redraw_all()
        self.update_structure()
        self.update_data_fields()
    
    def add_hidden_neuron(self):
        """Agrega una neurona oculta."""
        x, y = 400, 150 + len([n for n in self.neurons if n.type == 'hidden']) * 80
        name = f"O{len([n for n in self.neurons if n.type == 'hidden']) + 1}"
        neuron = Neuron(self.canvas, x, y, 'hidden', name)
        self.neurons.append(neuron)
        neuron.redraw_all()
        self.update_structure()
        self.update_data_fields()
    
    def add_output_neuron(self):
        """Agrega una neurona de salida."""
        x, y = 700, 150 + len([n for n in self.neurons if n.type == 'output']) * 80
        name = f"S{len([n for n in self.neurons if n.type == 'output']) + 1}"
        neuron = Neuron(self.canvas, x, y, 'output', name)
        neuron.activation = "N/A"  # Las salidas no tienen activación
        self.neurons.append(neuron)
        neuron.redraw_all()
        self.update_structure()
        self.update_data_fields()
    
    def toggle_connection_mode(self):
        """Activa/desactiva el modo de conexión."""
        self.connection_mode = not self.connection_mode
        if self.connection_mode:
            self.connect_btn.config(text="❌ Cancelar Conexión")
            self.delete_connection_mode_active = False
            # Si hay una neurona seleccionada, usarla como inicio
            if self.selected_neuron:
                self.connection_start = self.selected_neuron
        else:
            self.connect_btn.config(text="🔗 Conectar")
            self.connection_start = None
    
    def delete_connection_mode(self):
        """Activa modo de eliminación de conexiones."""
        self.delete_connection_mode_active = True
        self.connection_mode = False
        self.connect_btn.config(text="🔗 Conectar")
        # No mostrar mensaje, solo activar el modo
    
    def on_canvas_click(self, event):
        """Maneja el clic en el canvas."""
        # Convertir coordenadas de pantalla a coordenadas originales del canvas
        canvas_x = (event.x - self.offset_x) / self.zoom_level
        canvas_y = (event.y - self.offset_y) / self.zoom_level
        
        # Buscar neurona más cercana
        neuron = None
        min_dist = float('inf')
        for n in self.neurons:
            nx, ny = n.get_position()
            dist = ((canvas_x - nx)**2 + (canvas_y - ny)**2)**0.5
            if dist < n.radius and dist < min_dist:
                min_dist = dist
                neuron = n
        
        if neuron:
            if self.connection_mode:
                # Si hay una neurona seleccionada, usarla como inicio
                if self.selected_neuron and self.connection_start is None:
                    self.connection_start = self.selected_neuron
                
                if self.connection_start is None:
                    self.connection_start = neuron
                    # Seleccionar la neurona de inicio
                    self._select_neuron(neuron)
                else:
                    if self.connection_start != neuron:
                        # Verificar que no exista ya la conexión
                        exists = False
                        for conn in self.connections:
                            if conn.from_neuron == self.connection_start and conn.to_neuron == neuron:
                                exists = True
                                break
                        
                        if not exists:
                            # Crear conexión
                            weight = simpledialog.askfloat("Peso de Conexión", 
                                                          f"Peso de {self.connection_start.name} a {neuron.name}:",
                                                          initialvalue=0.5,
                                                          parent=self.window)
                            if weight is not None:
                                conn = Connection(self.canvas, self.connection_start, neuron, weight)
                                self.connections.append(conn)
                                self.update_structure()
                                self.update_data_fields()
                        # No mostrar mensaje de error, solo continuar
                        self.connection_start = None
                        self.toggle_connection_mode()
                    else:
                        self.connection_start = None
                        self.toggle_connection_mode()
                # Seleccionar la neurona actual
                self._select_neuron(neuron)
            else:
                # Seleccionar neurona
                self._select_neuron(neuron)
                self.dragging = True
        else:
            # Deseleccionar si se hace clic en el canvas vacío
            self._deselect_neuron()
            self.dragging = False
    
    def _select_neuron(self, neuron):
        """Selecciona una neurona y la marca en rojo."""
        # Deseleccionar la anterior
        if self.selected_neuron and self.selected_neuron != neuron:
            self.canvas.itemconfig(self.selected_neuron.id, outline='black', width=2)
        
        self.selected_neuron = neuron
        # Marcar en rojo
        self.canvas.itemconfig(neuron.id, outline='red', width=3)
        # Actualizar activación en el panel (solo si no es salida)
        if neuron.type != 'output':
            self.activation_var.set(neuron.activation)
    
    def _deselect_neuron(self):
        """Deselecciona la neurona actual."""
        if self.selected_neuron:
            self.canvas.itemconfig(self.selected_neuron.id, outline='black', width=2)
            self.selected_neuron = None
    
    def on_canvas_drag(self, event):
        """Maneja el arrastre en el canvas."""
        if self.dragging and self.selected_neuron:
            # Convertir coordenadas de pantalla a coordenadas originales
            canvas_x = (event.x - self.offset_x) / self.zoom_level
            canvas_y = (event.y - self.offset_y) / self.zoom_level
            self.selected_neuron.move(canvas_x, canvas_y)
    
    def on_canvas_release(self, event):
        """Maneja la liberación del mouse."""
        # No cambiar el color de la neurona seleccionada, mantenerla roja
        self.dragging = False
    
    def on_right_click(self, event):
        """Maneja el clic derecho para editar/eliminar."""
        # Convertir coordenadas
        canvas_x = (event.x - self.offset_x) / self.zoom_level
        canvas_y = (event.y - self.offset_y) / self.zoom_level
        
        # Buscar conexión más cercana
        connection = None
        min_dist = float('inf')
        for conn in self.connections:
            x1, y1 = conn.from_neuron.get_position()
            x2, y2 = conn.to_neuron.get_position()
            # Distancia desde el punto al segmento
            A = canvas_x - x1
            B = canvas_y - y1
            C = x2 - x1
            D = y2 - y1
            dot = A * C + B * D
            len_sq = C * C + D * D
            if len_sq > 0:
                param = dot / len_sq
                if 0 <= param <= 1:
                    xx = x1 + param * C
                    yy = y1 + param * D
                    dist = ((canvas_x - xx)**2 + (canvas_y - yy)**2)**0.5
                    if dist < 20 and dist < min_dist:
                        min_dist = dist
                        connection = conn
        
        if connection:
            menu = tk.Menu(self.window, tearoff=0)
            if connection.has_weight:
                menu.add_command(label="Editar Peso", command=lambda: self.edit_connection_weight(connection))
            menu.add_command(label="Eliminar Conexión", command=lambda: self.delete_connection(connection))
            menu.post(event.x_root, event.y_root)
            return
        
        # Buscar neurona
        neuron = None
        min_dist = float('inf')
        for n in self.neurons:
            nx, ny = n.get_position()
            dist = ((canvas_x - nx)**2 + (canvas_y - ny)**2)**0.5
            if dist < n.radius and dist < min_dist:
                min_dist = dist
                neuron = n
        
        if neuron:
            self.selected_neuron = neuron
            self.activation_var.set(neuron.activation)
            menu = tk.Menu(self.window, tearoff=0)
            menu.add_command(label=f"Eliminar {neuron.name}", command=lambda: self.delete_neuron(neuron))
            menu.add_command(label="Cambiar Activación", command=lambda: self.change_activation(neuron))
            menu.post(event.x_root, event.y_root)
    
    def edit_connection_weight(self, connection):
        """Edita el peso de una conexión."""
        if not connection.has_weight:
            messagebox.showinfo("Información", "Las conexiones de neuronas ocultas a salidas no tienen peso (peso fijo = 1.0).")
            return
        new_weight = simpledialog.askfloat("Editar Peso", 
                                          f"Nuevo peso de {connection.from_neuron.name} a {connection.to_neuron.name}:",
                                          initialvalue=connection.weight)
        if new_weight is not None:
            connection.set_weight(new_weight)
            self.update_structure()
            self.update_data_fields()
    
    def delete_connection(self, connection):
        """Elimina una conexión."""
        connection.delete()
        self.connections.remove(connection)
        self.update_structure()
        self.update_data_fields()
    
    def delete_neuron(self, neuron):
        """Elimina una neurona."""
        # Eliminar conexiones relacionadas
        for conn in self.connections[:]:
            if conn.from_neuron == neuron or conn.to_neuron == neuron:
                conn.delete()
                self.connections.remove(conn)
        
        neuron.delete()
        self.neurons.remove(neuron)
        if self.selected_neuron == neuron:
            self.selected_neuron = None
        self.update_structure()
        self.update_data_fields()
    
    def delete_selected(self):
        """Elimina el elemento seleccionado."""
        if self.selected_neuron:
            self.delete_neuron(self.selected_neuron)
            self.selected_neuron = None
    
    def change_activation(self, neuron):
        """Cambia la función de activación de una neurona."""
        # Las neuronas de salida no tienen activación
        if neuron.type == 'output':
            return
        
        # Cambiar directamente usando los radio buttons del panel
        self._select_neuron(neuron)
        # Alternar entre Lineal y Sigmoidal
        if neuron.activation == "Lineal":
            self.activation_var.set("Sigmoidal")
        else:
            self.activation_var.set("Lineal")
        self.apply_activation_to_selected()
    
    def clear_canvas(self):
        """Limpia todo el canvas."""
        # Limpiar sin confirmación
        for neuron in self.neurons[:]:
            neuron.delete()
        self.neurons.clear()
        self.connections.clear()
        self.selected_neuron = None
        self._deselect_neuron()
        self.input_values.clear()
        self.target_values.clear()
        self.connection_weights.clear()
        self.update_structure()
        self.update_data_fields()
    
    def update_structure(self):
        """Actualiza la información de la estructura de la red."""
        self.structure_text.delete("1.0", tk.END)
        
        inputs = sorted([n for n in self.neurons if n.type == 'input'], key=lambda x: x.name)
        hiddens = sorted([n for n in self.neurons if n.type == 'hidden'], key=lambda x: x.name)
        outputs = sorted([n for n in self.neurons if n.type == 'output'], key=lambda x: x.name)
        
        self.structure_text.insert(tk.END, "=== ESTRUCTURA DE LA RED ===\n\n")
        
        self.structure_text.insert(tk.END, f"NEURONAS DE ENTRADA ({len(inputs)}):\n")
        for n in inputs:
            self.structure_text.insert(tk.END, f"  • {n.name}\n")
        
        self.structure_text.insert(tk.END, f"\nNEURONAS OCULTAS ({len(hiddens)}):\n")
        for n in hiddens:
            self.structure_text.insert(tk.END, f"  • {n.name} (Activación: {n.activation})\n")
        
        self.structure_text.insert(tk.END, f"\nNEURONAS DE SALIDA ({len(outputs)}):\n")
        for n in outputs:
            self.structure_text.insert(tk.END, f"  • {n.name} (Sin activación)\n")
        
        self.structure_text.insert(tk.END, f"\nCONEXIONES ({len(self.connections)}):\n")
        for conn in sorted(self.connections, key=lambda x: (x.from_neuron.name, x.to_neuron.name)):
            if conn.has_weight:
                self.structure_text.insert(tk.END, f"  • {conn.from_neuron.name} → {conn.to_neuron.name}: W = {conn.weight:.4f}\n")
            else:
                self.structure_text.insert(tk.END, f"  • {conn.from_neuron.name} → {conn.to_neuron.name}: (sin peso, directo)\n")
        
        # Valores de entrada
        self.structure_text.insert(tk.END, f"\nVALORES DE ENTRADA:\n")
        for n in inputs:
            val = self.input_values.get(n.name, tk.StringVar(value="0.0"))
            if isinstance(val, tk.StringVar):
                val = val.get()
            self.structure_text.insert(tk.END, f"  • {n.name} = {val}\n")
        
        # Salidas esperadas
        self.structure_text.insert(tk.END, f"\nSALIDAS ESPERADAS:\n")
        for n in outputs:
            val = self.target_values.get(n.name, tk.StringVar(value="1.0"))
            if isinstance(val, tk.StringVar):
                val = val.get()
            self.structure_text.insert(tk.END, f"  • {n.name} = {val}\n")
        
        # Tasa de aprendizaje
        try:
            learning_rate = float(self.learning_rate_var.get())
        except:
            learning_rate = 0.5
        self.structure_text.insert(tk.END, f"\nTASA DE APRENDIZAJE (c):\n")
        self.structure_text.insert(tk.END, f"  • c = {learning_rate:.4f}\n")
    
    def copy_structure(self):
        """Copia la estructura de la red al portapapeles."""
        content = self.structure_text.get("1.0", tk.END)
        self.window.clipboard_clear()
        self.window.clipboard_append(content)
        messagebox.showinfo("Copiado", "Estructura de la red copiada al portapapeles.")
    
    def update_data_fields(self):
        """Actualiza los campos de entrada, salidas y pesos."""
        # Limpiar frames
        for widget in self.weights_frame.winfo_children():
            widget.destroy()
        for widget in self.inputs_frame.winfo_children():
            widget.destroy()
        for widget in self.targets_frame.winfo_children():
            widget.destroy()
        
        # Crear campos para pesos de conexiones
        for conn in sorted(self.connections, key=lambda x: (x.from_neuron.name, x.to_neuron.name)):
            if conn.has_weight:
                conn_id = f"{conn.from_neuron.name}→{conn.to_neuron.name}"
                var = self.connection_weights.get(conn_id, tk.StringVar(value=str(conn.weight)))
                self.connection_weights[conn_id] = var
                
                row_frame = ttk.Frame(self.weights_frame)
                row_frame.pack(fill=tk.X, pady=2)
                ttk.Label(row_frame, text=f"{conn.from_neuron.name}→{conn.to_neuron.name}:").pack(side=tk.LEFT, padx=5)
                entry = ttk.Entry(row_frame, textvariable=var, width=15)
                entry.pack(side=tk.LEFT, padx=5)
                
                def update_weight(c=conn, v=var):
                    try:
                        new_w = float(v.get())
                        c.set_weight(new_w)
                        self.update_structure()
                    except:
                        pass
                
                entry.bind("<Return>", lambda e, c=conn, v=var: update_weight(c, v))
                entry.bind("<FocusOut>", lambda e, c=conn, v=var: update_weight(c, v))
        
        # Crear campos para entradas
        inputs = sorted([n for n in self.neurons if n.type == 'input'], key=lambda x: x.name)
        for neuron in inputs:
            var = self.input_values.get(neuron.name, tk.StringVar(value="0.0"))
            self.input_values[neuron.name] = var
            row_frame = ttk.Frame(self.inputs_frame)
            row_frame.pack(fill=tk.X, pady=2)
            ttk.Label(row_frame, text=f"{neuron.name}:").pack(side=tk.LEFT, padx=5)
            ttk.Entry(row_frame, textvariable=var, width=15).pack(side=tk.LEFT, padx=5)
        
        # Crear campos para salidas deseadas
        outputs = sorted([n for n in self.neurons if n.type == 'output'], key=lambda x: x.name)
        for neuron in outputs:
            var = self.target_values.get(neuron.name, tk.StringVar(value="1.0"))
            self.target_values[neuron.name] = var
            row_frame = ttk.Frame(self.targets_frame)
            row_frame.pack(fill=tk.X, pady=2)
            ttk.Label(row_frame, text=f"{neuron.name}:").pack(side=tk.LEFT, padx=5)
            ttk.Entry(row_frame, textvariable=var, width=15).pack(side=tk.LEFT, padx=5)
        
        # Actualizar scroll del panel derecho
        if hasattr(self, 'right_canvas'):
            self.right_canvas.update_idletasks()
            self.right_canvas.configure(scrollregion=self.right_canvas.bbox("all"))
    
    def on_mousewheel(self, event):
        """Maneja el zoom con la rueda del mouse."""
        if event.delta > 0:
            self.zoom_canvas(1.1)
        else:
            self.zoom_canvas(0.9)
    
    def zoom_canvas(self, factor):
        """Aplica zoom al canvas."""
        self.zoom_level *= factor
        self.zoom_level = max(0.5, min(3.0, self.zoom_level))
        
        # Actualizar atributos del canvas
        self.canvas._zoom_level = self.zoom_level
        self.canvas._offset_x = self.offset_x
        self.canvas._offset_y = self.offset_y
        
        # Redibujar todo
        self.redraw_all()
    
    def reset_zoom(self):
        """Resetea el zoom a 1.0."""
        if self.zoom_level != 1.0:
            factor = 1.0 / self.zoom_level
            self.zoom_level = 1.0
            self.canvas._zoom_level = 1.0
            self.redraw_all()
    
    def redraw_all(self):
        """Redibuja todos los elementos del canvas."""
        self.canvas.delete("all")
        for neuron in self.neurons:
            neuron.draw(self.zoom_level, self.offset_x, self.offset_y)
        for conn in self.connections:
            conn.draw()
    
    def on_pan_start(self, event):
        """Inicia el pan."""
        self.panning = True
        self.pan_start_x = event.x
        self.pan_start_y = event.y
    
    def on_pan_move(self, event):
        """Mueve el canvas durante el pan."""
        if self.panning:
            dx = event.x - self.pan_start_x
            dy = event.y - self.pan_start_y
            self.offset_x += dx
            self.offset_y += dy
            self.pan_start_x = event.x
            self.pan_start_y = event.y
            
            # Actualizar atributos del canvas
            self.canvas._offset_x = self.offset_x
            self.canvas._offset_y = self.offset_y
            
            self.redraw_all()
    
    def on_pan_end(self, event):
        """Termina el pan."""
        self.panning = False
    
    def get_network_data(self):
        """Obtiene todos los datos de la red para exportar."""
        inputs = {}
        for name, var in self.input_values.items():
            try:
                inputs[name] = float(var.get() if isinstance(var, tk.StringVar) else var)
            except:
                inputs[name] = 0.0
        
        targets = {}
        for name, var in self.target_values.items():
            try:
                targets[name] = float(var.get() if isinstance(var, tk.StringVar) else var)
            except:
                targets[name] = 1.0
        
        # Obtener tasa de aprendizaje
        try:
            learning_rate = float(self.learning_rate_var.get())
        except:
            learning_rate = 0.5
        
        return {
            'neurons': [
                {
                    'name': n.name,
                    'type': n.type,
                    'x': n.x,
                    'y': n.y,
                    'activation': n.activation
                }
                for n in self.neurons
            ],
            'connections': [
                {
                    'from': conn.from_neuron.name,
                    'to': conn.to_neuron.name,
                    'weight': conn.weight,
                    'has_weight': conn.has_weight
                }
                for conn in self.connections
            ],
            'inputs': inputs,
            'targets': targets,
            'learning_rate': learning_rate
        }
    
    def _load_network_from_data(self, data):
        """Carga toda la red desde un diccionario ya validado."""
        self.clear_canvas()

        neuron_map = {}
        for n_data in data.get('neurons', []):
            neuron = Neuron(self.canvas, n_data['x'], n_data['y'], n_data['type'], n_data['name'])
            if neuron.type == 'output':
                neuron.activation = "N/A"
            else:
                neuron.activation = n_data.get('activation', 'Lineal')
            self.neurons.append(neuron)
            neuron_map[n_data['name']] = neuron

        for c_data in data.get('connections', []):
            from_neuron = neuron_map.get(c_data['from'])
            to_neuron = neuron_map.get(c_data['to'])
            if not from_neuron or not to_neuron:
                continue
            weight = c_data.get('weight', 0.5)
            conn = Connection(self.canvas, from_neuron, to_neuron, weight)
            self.connections.append(conn)
            if conn.has_weight:
                conn_id = f"{from_neuron.name}→{to_neuron.name}"
                self.connection_weights[conn_id] = tk.StringVar(value=str(weight))

        self.input_values.clear()
        for name, val in data.get('inputs', {}).items():
            self.input_values[name] = tk.StringVar(value=str(val))

        self.target_values.clear()
        for name, val in data.get('targets', {}).items():
            self.target_values[name] = tk.StringVar(value=str(val))

        lr = data.get('learning_rate', self.learning_rate_var.get())
        self.learning_rate_var.set(str(lr))

        self.redraw_all()
        self.update_structure()
        self.update_data_fields()

    def save_network(self):
        """Guarda la red en un archivo JSON."""
        from tkinter import filedialog
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            parent=self.window
        )
        if filename:
            try:
                data = self.get_network_data()
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2)
                # No mostrar mensaje
            except Exception as e:
                # Mostrar error en la estructura
                self.structure_text.insert(tk.END, f"\nERROR al guardar: {e}\n")

    def save_as_example(self):
        """Guarda la red actual como ejemplo para el selector global."""
        data = self.get_network_data()
        if not data['neurons']:
            messagebox.showwarning("Advertencia", "La red debe contener al menos una neurona.")
            return

        title = simpledialog.askstring("Título del ejemplo", "Ingrese un título para el ejemplo:", parent=self.window)
        if not title:
            return

        description = simpledialog.askstring(
            "Descripción (opcional)",
            "Agregue una breve descripción para el ejemplo:",
            parent=self.window
        )

        example = {
            "key": f"user_mlp_design_{uuid.uuid4().hex[:8]}",
            "title": title,
            "description": description or "Red creada desde el diseñador visual.",
            "data": deepcopy(data),
        }

        try:
            add_example("mlp_design", example)
            messagebox.showinfo("Ejemplo guardado", "La red se agregó a los ejemplos disponibles.")
        except Exception as err:
            messagebox.showerror("Error", f"No se pudo guardar el ejemplo:\n{err}")
    
    def load_network(self):
        """Carga una red desde un archivo JSON."""
        from tkinter import filedialog
        filename = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            parent=self.window
        )
        if filename:
            try:
                with open(filename, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self._load_network_from_data(data)
            except Exception as e:
                # Mostrar error en la estructura en lugar de mensaje
                self.structure_text.insert(tk.END, f"\nERROR al cargar: {e}\n")
    
    def open_calculation_view(self):
        """Abre la vista de cálculo con la red actual."""
        try:
            from MLP.mlp_calculation_view import MLPCalculationView
            network_data = self.get_network_data()
            if not network_data['neurons']:
                # Mostrar advertencia en la estructura
                self.structure_text.insert(tk.END, "\nADVERTENCIA: No hay neuronas en la red. Agrega neuronas antes de calcular.\n")
                return
            MLPCalculationView(self.master, network_data)
        except ImportError:
            self.structure_text.insert(tk.END, "\nERROR: La vista de cálculo no está disponible.\n")
        except Exception as e:
            self.structure_text.insert(tk.END, f"\nERROR al abrir vista de cálculo: {e}\n")

    def open_examples(self):
        """Abre el selector de ejemplos para cargar redes prediseñadas."""
        ExampleSelectorDialog(
            self.window,
            "mlp_design",
            self._apply_example_network,
            validator=self._validate_example_data,
        )

    def _apply_example_network(self, data):
        """Callback utilizado por el selector para aplicar una red prediseñada."""
        self._load_network_from_data(data)

    def _validate_example_data(self, data):
        """Valida que el ejemplo tenga los campos mínimos requeridos."""
        required_fields = ['neurons', 'connections', 'inputs', 'targets', 'learning_rate']
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Falta el campo obligatorio '{field}' en el ejemplo.")
        if not data['neurons']:
            raise ValueError("El ejemplo no contiene neuronas.")
        names = {n['name'] for n in data['neurons']}
        for conn in data['connections']:
            if conn['from'] not in names or conn['to'] not in names:
                raise ValueError(f"Conexión inválida: {conn['from']}→{conn['to']}")

    def open_theory(self):
        """Muestra los apuntes teóricos para la vista de diseño."""
        open_theory_dialog(self.window, "mlp_design")


def open_mlp_design_view(master):
    """Helper para abrir la vista desde el menú principal."""
    return MLPDesignView(master)


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    MLPDesignView(root)
    root.mainloop()
