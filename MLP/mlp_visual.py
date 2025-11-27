"""
Interfaz Visual para Diseñar Redes MLP
Permite colocar neuronas, conectarlas y establecer pesos de forma visual.
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import math
import json


class Neuron:
    """Representa una neurona en el canvas."""
    
    def __init__(self, canvas, x, y, neuron_type, name, radius=25):
        self.canvas = canvas
        self.x = x
        self.y = y
        self.type = neuron_type  # 'input', 'hidden', 'output'
        self.name = name
        self.radius = radius
        self.connections = []  # Lista de conexiones salientes
        self.id = None
        self.text_id = None
        self.draw()
    
    def draw(self):
        """Dibuja la neurona en el canvas."""
        colors = {
            'input': '#4CAF50',      # Verde
            'hidden': '#2196F3',     # Azul
            'output': '#FF9800'       # Naranja
        }
        
        color = colors.get(self.type, '#9E9E9E')
        
        # Dibujar círculo
        self.id = self.canvas.create_oval(
            self.x - self.radius, self.y - self.radius,
            self.x + self.radius, self.y + self.radius,
            fill=color, outline='black', width=2, tags='neuron'
        )
        
        # Dibujar texto
        self.text_id = self.canvas.create_text(
            self.x, self.y, text=self.name,
            fill='white', font=('Arial', 10, 'bold'), tags='neuron'
        )
    
    def move(self, x, y):
        """Mueve la neurona a una nueva posición."""
        dx = x - self.x
        dy = y - self.y
        self.x = x
        self.y = y
        
        self.canvas.move(self.id, dx, dy)
        self.canvas.move(self.text_id, dx, dy)
        
        # Actualizar conexiones
        for conn in self.connections:
            conn.update_position()
    
    def get_position(self):
        """Retorna la posición de la neurona."""
        return (self.x, self.y)
    
    def delete(self):
        """Elimina la neurona del canvas."""
        self.canvas.delete(self.id)
        self.canvas.delete(self.text_id)
        # Eliminar conexiones
        for conn in self.connections[:]:
            conn.delete()


class Connection:
    """Representa una conexión entre dos neuronas."""
    
    def __init__(self, canvas, from_neuron, to_neuron, weight=0.5):
        self.canvas = canvas
        self.from_neuron = from_neuron
        self.to_neuron = to_neuron
        self.weight = weight
        self.line_id = None
        self.text_id = None
        self.from_neuron.connections.append(self)
        self.draw()
    
    def draw(self):
        """Dibuja la conexión en el canvas."""
        x1, y1 = self.from_neuron.get_position()
        x2, y2 = self.to_neuron.get_position()
        
        # Calcular punto medio para el texto
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        
        # Dibujar línea
        self.line_id = self.canvas.create_line(
            x1, y1, x2, y2,
            fill='gray', width=2, arrow=tk.LAST, tags='connection'
        )
        
        # Dibujar peso
        self.text_id = self.canvas.create_text(
            mid_x, mid_y - 10,
            text=f"{self.weight:.2f}",
            fill='black', font=('Arial', 8), tags='connection'
        )
    
    def update_position(self):
        """Actualiza la posición de la conexión."""
        if self.line_id and self.text_id:
            x1, y1 = self.from_neuron.get_position()
            x2, y2 = self.to_neuron.get_position()
            
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2
            
            self.canvas.coords(self.line_id, x1, y1, x2, y2)
            self.canvas.coords(self.text_id, mid_x, mid_y - 10)
    
    def set_weight(self, weight):
        """Establece el peso de la conexión."""
        self.weight = weight
        if self.text_id:
            mid_x = (self.from_neuron.x + self.to_neuron.x) / 2
            mid_y = (self.from_neuron.y + self.to_neuron.y) / 2 - 10
            self.canvas.itemconfig(self.text_id, text=f"{weight:.2f}")
    
    def delete(self):
        """Elimina la conexión del canvas."""
        if self.line_id:
            self.canvas.delete(self.line_id)
        if self.text_id:
            self.canvas.delete(self.text_id)
        if self in self.from_neuron.connections:
            self.from_neuron.connections.remove(self)


class MLPVisualEditor:
    """Editor visual de redes MLP."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Editor Visual de Redes MLP")
        self.root.geometry("1200x700")
        
        self.canvas = None
        self.neurons = []
        self.connections = []
        self.selected_neuron = None
        self.dragging = False
        self.connection_mode = False
        self.connection_start = None
        
        self.setup_ui()
        self.setup_canvas_events()
    
    def setup_ui(self):
        """Configura la interfaz de usuario."""
        # Frame principal
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Frame de herramientas (izquierda)
        tools_frame = ttk.LabelFrame(main_frame, text="Herramientas", padding="10")
        tools_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Botones para agregar neuronas
        ttk.Label(tools_frame, text="Agregar Neuronas:", font=('Arial', 10, 'bold')).grid(row=0, column=0, pady=5, sticky=tk.W)
        
        ttk.Button(tools_frame, text="➕ Entrada", command=self.add_input_neuron).grid(row=1, column=0, pady=2, sticky=tk.W+tk.E)
        ttk.Button(tools_frame, text="➕ Oculta", command=self.add_hidden_neuron).grid(row=2, column=0, pady=2, sticky=tk.W+tk.E)
        ttk.Button(tools_frame, text="➕ Salida", command=self.add_output_neuron).grid(row=3, column=0, pady=2, sticky=tk.W+tk.E)
        
        ttk.Separator(tools_frame, orient='horizontal').grid(row=4, column=0, sticky=tk.W+tk.E, pady=10)
        
        # Botones de conexión
        ttk.Label(tools_frame, text="Conexiones:", font=('Arial', 10, 'bold')).grid(row=5, column=0, pady=5, sticky=tk.W)
        
        self.connect_btn = ttk.Button(tools_frame, text="🔗 Conectar", command=self.toggle_connection_mode)
        self.connect_btn.grid(row=6, column=0, pady=2, sticky=tk.W+tk.E)
        
        ttk.Separator(tools_frame, orient='horizontal').grid(row=7, column=0, sticky=tk.W+tk.E, pady=10)
        
        # Botones de ejecución
        ttk.Label(tools_frame, text="Ejecutar:", font=('Arial', 10, 'bold')).grid(row=8, column=0, pady=5, sticky=tk.W)
        
        ttk.Button(tools_frame, text="▶ Ejecutar MLP", command=self.execute_mlp).grid(row=9, column=0, pady=2, sticky=tk.W+tk.E)
        ttk.Button(tools_frame, text="📊 Ver Estructura", command=self.show_structure).grid(row=10, column=0, pady=2, sticky=tk.W+tk.E)
        
        ttk.Separator(tools_frame, orient='horizontal').grid(row=11, column=0, sticky=tk.W+tk.E, pady=10)
        
        # Botones de gestión
        ttk.Label(tools_frame, text="Gestión:", font=('Arial', 10, 'bold')).grid(row=12, column=0, pady=5, sticky=tk.W)
        
        ttk.Button(tools_frame, text="💾 Guardar", command=self.save_network).grid(row=13, column=0, pady=2, sticky=tk.W+tk.E)
        ttk.Button(tools_frame, text="📂 Cargar", command=self.load_network).grid(row=14, column=0, pady=2, sticky=tk.W+tk.E)
        ttk.Button(tools_frame, text="🗑️ Limpiar", command=self.clear_canvas).grid(row=15, column=0, pady=2, sticky=tk.W+tk.E)
        
        ttk.Separator(tools_frame, orient='horizontal').grid(row=16, column=0, sticky=tk.W+tk.E, pady=10)
        
        # Botón eliminar
        ttk.Button(tools_frame, text="❌ Eliminar Seleccionado", command=self.delete_selected).grid(row=17, column=0, pady=2, sticky=tk.W+tk.E)
        
        # Canvas (centro)
        canvas_frame = ttk.Frame(main_frame)
        canvas_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.canvas = tk.Canvas(canvas_frame, bg='white', width=800, height=600)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Frame de información (derecha)
        info_frame = ttk.LabelFrame(main_frame, text="Información", padding="10")
        info_frame.grid(row=0, column=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(10, 0))
        
        self.info_text = tk.Text(info_frame, width=30, height=30, wrap=tk.WORD)
        self.info_text.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(info_frame, orient="vertical", command=self.info_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.info_text.config(yscrollcommand=scrollbar.set)
        
        # Configurar grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)
        
        self.update_info()
    
    def setup_canvas_events(self):
        """Configura los eventos del canvas."""
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.canvas.bind("<Button-3>", self.on_right_click)
    
    def add_input_neuron(self):
        """Agrega una neurona de entrada."""
        x, y = 100, 200 + len([n for n in self.neurons if n.type == 'input']) * 80
        name = f"X{len([n for n in self.neurons if n.type == 'input']) + 1}"
        neuron = Neuron(self.canvas, x, y, 'input', name)
        self.neurons.append(neuron)
        self.update_info()
    
    def add_hidden_neuron(self):
        """Agrega una neurona oculta."""
        x, y = 400, 200 + len([n for n in self.neurons if n.type == 'hidden']) * 80
        name = f"O{len([n for n in self.neurons if n.type == 'hidden']) + 1}"
        neuron = Neuron(self.canvas, x, y, 'hidden', name)
        self.neurons.append(neuron)
        self.update_info()
    
    def add_output_neuron(self):
        """Agrega una neurona de salida."""
        x, y = 700, 200 + len([n for n in self.neurons if n.type == 'output']) * 80
        name = f"S{len([n for n in self.neurons if n.type == 'output']) + 1}"
        neuron = Neuron(self.canvas, x, y, 'output', name)
        self.neurons.append(neuron)
        self.update_info()
    
    def toggle_connection_mode(self):
        """Activa/desactiva el modo de conexión."""
        self.connection_mode = not self.connection_mode
        if self.connection_mode:
            self.connect_btn.config(text="❌ Cancelar Conexión", style='Accent.TButton')
            self.info_text.insert(tk.END, "\nModo conexión activado. Haz clic en dos neuronas para conectarlas.\n")
        else:
            self.connect_btn.config(text="🔗 Conectar")
            self.connection_start = None
            self.info_text.insert(tk.END, "\nModo conexión desactivado.\n")
        self.info_text.see(tk.END)
    
    def on_canvas_click(self, event):
        """Maneja el clic en el canvas."""
        item = self.canvas.find_closest(event.x, event.y)[0]
        
        # Buscar si se hizo clic en una neurona
        neuron = None
        for n in self.neurons:
            if n.id == item or n.text_id == item:
                neuron = n
                break
        
        if neuron:
            if self.connection_mode:
                if self.connection_start is None:
                    self.connection_start = neuron
                    self.info_text.insert(tk.END, f"\nConexión iniciada desde {neuron.name}. Selecciona la neurona destino.\n")
                else:
                    if self.connection_start != neuron:
                        # Crear conexión
                        weight = simpledialog.askfloat("Peso de Conexión", 
                                                      f"Peso de {self.connection_start.name} a {neuron.name}:",
                                                      initialvalue=0.5)
                        if weight is not None:
                            conn = Connection(self.canvas, self.connection_start, neuron, weight)
                            self.connections.append(conn)
                            self.info_text.insert(tk.END, f"\nConexión creada: {self.connection_start.name} -> {neuron.name} (peso: {weight:.2f})\n")
                            self.update_info()
                        self.connection_start = None
                        self.toggle_connection_mode()
                    else:
                        self.connection_start = None
                        self.toggle_connection_mode()
            else:
                self.selected_neuron = neuron
                self.dragging = True
                self.canvas.itemconfig(neuron.id, outline='red', width=3)
        else:
            self.selected_neuron = None
            self.dragging = False
    
    def on_canvas_drag(self, event):
        """Maneja el arrastre en el canvas."""
        if self.dragging and self.selected_neuron:
            self.selected_neuron.move(event.x, event.y)
    
    def on_canvas_release(self, event):
        """Maneja la liberación del mouse."""
        if self.selected_neuron:
            self.canvas.itemconfig(self.selected_neuron.id, outline='black', width=2)
        self.dragging = False
    
    def on_right_click(self, event):
        """Maneja el clic derecho para editar pesos o eliminar."""
        item = self.canvas.find_closest(event.x, event.y)[0]
        
        # Buscar conexión
        connection = None
        for conn in self.connections:
            if conn.line_id == item or conn.text_id == item:
                connection = conn
                break
        
        if connection:
            # Editar peso
            new_weight = simpledialog.askfloat("Editar Peso", 
                                              f"Nuevo peso de {connection.from_neuron.name} a {connection.to_neuron.name}:",
                                              initialvalue=connection.weight)
            if new_weight is not None:
                connection.set_weight(new_weight)
                self.info_text.insert(tk.END, f"\nPeso actualizado: {connection.from_neuron.name} -> {connection.to_neuron.name} = {new_weight:.2f}\n")
                self.info_text.see(tk.END)
        
        # Buscar neurona
        neuron = None
        for n in self.neurons:
            if n.id == item or n.text_id == item:
                neuron = n
                break
        
        if neuron:
            # Menú contextual
            menu = tk.Menu(self.root, tearoff=0)
            menu.add_command(label=f"Eliminar {neuron.name}", command=lambda: self.delete_neuron(neuron))
            menu.add_command(label="Propiedades", command=lambda: self.show_neuron_properties(neuron))
            menu.post(event.x_root, event.y_root)
    
    def delete_neuron(self, neuron):
        """Elimina una neurona."""
        # Eliminar conexiones relacionadas
        for conn in self.connections[:]:
            if conn.from_neuron == neuron or conn.to_neuron == neuron:
                conn.delete()
                self.connections.remove(conn)
        
        neuron.delete()
        self.neurons.remove(neuron)
        self.update_info()
    
    def delete_selected(self):
        """Elimina el elemento seleccionado."""
        if self.selected_neuron:
            self.delete_neuron(self.selected_neuron)
            self.selected_neuron = None
    
    def show_neuron_properties(self, neuron):
        """Muestra las propiedades de una neurona."""
        info = f"Neurona: {neuron.name}\n"
        info += f"Tipo: {neuron.type}\n"
        info += f"Posición: ({neuron.x}, {neuron.y})\n"
        info += f"Conexiones salientes: {len(neuron.connections)}\n"
        messagebox.showinfo("Propiedades de Neurona", info)
    
    def clear_canvas(self):
        """Limpia todo el canvas."""
        if messagebox.askyesno("Confirmar", "¿Está seguro de que desea limpiar todo el canvas?"):
            for neuron in self.neurons[:]:
                self.delete_neuron(neuron)
            self.neurons = []
            self.connections = []
            self.update_info()
    
    def update_info(self):
        """Actualiza el panel de información."""
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, "=== INFORMACIÓN DE LA RED ===\n\n")
        
        inputs = [n for n in self.neurons if n.type == 'input']
        hiddens = [n for n in self.neurons if n.type == 'hidden']
        outputs = [n for n in self.neurons if n.type == 'output']
        
        self.info_text.insert(tk.END, f"Neuronas de Entrada: {len(inputs)}\n")
        for n in inputs:
            self.info_text.insert(tk.END, f"  - {n.name}\n")
        
        self.info_text.insert(tk.END, f"\nNeuronas Ocultas: {len(hiddens)}\n")
        for n in hiddens:
            self.info_text.insert(tk.END, f"  - {n.name}\n")
        
        self.info_text.insert(tk.END, f"\nNeuronas de Salida: {len(outputs)}\n")
        for n in outputs:
            self.info_text.insert(tk.END, f"  - {n.name}\n")
        
        self.info_text.insert(tk.END, f"\nConexiones: {len(self.connections)}\n")
        for conn in self.connections:
            self.info_text.insert(tk.END, f"  {conn.from_neuron.name} -> {conn.to_neuron.name}: {conn.weight:.2f}\n")
        
        self.info_text.see(tk.END)
    
    def show_structure(self):
        """Muestra la estructura de la red en un mensaje."""
        structure = "=== ESTRUCTURA DE LA RED ===\n\n"
        
        inputs = sorted([n for n in self.neurons if n.type == 'input'], key=lambda x: x.name)
        hiddens = sorted([n for n in self.neurons if n.type == 'hidden'], key=lambda x: x.name)
        outputs = sorted([n for n in self.neurons if n.type == 'output'], key=lambda x: x.name)
        
        structure += f"Entradas ({len(inputs)}): {', '.join([n.name for n in inputs])}\n"
        structure += f"Ocultas ({len(hiddens)}): {', '.join([n.name for n in hiddens])}\n"
        structure += f"Salidas ({len(outputs)}): {', '.join([n.name for n in outputs])}\n\n"
        
        structure += "PESOS:\n"
        for conn in sorted(self.connections, key=lambda x: (x.from_neuron.name, x.to_neuron.name)):
            structure += f"  {conn.from_neuron.name} -> {conn.to_neuron.name}: {conn.weight:.2f}\n"
        
        messagebox.showinfo("Estructura de la Red", structure)
    
    def execute_mlp(self):
        """Ejecuta el forward propagation de la red."""
        # Validar que hay neuronas
        inputs = [n for n in self.neurons if n.type == 'input']
        outputs = [n for n in self.neurons if n.type == 'output']
        
        if not inputs:
            messagebox.showerror("Error", "No hay neuronas de entrada.")
            return
        
        if not outputs:
            messagebox.showerror("Error", "No hay neuronas de salida.")
            return
        
        # Obtener valores de entrada
        input_window = tk.Toplevel(self.root)
        input_window.title("Valores de Entrada")
        input_window.geometry("300x400")
        
        input_values = {}
        entries = {}
        
        ttk.Label(input_window, text="Ingrese los valores de entrada:", font=('Arial', 10, 'bold')).pack(pady=10)
        
        for neuron in sorted(inputs, key=lambda x: x.name):
            frame = ttk.Frame(input_window)
            frame.pack(pady=5, padx=10, fill=tk.X)
            ttk.Label(frame, text=f"{neuron.name}:").pack(side=tk.LEFT)
            entry = ttk.Entry(frame, width=10)
            entry.pack(side=tk.RIGHT)
            entry.insert(0, "0.0")
            entries[neuron.name] = entry
        
        # Salidas deseadas (opcional)
        desired_values = {}
        desired_entries = {}
        
        ttk.Label(input_window, text="\nSalidas deseadas (opcional):", font=('Arial', 10, 'bold')).pack(pady=10)
        
        for neuron in sorted(outputs, key=lambda x: x.name):
            frame = ttk.Frame(input_window)
            frame.pack(pady=5, padx=10, fill=tk.X)
            ttk.Label(frame, text=f"{neuron.name}:").pack(side=tk.LEFT)
            entry = ttk.Entry(frame, width=10)
            entry.pack(side=tk.RIGHT)
            entry.insert(0, "0.0")
            desired_entries[neuron.name] = entry
        
        def run_mlp():
            try:
                # Leer valores de entrada
                for name, entry in entries.items():
                    input_values[name] = float(entry.get())
                
                # Leer salidas deseadas
                use_desired = messagebox.askyesno("Salidas Deseadas", "¿Usar salidas deseadas para calcular errores?")
                if use_desired:
                    for name, entry in desired_entries.items():
                        desired_values[name] = float(entry.get())
                else:
                    desired_values = None
                
                input_window.destroy()
                
                # Ejecutar forward propagation
                results = self.forward_propagation(input_values, desired_values)
                self.show_results(results, input_values, desired_values)
                
            except ValueError as e:
                messagebox.showerror("Error", f"Valor inválido: {e}")
        
        ttk.Button(input_window, text="Ejecutar", command=run_mlp).pack(pady=20)
    
    def sigmoid(self, x):
        """Función de activación sigmoidal."""
        x = max(-500, min(500, x))
        return 1 / (1 + math.exp(-x))
    
    def forward_propagation(self, input_values, desired_outputs=None):
        """Ejecuta forward propagation en la red visual."""
        # Organizar neuronas por capas
        inputs = sorted([n for n in self.neurons if n.type == 'input'], key=lambda x: x.name)
        hiddens = sorted([n for n in self.neurons if n.type == 'hidden'], key=lambda x: x.name)
        outputs = sorted([n for n in self.neurons if n.type == 'output'], key=lambda x: x.name)
        
        # Crear diccionario de valores de activación
        activations = {}
        
        # Inicializar entradas
        for neuron in inputs:
            activations[neuron.name] = input_values.get(neuron.name, 0.0)
        
        # Calcular capa oculta
        hidden_activations = {}
        for neuron in hiddens:
            net = 0.0
            for conn in self.connections:
                if conn.to_neuron == neuron and conn.from_neuron.type == 'input':
                    net += activations[conn.from_neuron.name] * conn.weight
            hidden_activations[neuron.name] = self.sigmoid(net)
            activations[neuron.name] = hidden_activations[neuron.name]
        
        # Calcular capa de salida
        output_activations = {}
        for neuron in outputs:
            net = 0.0
            for conn in self.connections:
                if conn.to_neuron == neuron:
                    if conn.from_neuron.type == 'hidden':
                        net += activations[conn.from_neuron.name] * conn.weight
                    elif conn.from_neuron.type == 'input':
                        # Conexión directa entrada->salida
                        net += activations[conn.from_neuron.name] * conn.weight
            output_activations[neuron.name] = self.sigmoid(net)
            activations[neuron.name] = output_activations[neuron.name]
        
        # Calcular errores si hay salidas deseadas
        errors = None
        if desired_outputs:
            errors = {}
            error_global = 0.0
            for neuron in outputs:
                desired = desired_outputs.get(neuron.name, 0.0)
                actual = output_activations[neuron.name]
                error = desired - actual
                error_squared = 0.5 * (error ** 2)
                errors[neuron.name] = {
                    'error': error,
                    'error_squared': error_squared
                }
                error_global += error_squared
            errors['global'] = error_global
        
        return {
            'hidden': hidden_activations,
            'output': output_activations,
            'errors': errors
        }
    
    def show_results(self, results, inputs, desired_outputs):
        """Muestra los resultados en una ventana."""
        result_window = tk.Toplevel(self.root)
        result_window.title("Resultados de Forward Propagation")
        result_window.geometry("500x600")
        
        text_widget = tk.Text(result_window, wrap=tk.WORD, font=('Courier', 10))
        text_widget.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        text_widget.insert(tk.END, "="*50 + "\n")
        text_widget.insert(tk.END, "RESULTADOS DE FORWARD PROPAGATION\n")
        text_widget.insert(tk.END, "="*50 + "\n\n")
        
        text_widget.insert(tk.END, "ENTRADAS:\n")
        for name, value in sorted(inputs.items()):
            text_widget.insert(tk.END, f"  {name}: {value}\n")
        
        text_widget.insert(tk.END, "\nCAPA OCULTA:\n")
        for name, value in sorted(results['hidden'].items()):
            text_widget.insert(tk.END, f"  {name}: {value:.6f}\n")
        
        text_widget.insert(tk.END, "\nCAPA DE SALIDA:\n")
        for name, value in sorted(results['output'].items()):
            text_widget.insert(tk.END, f"  {name}: {value:.6f}\n")
        
        if results['errors']:
            text_widget.insert(tk.END, "\nERRORES:\n")
            for name, error_data in sorted(results['errors'].items()):
                if name != 'global':
                    text_widget.insert(tk.END, f"  {name}: error = {error_data['error']:.6f}, error² = {error_data['error_squared']:.6f}\n")
            text_widget.insert(tk.END, f"\nError Global: {results['errors']['global']:.6f}\n")
        
        if desired_outputs:
            text_widget.insert(tk.END, "\nSALIDAS DESEADAS:\n")
            for name, value in sorted(desired_outputs.items()):
                text_widget.insert(tk.END, f"  {name}: {value}\n")
        
        text_widget.config(state=tk.DISABLED)
    
    def save_network(self):
        """Guarda la red en un archivo JSON."""
        from tkinter import filedialog
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            data = {
                'neurons': [],
                'connections': []
            }
            
            for neuron in self.neurons:
                data['neurons'].append({
                    'name': neuron.name,
                    'type': neuron.type,
                    'x': neuron.x,
                    'y': neuron.y
                })
            
            for conn in self.connections:
                data['connections'].append({
                    'from': conn.from_neuron.name,
                    'to': conn.to_neuron.name,
                    'weight': conn.weight
                })
            
            with open(filename, 'w') as f:
                json.dump(data, f, indent=4)
            
            messagebox.showinfo("Guardado", f"Red guardada en {filename}")
    
    def load_network(self):
        """Carga una red desde un archivo JSON."""
        from tkinter import filedialog
        
        filename = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'r') as f:
                    data = json.load(f)
                
                # Limpiar canvas
                self.clear_canvas()
                
                # Cargar neuronas
                for n_data in data['neurons']:
                    neuron = Neuron(self.canvas, n_data['x'], n_data['y'], 
                                   n_data['type'], n_data['name'])
                    self.neurons.append(neuron)
                
                # Cargar conexiones
                for c_data in data['connections']:
                    from_neuron = next((n for n in self.neurons if n.name == c_data['from']), None)
                    to_neuron = next((n for n in self.neurons if n.name == c_data['to']), None)
                    
                    if from_neuron and to_neuron:
                        conn = Connection(self.canvas, from_neuron, to_neuron, c_data['weight'])
                        self.connections.append(conn)
                
                self.update_info()
                messagebox.showinfo("Cargado", f"Red cargada desde {filename}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Error al cargar: {e}")


def main():
    """Función principal."""
    root = tk.Tk()
    app = MLPVisualEditor(root)
    root.mainloop()


if __name__ == "__main__":
    main()





