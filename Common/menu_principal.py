"""
Menú Principal Visual - Selección de Ejercicios de IA/ML
Interfaz gráfica para elegir qué tipo de ejercicio realizar.
"""

import tkinter as tk
from tkinter import ttk
import subprocess
import sys
import os
from Common.custom_messagebox import showinfo, showwarning, showerror, showsuccess

# Importar los módulos necesarios
try:
    from MLP.mlp_visual import MLPVisualEditor
    from KNN.knn_weighted import KNNWeighted, ejemplo_ejercicio_3
    from MLP.mlp_manager import MLPManager, crear_red_ejemplo
    from Perceptron.perceptron_view import open_perceptron_view
except ImportError as e:
    print(f"Error al importar módulos: {e}")


class MenuPrincipal:
    """Menú principal para seleccionar ejercicios."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Ejercicios de Inteligencia Artificial y Machine Learning")
        self.root.configure(bg='#f0f0f0')
        
        # Variables de estado
        self.exam_mode = False
        self.last_result = None  # Para almacenar último resultado detallado
        
        # Maximizar ventana para usar pantalla completa
        from Common.window_utils import maximize_window, set_discreet_icon
        maximize_window(self.root)
        set_discreet_icon(self.root)
        
        self.setup_ui()
        self.setup_keyboard_shortcuts()
    
    def setup_ui(self):
        """Configura la interfaz de usuario."""
        # Frame principal con scroll
        main_canvas = tk.Canvas(self.root, bg='#f0f0f0', highlightthickness=0)
        main_scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=main_canvas.yview)
        main_scrollable = tk.Frame(main_canvas, bg='#f0f0f0')
        
        main_scrollable.bind(
            "<Configure>",
            lambda e: main_canvas.configure(scrollregion=main_canvas.bbox("all"))
        )
        
        main_canvas.create_window((0, 0), window=main_scrollable, anchor="nw")
        main_canvas.configure(yscrollcommand=main_scrollbar.set)
        
        main_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=20, pady=20)
        main_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Título
        title_label = tk.Label(
            main_scrollable,
            text="Ejercicios de IA y Machine Learning",
            font=('Arial', 24, 'bold'),
            bg='#f0f0f0',
            fg='#2c3e50'
        )
        title_label.pack(pady=(0, 10))
        
        subtitle_label = tk.Label(
            main_scrollable,
            text="Selecciona el tipo de ejercicio que deseas realizar",
            font=('Arial', 12),
            bg='#f0f0f0',
            fg='#7f8c8d'
        )
        subtitle_label.pack(pady=(0, 20))
        
        # Barra de búsqueda
        search_frame = tk.Frame(main_scrollable, bg='#f0f0f0')
        search_frame.pack(fill=tk.X, pady=(0, 20))
        
        tk.Label(search_frame, text="🔍 Buscar:", font=('Arial', 10), bg='#f0f0f0').pack(side=tk.LEFT, padx=5)
        self.search_var = tk.StringVar()
        self.search_var.trace('w', self.on_search_change)
        search_entry = ttk.Entry(search_frame, textvariable=self.search_var, width=30, font=('Arial', 10))
        search_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(search_frame, text="Limpiar", command=lambda: self.search_var.set(""), width=10).pack(side=tk.LEFT, padx=5)
        
        # Modo examen
        exam_frame = tk.Frame(main_scrollable, bg='#f0f0f0')
        exam_frame.pack(fill=tk.X, pady=(0, 20))
        
        self.exam_mode_var = tk.BooleanVar()
        exam_check = ttk.Checkbutton(
            exam_frame, 
            text="📝 Modo Examen (ocultar diseño de redes)", 
            variable=self.exam_mode_var,
            command=self.toggle_exam_mode
        )
        exam_check.pack(side=tk.LEFT, padx=5)
        
        # Botón copiar último resultado
        ttk.Button(
            exam_frame, 
            text="📋 Copiar Último Resultado", 
            command=self.copy_last_result,
            width=25
        ).pack(side=tk.LEFT, padx=10)
        
        # Frame para los botones de ejercicios con grid
        self.exercises_frame = tk.Frame(main_scrollable, bg='#f0f0f0')
        self.exercises_frame.pack(fill=tk.BOTH, expand=True, padx=10)
        
        # Almacenar referencias a las tarjetas para filtrado
        self.exercise_cards = []
        
        self.create_exercise_cards()
        
        # Los ejercicios se crean en create_exercise_cards()
        
        # Frame de información inferior
        info_frame = tk.Frame(main_scrollable, bg='#ecf0f1', relief=tk.RAISED, bd=1)
        info_frame.pack(fill=tk.X, pady=(30, 0))
        
        info_label = tk.Label(
            info_frame,
            text="💡 Tip: Puedes ejecutar múltiples ejercicios. Cada uno se abrirá en su propia ventana.",
            font=('Arial', 9),
            bg='#ecf0f1',
            fg='#34495e',
            wraplength=900
        )
        info_label.pack(pady=10, padx=10)
        
        # Bind mousewheel
        def _on_mousewheel(event):
            try:
                main_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
            except:
                pass
        main_canvas.bind("<MouseWheel>", _on_mousewheel)
    
    def create_exercise_cards(self):
        """Crea todas las tarjetas de ejercicios en un grid compacto."""
        exercises_frame = self.exercises_frame
        
        # Limpiar frame
        for widget in exercises_frame.winfo_children():
            widget.destroy()
        self.exercise_cards.clear()
        
        # Configurar grid con 4 columnas
        exercises_frame.columnconfigure(0, weight=1)
        exercises_frame.columnconfigure(1, weight=1)
        exercises_frame.columnconfigure(2, weight=1)
        exercises_frame.columnconfigure(3, weight=1)
        
        row = 0
        
        # ========== CATEGORÍA 1: DISEÑO DE REDES ==========
        self.design_label = tk.Label(
            exercises_frame,
            text="🎨 DISEÑO DE REDES",
            font=('Arial', 14, 'bold'),
            bg='#f0f0f0',
            fg='#16a085'
        )
        self.design_label.grid(row=row, column=0, columnspan=4, sticky='w', pady=(0, 10), padx=5)
        row += 1
        
        # Botón: Diseño Visual MLP
        mlp_design_frame = self.create_exercise_card(
            exercises_frame,
            "🎨 MLP - Diseño Visual",
            "Diseña redes MLP visualmente, conecta neuronas y ejecuta cálculos.",
            "#16a085",
            self.abrir_mlp_design,
            keywords=["diseño", "visual", "mlp", "red", "redes"],
            is_design=True
        )
        mlp_design_frame.grid(row=row, column=0, columnspan=4, sticky='ew', pady=5, padx=5)
        row += 1
        
        # ========== CATEGORÍA 2: CÁLCULO DE REDES ==========
        self.calc_label = tk.Label(
            exercises_frame,
            text="📝 CÁLCULO DE REDES",
            font=('Arial', 14, 'bold'),
            bg='#f0f0f0',
            fg='#8e44ad'
        )
        self.calc_label.grid(row=row, column=0, columnspan=4, sticky='w', pady=(15, 10), padx=5)
        row += 1
        
        # Botón: MLP Ejercicios Paso a Paso
        mlp_ex_frame = self.create_exercise_card(
            exercises_frame,
            "📝 MLP - Ejercicios Paso a Paso",
            "Resuelve ejercicios de MLP con forward y backpropagation.",
            "#8e44ad",
            self.abrir_mlp_exercise,
            keywords=["mlp", "ejercicio", "ejercicios", "paso", "forward", "backpropagation", "backprop"]
        )
        mlp_ex_frame.grid(row=row, column=0, sticky='ew', pady=5, padx=5)
        
        # Botón: MLP Visual (original)
        mlp_frame = self.create_exercise_card(
            exercises_frame,
            "🧠 Perceptrón Multicapa (MLP) - Visual",
            "Diseña y ejecuta redes neuronales multicapa.",
            "#3498db",
            self.abrir_mlp_visual,
            keywords=["mlp", "multicapa", "perceptron", "visual"]
        )
        mlp_frame.grid(row=row, column=1, sticky='ew', pady=5, padx=5)
        
        # Botón: Perceptrón monocapa (mover aquí para completar la fila)
        perc_frame = self.create_exercise_card(
            exercises_frame,
            "⚡ Perceptrón Monocapa",
            "Resuelve perceptrones de una sola capa con datos editables.",
            "#f39c12",
            self.abrir_perceptron,
            keywords=["perceptron", "monocapa", "analitico", "iterativo", "lineal"]
        )
        perc_frame.grid(row=row, column=2, sticky='ew', pady=5, padx=5)
        
        # Espacio vacío o tarjeta adicional si es necesario
        # Por ahora dejamos la columna 3 vacía en esta fila
        row += 1
        
        # ========== CATEGORÍA 3: PERCEPTRÓN MONOCAPA (ya movido arriba, solo el label) ==========
        self.perc_label = tk.Label(
            exercises_frame,
            text="⚡ PERCEPTRÓN MONOCAPA",
            font=('Arial', 14, 'bold'),
            bg='#f0f0f0',
            fg='#f39c12'
        )
        self.perc_label.grid(row=row, column=0, columnspan=4, sticky='w', pady=(15, 10), padx=5)
        row += 1
        
        # Esta categoría ya está en la fila anterior, así que solo mostramos el label
        # y pasamos a la siguiente categoría
        
        # ========== CATEGORÍA 4: OTROS ALGORITMOS ==========
        self.other_label = tk.Label(
            exercises_frame,
            text="📊 OTROS ALGORITMOS",
            font=('Arial', 14, 'bold'),
            bg='#f0f0f0',
            fg='#e74c3c'
        )
        self.other_label.grid(row=row, column=0, columnspan=4, sticky='w', pady=(15, 10), padx=5)
        row += 1
        
        # Botón: Naive Bayes
        nb_frame = self.create_exercise_card(
            exercises_frame,
            "📊 Naive Bayes con Histograma",
            "Clasificación utilizando Naive Bayes con estimación por histogramas.",
            "#e74c3c",
            self.abrir_naive_bayes,
            keywords=["naive", "bayes", "histograma", "clasificacion"]
        )
        nb_frame.grid(row=row, column=0, sticky='ew', pady=5, padx=5)
        
        # Botón: Naive Bayes con Gaussianas
        nb_gauss_frame = self.create_exercise_card(
            exercises_frame,
            "📈 Naive Bayes con Gaussianas",
            "Clasificación utilizando Naive Bayes con distribuciones Gaussianas.",
            "#c0392b",
            self.abrir_naive_bayes_gaussian,
            keywords=["naive", "bayes", "gaussiana", "gaussian", "normal", "clasificacion", "probabilidad"]
        )
        nb_gauss_frame.grid(row=row, column=1, sticky='ew', pady=5, padx=5)
        
        # Botón: KNN
        knn_frame = self.create_exercise_card(
            exercises_frame,
            "🔍 k-Vecinos Más Cercanos (k-NN)",
            "Clasificación detallada con k-NN y optimización de k mediante LOOCV.",
            "#27ae60",
            self.abrir_knn,
            keywords=["knn", "k-nn", "vecinos", "cercanos", "loocv", "validacion", "cruzada", "optimizacion"]
        )
        knn_frame.grid(row=row, column=2, sticky='ew', pady=5, padx=5)
        
        # Botón: SVM Dual
        svm_frame = self.create_exercise_card(
            exercises_frame,
            "⚡ SVM - Forma Dual (Hard Margin)",
            "Calcula la matriz de Gram y construye la función objetivo dual W(alpha).",
            "#e67e22",
            self.abrir_svm_dual,
            keywords=["svm", "support", "vector", "machine", "dual", "gram", "hard", "margin"]
        )
        svm_frame.grid(row=row, column=3, sticky='ew', pady=5, padx=5)
        row += 1
        
        # Botón: Todos los ejercicios
        all_frame = self.create_exercise_card(
            exercises_frame,
            "📚 Todos los Ejercicios",
            "Ejecuta todos los ejercicios en secuencia para ver ejemplos completos.",
            "#9b59b6",
            self.ejecutar_todos,
            keywords=["todos", "all", "ejercicios"]
        )
        all_frame.grid(row=row, column=0, columnspan=4, sticky='ew', pady=5, padx=5)
    
    def toggle_exam_mode(self):
        """Activa/desactiva el modo examen."""
        self.exam_mode = self.exam_mode_var.get()
        self.filter_exercises()
    
    def on_search_change(self, *args):
        """Filtra ejercicios según la búsqueda."""
        self.filter_exercises()
    
    def filter_exercises(self):
        """Filtra y muestra/oculta ejercicios según búsqueda y modo examen."""
        search_text = self.search_var.get().lower()
        
        for card_info in self.exercise_cards:
            card = card_info['card']
            keywords = card_info['keywords']
            is_design = card_info.get('is_design', False)
            
            # Ocultar si está en modo examen y es diseño
            if self.exam_mode and is_design:
                card.grid_remove()
                continue
            
            # Filtrar por búsqueda
            if search_text:
                matches = any(search_text in kw.lower() for kw in keywords)
                if matches:
                    card.grid()
                else:
                    card.grid_remove()
            else:
                card.grid()
        
        # Ocultar/mostrar categorías según filtros
        show_design = not self.exam_mode and (not search_text or any('diseño' in kw.lower() or 'visual' in kw.lower() for card_info in self.exercise_cards if card_info.get('is_design', False) for kw in card_info['keywords']))
        if hasattr(self, 'design_label'):
            if show_design:
                self.design_label.grid(columnspan=4)
            else:
                self.design_label.grid_remove()
        
        # Similar para otras categorías
        if hasattr(self, 'calc_label'):
            show_calc = not search_text or any('mlp' in kw.lower() or 'ejercicio' in kw.lower() for card_info in self.exercise_cards for kw in card_info['keywords'] if not card_info.get('is_design', False))
            if show_calc:
                self.calc_label.grid(columnspan=4)
            else:
                self.calc_label.grid_remove()
        
        if hasattr(self, 'perc_label'):
            show_perc = not search_text or any('perceptron' in kw.lower() or 'monocapa' in kw.lower() for card_info in self.exercise_cards for kw in card_info['keywords'])
            if show_perc:
                self.perc_label.grid(columnspan=4)
            else:
                self.perc_label.grid_remove()
        
        if hasattr(self, 'other_label'):
            show_other = not search_text or any('naive' in kw.lower() or 'knn' in kw.lower() or 'bayes' in kw.lower() for card_info in self.exercise_cards for kw in card_info['keywords'])
            if show_other:
                self.other_label.grid(columnspan=4)
            else:
                self.other_label.grid_remove()
    
    def create_exercise_card(self, parent, title, description, color, command, keywords=None, is_design=False):
        """Crea una tarjeta de ejercicio visual compacta con tooltip."""
        if keywords is None:
            keywords = []
        
        card = tk.Frame(parent, bg='white', relief=tk.RAISED, bd=1)
        
        # Frame interno con padding reducido
        inner_frame = tk.Frame(card, bg='white', padx=12, pady=10)
        inner_frame.pack(fill=tk.BOTH, expand=True)
        
        # Título más pequeño
        title_label = tk.Label(
            inner_frame,
            text=title,
            font=('Arial', 12, 'bold'),
            bg='white',
            fg=color,
            anchor='w'
        )
        title_label.pack(fill=tk.X, pady=(0, 3))
        
        # Descripción más compacta (ajustada para 4 columnas)
        desc_label = tk.Label(
            inner_frame,
            text=description,
            font=('Arial', 9),
            bg='white',
            fg='#555555',
            anchor='w',
            justify=tk.LEFT,
            wraplength=220
        )
        desc_label.pack(fill=tk.X, pady=(0, 8))
        
        # Botón más pequeño
        button = tk.Button(
            inner_frame,
            text="▶ Ejecutar",
            font=('Arial', 10, 'bold'),
            bg=color,
            fg='white',
            activebackground=color,
            activeforeground='white',
            relief=tk.FLAT,
            padx=15,
            pady=6,
            command=command,
            cursor='hand2'
        )
        button.pack(anchor='e')
        
        # Tooltip con delay
        tooltip = None
        tooltip_timer = None
        
        def show_tooltip(event):
            nonlocal tooltip, tooltip_timer
            # Cancelar timer anterior si existe
            if tooltip_timer:
                card.after_cancel(tooltip_timer)
            # Programar mostrar tooltip después de 500ms
            tooltip_timer = card.after(500, lambda: _create_tooltip(event))
        
        def _create_tooltip(event):
            nonlocal tooltip
            if tooltip:
                return  # Ya existe
            tooltip = tk.Toplevel()
            tooltip.wm_overrideredirect(True)
            tooltip.wm_geometry(f"+{event.x_root+10}+{event.y_root+10}")
            label = tk.Label(
                tooltip,
                text=description,
                background='#ffffe0',
                relief=tk.SOLID,
                borderwidth=1,
                font=('Arial', 9),
                wraplength=300
            )
            label.pack()
            tooltip.after(5000, hide_tooltip)
        
        def hide_tooltip(event=None):
            nonlocal tooltip, tooltip_timer
            if tooltip:
                tooltip.destroy()
                tooltip = None
            if tooltip_timer:
                card.after_cancel(tooltip_timer)
                tooltip_timer = None
        
        card.bind("<Enter>", show_tooltip)
        card.bind("<Leave>", hide_tooltip)
        title_label.bind("<Enter>", show_tooltip)
        title_label.bind("<Leave>", hide_tooltip)
        desc_label.bind("<Enter>", show_tooltip)
        desc_label.bind("<Leave>", hide_tooltip)
        button.bind("<Enter>", show_tooltip)
        button.bind("<Leave>", hide_tooltip)
        
        # Guardar información para filtrado
        self.exercise_cards.append({
            'card': card,
            'keywords': keywords,
            'is_design': is_design
        })
        
        return card
    
    def setup_keyboard_shortcuts(self):
        """Configura atajos de teclado."""
        self.root.bind('<p>', lambda e: self.abrir_perceptron())
        self.root.bind('<P>', lambda e: self.abrir_perceptron())
        self.root.bind('<m>', lambda e: self.abrir_mlp_exercise())
        self.root.bind('<M>', lambda e: self.abrir_mlp_exercise())
        self.root.bind('<n>', lambda e: self.abrir_naive_bayes())
        self.root.bind('<N>', lambda e: self.abrir_naive_bayes())
        self.root.bind('<k>', lambda e: self.abrir_knn())
        self.root.bind('<K>', lambda e: self.abrir_knn())
        self.root.bind('<Control-c>', lambda e: self.copy_last_result())
    
    def copy_last_result(self):
        """Copia el último resultado detallado al portapapeles."""
        if self.last_result:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.last_result)
            showsuccess("Copiado", "Último resultado copiado al portapapeles.", self.root)
        else:
            showinfo("Información", "No hay resultados guardados aún.\nEjecuta un ejercicio primero.", self.root)
    
    def abrir_perceptron(self):
        """Abre la vista de perceptrón monocapa."""
        try:
            from Perceptron.perceptron_view import open_perceptron_view
            view = open_perceptron_view(self.root)
            # Pasar referencia del menú principal para guardar resultados
            if hasattr(view, 'master'):
                view.master = self.root
        except Exception as e:
            showerror("Error", f"Error al abrir la vista de perceptrón:\n{e}", self.root)
    
    def abrir_mlp_visual(self):
        """Abre el editor visual de MLP."""
        try:
            window = tk.Toplevel(self.root)
            MLPVisualEditor(window)
        except Exception as e:
            showerror("Error", f"Error al abrir el editor visual MLP:\n{e}", self.root)
    
    def abrir_naive_bayes(self):
        """Abre la interfaz de Naive Bayes con Histograma."""
        try:
            from Naive_Bayes.naive_bayes_histogram_view import open_naive_bayes_histogram
            view = open_naive_bayes_histogram(self.root)
            # Pasar referencia del menú principal para guardar resultados
            if hasattr(view, 'master'):
                view.master = self.root
        except Exception as e:
            showerror("Error", f"Error al abrir Naive Bayes con Histograma:\n{e}", self.root)
    
    def abrir_naive_bayes_gaussian(self):
        """Abre la interfaz de Naive Bayes con Gaussianas."""
        try:
            from Naive_Bayes.naive_bayes_gaussian_view import open_naive_bayes_gaussian
            view = open_naive_bayes_gaussian(self.root)
            # Pasar referencia del menú principal para guardar resultados
            if hasattr(view, 'master'):
                view.master = self.root
        except Exception as e:
            showerror("Error", f"Error al abrir Naive Bayes con Gaussianas:\n{e}", self.root)
    
    def abrir_knn(self):
        """Abre la interfaz de k-NN con clasificación detallada y optimización de k."""
        try:
            from KNN.knn_view import open_knn_view
            view = open_knn_view(self.root)
            # Pasar referencia del menú principal para guardar resultados
            if hasattr(view, 'master'):
                view.master = self.root
        except Exception as e:
            showerror("Error", f"Error al abrir k-NN:\n{e}", self.root)
    
    def abrir_svm_dual(self):
        """Abre la interfaz de SVM Dual (Hard Margin)."""
        try:
            from SVM.svm_dual_view import open_svm_dual_view
            view = open_svm_dual_view(self.root)
            # Pasar referencia del menú principal para guardar resultados
            if hasattr(view, 'master'):
                view.master = self.root
        except Exception as e:
            showerror("Error", f"Error al abrir SVM Dual:\n{e}", self.root)
    
    def abrir_mlp_exercise(self):
        """Abre la vista de ejercicios MLP paso a paso."""
        try:
            from MLP.mlp_exercise_view import open_mlp_exercise_view
            view = open_mlp_exercise_view(self.root)
            # Pasar referencia del menú principal para guardar resultados
            if hasattr(view, 'master'):
                view.master = self.root
        except Exception as e:
            showerror("Error", f"Error al abrir la vista de ejercicios MLP:\n{e}", self.root)
    
    def abrir_mlp_design(self):
        """Abre la vista de diseño visual MLP."""
        try:
            from MLP.mlp_design_view import open_mlp_design_view
            open_mlp_design_view(self.root)
        except Exception as e:
            showerror("Error", f"Error al abrir la vista de diseño MLP:\n{e}", self.root)
    
    def ejecutar_todos(self):
        """Ejecuta todos los ejercicios en secuencia."""
        self.abrir_perceptron()
        self.root.after(500, self.abrir_mlp_design)
        self.root.after(1000, self.abrir_mlp_exercise)
        self.root.after(1500, self.abrir_naive_bayes)
        self.root.after(2000, self.abrir_knn)


def main():
    """Función principal."""
    root = tk.Tk()
    app = MenuPrincipal(root)
    root.mainloop()


if __name__ == "__main__":
    main()
