"""Diálogo mejorado para mostrar apuntes y fórmulas con formato profesional."""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import io
import re

try:
    import matplotlib
    matplotlib.use('Agg')  # Backend sin GUI
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

from Common.theory_content import get_theory_content


class TheoryDialog(tk.Toplevel):
    """Muestra las secciones teóricas y fórmulas con formato mejorado."""

    def __init__(self, parent, content):
        super().__init__(parent)
        self.title(f"📖 Apuntes Teóricos - {content.get('title', 'Algoritmo')}")
        self.geometry("900x700")
        self.resizable(True, True)
        
        # Configurar estilo
        self.configure(bg='#f5f5f5')
        
        # Frame principal
        main_frame = ttk.Frame(self)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Título principal
        title_frame = tk.Frame(main_frame, bg='#2c3e50', relief=tk.RAISED, bd=2)
        title_frame.pack(fill=tk.X, pady=(0, 10))
        
        title_label = tk.Label(
            title_frame,
            text=content.get('title', 'Algoritmo'),
            font=("Arial", 16, "bold"),
            bg='#2c3e50',
            fg='white',
            padx=15,
            pady=10
        )
        title_label.pack()
        
        # Notebook con pestañas
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # Agregar secciones
        for section in content.get("sections", []):
            frame = self._create_section_frame(notebook, section)
            notebook.add(frame, text=section.get("name", "Sección"))
        
        # Agregar pestaña de fórmulas
        formulas = content.get("formulas", [])
        if formulas:
            frame = self._create_formulas_frame(notebook, formulas)
            notebook.add(frame, text="📐 Fórmulas")
    
    def _create_section_frame(self, notebook, section):
        """Crea un frame con formato mejorado para una sección."""
        frame = ttk.Frame(notebook)
        
        # Usar ScrolledText directamente para simplificar
        text_widget = scrolledtext.ScrolledText(
            frame,
            wrap=tk.WORD,
            font=("Georgia", 11),
            bg='white',
            fg='#2c3e50',
            padx=20,
            pady=15,
            relief=tk.FLAT,
            borderwidth=0,
            width=80,
            height=30
        )
        text_widget.pack(fill=tk.BOTH, expand=True)
        
        # Configurar tags para formato
        text_widget.tag_configure("title", font=("Arial", 14, "bold"), foreground="#2c3e50", spacing1=10, spacing3=5)
        text_widget.tag_configure("subtitle", font=("Arial", 12, "bold"), foreground="#34495e", spacing1=8, spacing3=3)
        text_widget.tag_configure("formula", font=("Courier New", 10), foreground="#8e44ad", background="#f8f9fa")
        text_widget.tag_configure("highlight", background="#fff3cd", foreground="#856404")
        text_widget.tag_configure("code", font=("Courier New", 9), foreground="#27ae60", background="#ecf0f1")
        
        # Procesar contenido
        content_text = section.get("content", "")
        self._format_text(text_widget, content_text)
        
        text_widget.configure(state=tk.DISABLED)
        
        return frame
    
    def _create_formulas_frame(self, notebook, formulas):
        """Crea un frame para mostrar fórmulas con renderizado LaTeX."""
        frame = ttk.Frame(notebook)
        
        # Canvas con scrollbar
        canvas = tk.Canvas(frame, bg='white', highlightthickness=0)
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        y_position = 10
        
        for idx, formula in enumerate(formulas, 1):
            # Frame para cada fórmula
            formula_frame = tk.Frame(scrollable_frame, bg='white', relief=tk.RAISED, bd=1)
            formula_frame.pack(fill=tk.X, padx=10, pady=5)
            
            # Número de fórmula
            num_label = tk.Label(
                formula_frame,
                text=f"({idx})",
                font=("Arial", 10, "bold"),
                bg='#3498db',
                fg='white',
                width=4,
                anchor=tk.CENTER
            )
            num_label.pack(side=tk.LEFT, padx=(5, 10), pady=5)
            
            # Intentar renderizar LaTeX si está disponible
            if MATPLOTLIB_AVAILABLE:
                try:
                    fig = plt.figure(figsize=(8, 1))
                    fig.patch.set_facecolor('white')
                    ax = fig.add_subplot(111)
                    ax.axis('off')
                    ax.text(0.5, 0.5, f"${formula}$", fontsize=14, ha='center', va='center',
                           transform=ax.transAxes)
                    
                    # Convertir a imagen
                    buf = io.BytesIO()
                    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.1, 
                               facecolor='white', dpi=100)
                    buf.seek(0)
                    
                    # Mostrar imagen (intentar con PIL, si no está usar tkinter directamente)
                    try:
                        from PIL import Image, ImageTk
                        img = Image.open(buf)
                        img = img.resize((int(img.width * 1.2), int(img.height * 1.2)), Image.Resampling.LANCZOS)
                        photo = ImageTk.PhotoImage(img)
                        
                        img_label = tk.Label(formula_frame, image=photo, bg='white')
                        img_label.image = photo  # Mantener referencia
                        img_label.pack(side=tk.LEFT, padx=5, pady=5)
                    except ImportError:
                        # Sin PIL, guardar temporalmente y cargar
                        import tempfile
                        import os
                        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
                        plt.savefig(temp_file.name, format='png', bbox_inches='tight', 
                                   pad_inches=0.1, facecolor='white', dpi=100)
                        photo = tk.PhotoImage(file=temp_file.name)
                        img_label = tk.Label(formula_frame, image=photo, bg='white')
                        img_label.image = photo
                        img_label.pack(side=tk.LEFT, padx=5, pady=5)
                        os.unlink(temp_file.name)
                    
                    plt.close(fig)
                except Exception as e:
                    # Si falla, mostrar como texto
                    formula_label = tk.Label(
                        formula_frame,
                        text=formula,
                        font=("Courier New", 11),
                        bg='white',
                        fg='#8e44ad',
                        justify=tk.LEFT,
                        anchor='w'
                    )
                    formula_label.pack(side=tk.LEFT, padx=5, pady=5, fill=tk.X, expand=True)
            else:
                # Sin matplotlib, mostrar como texto formateado
                formula_label = tk.Label(
                    formula_frame,
                    text=formula,
                    font=("Courier New", 11),
                    bg='white',
                    fg='#8e44ad',
                    justify=tk.LEFT,
                    anchor='w'
                )
                formula_label.pack(side=tk.LEFT, padx=5, pady=5, fill=tk.X, expand=True)
        
        # Bind mousewheel
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind("<MouseWheel>", _on_mousewheel)
        scrollable_frame.bind("<MouseWheel>", _on_mousewheel)
        
        return frame
    
    def _format_text(self, text_widget, content):
        """Formatea el texto con tags para mejor visualización."""
        if not content or not content.strip():
            text_widget.insert(tk.END, "No hay contenido disponible para esta sección.")
            return
        
        lines = content.split('\n')
        first_line = True
        
        for line in lines:
            original_line = line
            line = line.strip()
            
            # Preservar líneas vacías
            if not line:
                text_widget.insert(tk.END, "\n")
                continue
            
            # Primera línea como título
            if first_line:
                text_widget.insert(tk.END, line + "\n\n", "title")
                first_line = False
            # Detectar subtítulos (líneas que terminan en ":" y son cortas)
            elif line.endswith(':') and len(line) < 60 and not line.startswith(' '):
                text_widget.insert(tk.END, line + "\n\n", "subtitle")
            # Detectar fórmulas (contienen símbolos matemáticos comunes)
            elif any(symbol in line for symbol in ['=', '∑', '√', 'π', 'σ', 'μ', 'δ', 'α', 'β', 'θ', 'η', '∝', '·', '×']):
                text_widget.insert(tk.END, line + "\n\n", "formula")
            # Detectar código (líneas que parecen código)
            elif original_line.startswith('  ') or original_line.startswith('\t') or any(keyword in line for keyword in ['def ', 'class ', 'import ', 'return ', 'for ', 'if ', 'while ']):
                text_widget.insert(tk.END, original_line + "\n", "code")
            # Texto normal
            else:
                text_widget.insert(tk.END, line + "\n")


def open_theory_dialog(parent, category):
    """Abre el diálogo de teoría para la categoría especificada."""
    content = get_theory_content(category)
    if not content:
        messagebox.showwarning("Sin apuntes", f"No hay información registrada para '{category}'.", parent=parent)
        return
    TheoryDialog(parent, content)
