"""
Vista para ejercicios de SVM (Support Vector Machine) - Forma Dual (Hard Margin)
Calcula la matriz de Gram y construye la función objetivo dual W(alpha)
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext, simpledialog
import json
import uuid
from copy import deepcopy
from Common.math_formatter import format_math_text
from Common.example_data import add_example
from Common.example_selector import ExampleSelectorDialog
from Common.theory_dialog import open_theory_dialog


class SVMDualView:
    """Vista para ejercicios de SVM Dual (Hard Margin)."""
    
    def __init__(self, master):
        self.master = master
        self.window = tk.Toplevel(master)
        self.window.title("SVM - Forma Dual (Hard Margin)")
        from Common.window_utils import maximize_window, set_discreet_icon
        maximize_window(self.window)
        set_discreet_icon(self.window)
        
        # Datos
        self.vectors = []  # Lista de vectores de entrada
        self.classes = []  # Lista de clases (1 o -1)
        self.num_dimensions = 2  # Dimensionalidad por defecto
        
        # Variables de UI
        self.vector_vars = {}  # {idx: {dim: StringVar}}
        self.class_vars = {}  # {idx: StringVar}
        
        self._setup_ui()
    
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
        main_paned.add(right_frame, width=900)
        
        self._setup_left_panel(left_frame)
        self._setup_right_panel(right_frame)
    
    def _setup_left_panel(self, parent):
        """Configura el panel izquierdo con controles de entrada."""
        # Canvas con scrollbar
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
        title = tk.Label(scrollable_frame, text="Configuración SVM Dual", 
                        font=('Arial', 16, 'bold'), bg='#f0f0f0')
        title.pack(pady=10)
        
        # Dimensiones
        dim_frame = tk.LabelFrame(scrollable_frame, text="Dimensiones", 
                                 font=('Arial', 10, 'bold'), bg='#f0f0f0')
        dim_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(dim_frame, text="Dimensionalidad (R):", bg='#f0f0f0').pack(side=tk.LEFT, padx=5)
        self.dimensions_var = tk.StringVar(value="2")
        dim_spinbox = tk.Spinbox(dim_frame, from_=2, to=10, textvariable=self.dimensions_var, 
                                width=5, command=self._on_dimensions_change)
        dim_spinbox.pack(side=tk.LEFT, padx=5)
        
        # Número de ejemplos
        num_frame = tk.LabelFrame(scrollable_frame, text="Número de Ejemplos", 
                                 font=('Arial', 10, 'bold'), bg='#f0f0f0')
        num_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(num_frame, text="Cantidad (n):", bg='#f0f0f0').pack(side=tk.LEFT, padx=5)
        self.num_vectors_var = tk.StringVar(value="3")
        num_entry = tk.Entry(num_frame, textvariable=self.num_vectors_var, width=5)
        num_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(num_frame, text="Configurar", 
                  command=self._setup_vectors).pack(side=tk.LEFT, padx=5)
        
        # Frame para los vectores
        self.vectors_frame = tk.LabelFrame(scrollable_frame, text="Vectores de Entrada y Clases", 
                                          font=('Arial', 10, 'bold'), bg='#f0f0f0')
        self.vectors_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Botones de acción
        action_frame = tk.LabelFrame(scrollable_frame, text="Acciones", 
                                    font=('Arial', 10, 'bold'), bg='#f0f0f0')
        action_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Button(action_frame, text="▶ Calcular SVM Dual", command=self.calculate_dual).pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(action_frame, text="💾 Guardar Ejercicio", command=self.save_exercise).pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(action_frame, text="⭐ Guardar como ejemplo", command=self.save_as_example).pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(action_frame, text="📂 Cargar Ejercicio", command=self.load_exercise).pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(action_frame, text="📘 Ejercicios de ejemplo", command=self.open_examples).pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(action_frame, text="📖 Apuntes / Teoría", command=lambda: open_theory_dialog(self.window, "svm_dual")).pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(action_frame, text="🗑️ Limpiar Todo", command=self.clear_all).pack(fill=tk.X, padx=5, pady=2)
        
        # Guardar referencia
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
        
        # Área de resultados
        self.results_text = scrolledtext.ScrolledText(parent, wrap=tk.WORD, 
                                                      font=('Courier New', 10), 
                                                      width=100, height=45)
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Botón para copiar resultados
        ttk.Button(parent, text="📋 Copiar Resultados", command=self.copy_results).pack(pady=5)
    
    def _on_dimensions_change(self, *args):
        """Se llama cuando cambia el número de dimensiones."""
        try:
            self.num_dimensions = int(self.dimensions_var.get())
            if hasattr(self, 'vector_vars') and self.vector_vars:
                self._setup_vectors()
        except (ValueError, AttributeError):
            pass
    
    def _setup_vectors(self):
        """Configura los campos para vectores de entrada y clases."""
        try:
            num = int(self.num_vectors_var.get())
            if num < 1:
                messagebox.showwarning("Advertencia", "La cantidad debe ser un número positivo.")
                return
            
            # Obtener número de dimensiones actual
            try:
                self.num_dimensions = int(self.dimensions_var.get())
            except ValueError:
                self.num_dimensions = 2
            
            # Limpiar frame anterior
            for widget in self.vectors_frame.winfo_children():
                widget.destroy()
            
            self.vector_vars = {}
            self.class_vars = {}
            
            # Encabezados
            header_frame = tk.Frame(self.vectors_frame, bg='#f0f0f0')
            header_frame.pack(fill=tk.X, pady=2)
            
            tk.Label(header_frame, text="Ejemplo", width=8, bg='#e0e0e0', relief=tk.RAISED).pack(side=tk.LEFT, padx=1)
            for d in range(1, self.num_dimensions + 1):
                tk.Label(header_frame, text=f"x{d}", width=10, bg='#e0e0e0', relief=tk.RAISED).pack(side=tk.LEFT, padx=1)
            tk.Label(header_frame, text="Clase (y)", width=10, bg='#e0e0e0', relief=tk.RAISED).pack(side=tk.LEFT, padx=1)
            
            # Campos de entrada
            for i in range(1, num + 1):
                row_frame = tk.Frame(self.vectors_frame, bg='#f0f0f0')
                row_frame.pack(fill=tk.X, pady=2)
                
                tk.Label(row_frame, text=f"X{i}:", width=8, bg='#f0f0f0').pack(side=tk.LEFT, padx=2)
                
                # Crear variables dinámicas para cada dimensión
                dim_vars = {}
                for d in range(1, self.num_dimensions + 1):
                    var = tk.StringVar()
                    dim_vars[f'x{d}'] = var
                    tk.Entry(row_frame, textvariable=var, width=10).pack(side=tk.LEFT, padx=1)
                
                clase_var = tk.StringVar()
                tk.Entry(row_frame, textvariable=clase_var, width=10).pack(side=tk.LEFT, padx=1)
                
                self.vector_vars[i] = dim_vars
                self.class_vars[i] = clase_var
            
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
        try:
            self.num_dimensions = int(self.dimensions_var.get())
        except ValueError:
            self.num_dimensions = 2
        
        # Actualizar vectores y clases
        self.vectors = []
        self.classes = []
        
        for i in sorted(self.vector_vars.keys()):
            try:
                vector = []
                for d in range(1, self.num_dimensions + 1):
                    coord_key = f'x{d}'
                    if coord_key in self.vector_vars[i]:
                        vector.append(float(self.vector_vars[i][coord_key].get()))
                
                if len(vector) == self.num_dimensions:
                    clase = int(self.class_vars[i].get())
                    if clase in [1, -1]:
                        self.vectors.append(vector)
                        self.classes.append(clase)
            except (ValueError, KeyError):
                pass
    
    def _dot_product(self, v1, v2):
        """Calcula el producto punto entre dos vectores."""
        return sum(a * b for a, b in zip(v1, v2))
    
    def _calculate_gram_matrix(self):
        """Calcula la matriz de Gram G_ij = x_i · x_j."""
        n = len(self.vectors)
        G = [[0.0 for _ in range(n)] for _ in range(n)]
        
        for i in range(n):
            for j in range(n):
                G[i][j] = self._dot_product(self.vectors[i], self.vectors[j])
        
        return G
    
    def _format_vector(self, vector):
        """Formatea un vector como [x1, x2, ...]."""
        return "[" + ", ".join(f"{v:.1f}" if v != int(v) else f"{int(v)}" for v in vector) + "]"
    
    def calculate_dual(self):
        """Calcula la forma dual de SVM."""
        self.results_text.delete("1.0", tk.END)
        
        try:
            self._update_data()
            
            if not self.vectors or not self.classes:
                messagebox.showwarning("Advertencia", "Configure los vectores y clases primero.")
                return
            
            if len(self.vectors) != len(self.classes):
                messagebox.showerror("Error", "El número de vectores debe coincidir con el número de clases.")
                return
            
            n = len(self.vectors)
            
            self._append_results("="*70 + "\n")
            self._append_results("EJERCICIO: FORMA DUAL DE SVM (HARD MARGIN)\n")
            self._append_results("="*70 + "\n\n")
            
            # Mostrar datos del problema
            self._append_results("## 📑 DATOS DEL PROBLEMA\n\n")
            self._append_results("-"*70 + "\n\n")
            
            self._append_results("* **Vectores de Entrada (x_i):**\n\n")
            for i, vector in enumerate(self.vectors, 1):
                self._append_results(f"    * X{i} = {self._format_vector(vector)}\n")
            
            self._append_results("\n* **Clases (y_i):**\n\n")
            for i, clase in enumerate(self.classes, 1):
                self._append_results(f"    * y{i} = {clase}\n")
            
            self._append_results(f"\n* **Número de Ejemplos (n):** {n}\n")
            self._append_results(f"* **Dimensionalidad (R):** {self.num_dimensions}\n")
            self._append_results("* **Multiplicadores de Lagrange:** " + ", ".join([f"alpha_{i}" for i in range(1, n+1)]) + "\n\n")
            
            # Calcular matriz de Gram
            self._append_results("## 🧮 1. CÁLCULO DE LA MATRIZ DE GRAM (G_ij = x_i · x_j)\n\n")
            self._append_results("-"*70 + "\n\n")
            self._append_results("La matriz G es simétrica (G_ij = G_ji).\n\n")
            
            G = self._calculate_gram_matrix()
            
            # Mostrar cálculo detallado de cada elemento
            for i in range(n):
                for j in range(i, n):
                    self._append_results(f"### 📌 G_{i+1}{j+1}\n\n")
                    
                    formula = f"G_{i+1}{j+1} = x_{i+1} · x_{j+1}"
                    self._append_results(f"Fórmula: {formula}\n\n")
                    
                    vec_i_str = self._format_vector(self.vectors[i])
                    vec_j_str = self._format_vector(self.vectors[j])
                    self._append_results(f"Reemplazo: G_{i+1}{j+1} = {vec_i_str} · {vec_j_str}\n\n")
                    
                    # Calcular términos individuales
                    calc_terms = []
                    calc_sum = 0.0
                    for d in range(self.num_dimensions):
                        term = self.vectors[i][d] * self.vectors[j][d]
                        calc_sum += term
                        sign = " + " if term >= 0 and d > 0 else ""
                        calc_terms.append(f"{sign}({self.vectors[i][d]:.1f} · {self.vectors[j][d]:.1f})")
                    
                    calc_str = "".join(calc_terms)
                    self._append_results(f"Cálculo: {calc_str} = {calc_sum:.4f}\n\n")
                    self._append_results(f"Resultado: G_{i+1}{j+1} = {G[i][j]:.4f}\n")
                    
                    if i != j:
                        self._append_results(f"(=> G_{j+1}{i+1} = {G[i][j]:.4f})\n")
                    
                    self._append_results("\n" + "-"*70 + "\n\n")
            
            # Mostrar matriz completa
            self._append_results("### 📌 MATRIZ DE GRAM (G)\n\n")
            self._append_results("Fórmula: G matriz simétrica con G_ij\n\n")
            self._append_results("Resultado:\n\n")
            self._append_results("$$\n")
            self._append_results("G = \\begin{pmatrix}\n")
            for i in range(n):
                row = " & ".join([f"{G[i][j]:.4f}" for j in range(n)])
                self._append_results(f"{row}")
                if i < n - 1:
                    self._append_results(" \\\\\n")
                else:
                    self._append_results("\n")
            self._append_results("\\end{pmatrix}\n")
            self._append_results("$$\n\n")
            
            # Construir función objetivo dual
            self._append_results("## 🚀 2. CONSTRUCCIÓN DE LA FUNCIÓN OBJETIVO DUAL [W(alpha)]\n\n")
            self._append_results("-"*70 + "\n\n")
            self._append_results("La forma dual es: Maximizar $W(\\boldsymbol{\\alpha}) = \\sum_{i=1}^{n} \\alpha_i - \\frac{1}{2} \\sum_{i=1}^{n} \\sum_{j=1}^{n} \\alpha_i \\alpha_j y_i y_j G_{ij}$\n\n")
            
            # Término lineal
            self._append_results("### 📌 TÉRMINO LINEAL (Sumatoria de alpha_i)\n\n")
            alpha_terms = [f"alpha_{i+1}" for i in range(n)]
            self._append_results(f"Fórmula: $\\sum_{{i=1}}^{{{n}}} \\alpha_i$\n\n")
            self._append_results(f"Resultado: ${' + '.join(alpha_terms)}$\n\n")
            self._append_results("-"*70 + "\n\n")
            
            # Término cuadrático
            self._append_results("### 📌 TÉRMINO CUADRÁTICO (Desarrollo: $\\sum \\sum \\alpha_i \\alpha_j y_i y_j G_{ij}$)\n\n")
            formula_str = f"$\\sum_{{i=1}}^{{{n}}} \\sum_{{j=1}}^{{{n}}} \\alpha_i \\alpha_j y_i y_j G_{{ij}}$"
            self._append_results(f"Fórmula: {formula_str}\n\n")
            self._append_results("Reemplazo de Coeficientes ($y_i y_j G_{ij}$):\n\n")
            
            # Calcular coeficientes
            coeffs = {}  # {(i,j): coeficiente}
            quadratic_terms = []
            
            # Términos cuadrados (i=j)
            self._append_results("* Términos Cuadrados ($i=j$):\n\n")
            for i in range(n):
                coeff = self.classes[i] * self.classes[i] * G[i][i]
                coeffs[(i, i)] = coeff
                self._append_results(f"    * ({i+1}, {i+1}): $y_{i+1} y_{i+1} G_{i+1}{i+1} = ({self.classes[i]})({self.classes[i]})({G[i][i]:.4f}) = {coeff:.4f}$\n")
                quadratic_terms.append(f"{coeff:.4f}\\alpha_{i+1}^2")
            
            # Términos cruzados (i != j)
            self._append_results("\n* Términos Cruzados ($i \\neq j$, se usa $2 \\cdot [y_i y_j G_{ij}]$):\n\n")
            cross_terms = []
            for i in range(n):
                for j in range(i+1, n):
                    coeff = self.classes[i] * self.classes[j] * G[i][j]
                    coeffs[(i, j)] = coeff
                    coeffs[(j, i)] = coeff
                    double_coeff = 2 * coeff
                    self._append_results(f"    * ({i+1}, {j+1}) y ({j+1}, {i+1}): $2 \\cdot [y_{i+1} y_{j+1} G_{i+1}{j+1}] = 2 \\cdot [({self.classes[i]})({self.classes[j]})({G[i][j]:.4f})] = {double_coeff:.4f}$\n")
                    if double_coeff != 0:
                        cross_terms.append(f"{double_coeff:.4f}\\alpha_{i+1} \\alpha_{j+1}")
            
            self._append_results("\n")
            calc_str = " + ".join(quadratic_terms)
            if cross_terms:
                calc_str += " + " + " + ".join(cross_terms)
            self._append_results(f"Cálculo: {calc_str}\n\n")
            
            result_str = " + ".join(quadratic_terms)
            if cross_terms:
                result_str += " + " + " + ".join(cross_terms)
            self._append_results(f"Resultado: {result_str}\n\n")
            self._append_results("-"*70 + "\n\n")
            
            # Restricción de igualdad
            self._append_results("### 📌 RESTRICCIÓN DE IGUALDAD ($\\sum \\alpha_i y_i = 0$)\n\n")
            formula_str = f"$\\sum_{{i=1}}^{{{n}}} \\alpha_i y_i = 0$"
            self._append_results(f"Fórmula: {formula_str}\n\n")
            
            reemplazo_parts = []
            for i in range(n):
                sign = " + " if self.classes[i] >= 0 and i > 0 else ""
                reemplazo_parts.append(f"{sign}\\alpha_{i+1} ({self.classes[i]})")
            
            self._append_results(f"Reemplazo: {' '.join(reemplazo_parts)} = 0\n\n")
            
            # Simplificar
            simplified_parts = []
            for i in range(n):
                if self.classes[i] == 1:
                    sign = " + " if i > 0 else ""
                    simplified_parts.append(f"{sign}\\alpha_{i+1}")
                else:  # -1
                    sign = " - " if i > 0 else "-"
                    simplified_parts.append(f"{sign}\\alpha_{i+1}")
            
            self._append_results(f"Resultado: {''.join(simplified_parts)} = 0\n\n")
            
            # Resultado final
            self._append_results("## ✅ 3. RESULTADO E INTERPRETACIÓN\n\n")
            self._append_results("-"*70 + "\n\n")
            
            self._append_results("### 🏆 FORMA DUAL A MAXIMIZAR\n\n")
            self._append_results("Fórmula:\n\n")
            self._append_results("$$\n")
            
            dual_linear = " + ".join(alpha_terms)
            dual_quad = " + ".join(quadratic_terms)
            if cross_terms:
                dual_quad += " + " + " + ".join(cross_terms)
            
            self._append_results(f"\\text{{Maximizar }} W(\\boldsymbol{{\\alpha}}) = {dual_linear} - \\frac{{1}}{{2}} ({dual_quad})\n")
            self._append_results("$$\n\n")
            
            self._append_results("Sujeto a las Restricciones:\n\n")
            self._append_results(f"1.  **${''.join(simplified_parts)} = 0$** (Restricción de Igualdad)\n\n")
            self._append_results(f"2.  **$\\alpha_i \\ge 0$** para $i=1, 2, \\ldots, {n}$ (Restricción de No Negatividad)\n\n")
            
            self._append_results("### 💡 INTERPRETACIÓN\n\n")
            self._append_results("El objetivo de maximizar $W(\\boldsymbol{\\alpha})$ es encontrar los valores óptimos de " + ", ".join(alpha_terms) + ".\n\n")
            self._append_results("* **Vectores de Soporte:** Las muestras $\\mathbf{x}_i$ cuyos multiplicadores de Lagrange ( $\\mathbf{\\alpha_i}$ ) resulten ser **mayores a cero** son los **Vectores de Soporte (VS)**. Estos son los puntos que definen el margen óptimo.\n\n")
            self._append_results("* **Separador Óptimo:** Una vez encontradas las $\\boldsymbol{\\alpha}$ óptimas, se pueden usar para calcular el vector de pesos $\\mathbf{w}$ y el sesgo $b$, que definen el hiperplano separador óptimo.\n\n")
            self._append_results("* **Generalidad:** Esta formulación permite aplicar el mismo método para:\n\n")
            self._append_results("    * **Más dimensiones (R):** La fórmula $G_{ij}$ sigue siendo válida.\n\n")
            self._append_results(f"    * **Más ejemplos ($x_n$):** Las sumatorias se extienden hasta $n$.\n\n")
            self._append_results("    * **Ejercicios similares:** Solo se requiere recalcular $G_{ij}$ con los nuevos puntos.\n\n")
            
        except Exception as e:
            import traceback
            messagebox.showerror("Error", f"Error al calcular:\n{e}\n\n{traceback.format_exc()}")
    
    def _append_results(self, text):
        """Agrega texto a los resultados, formateando fórmulas matemáticas."""
        formatted_text = format_math_text(text)
        self.results_text.insert(tk.END, formatted_text)
        self.results_text.see(tk.END)
    
    def update_font_size(self):
        """Actualiza el tamaño de fuente del área de resultados."""
        font_size = self.font_size_var.get()
        self.results_text.config(font=('Courier New', font_size))
    
    def copy_results(self):
        """Copia los resultados al portapapeles."""
        try:
            content = self.results_text.get("1.0", tk.END)
            self.window.clipboard_clear()
            self.window.clipboard_append(content)
            messagebox.showinfo("Copiado", "Resultados copiados al portapapeles.")
        except Exception as e:
            messagebox.showerror("Error", f"Error al copiar:\n{e}")
    
    def save_exercise(self):
        """Guarda un ejercicio en un archivo JSON."""
        try:
            self._update_data()
            
            if not self.vectors or not self.classes:
                messagebox.showwarning("Advertencia", "No hay datos para guardar.")
                return
            
            filename = filedialog.asksaveasfilename(
                defaultextension=".json",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
                initialfile="svm_dual_ejercicio.json",
                parent=self.window
            )
            
            if filename:
                exercise_data = {
                    "num_dimensions": self.num_dimensions,
                    "vectors": self.vectors,
                    "classes": self.classes
                }
                
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(exercise_data, f, indent=2, ensure_ascii=False)
                
                messagebox.showinfo("Éxito", f"Ejercicio guardado en:\n{filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Error al guardar ejercicio:\n{e}")

    def _collect_exercise_data(self):
        """Construye la configuración actual del ejercicio."""
        self._update_data()

        if not self.vectors or not self.classes:
            raise ValueError("Debe agregar vectores y clases antes de guardar el ejemplo.")

        return {
            "num_dimensions": self.num_dimensions,
            "vectors": deepcopy(self.vectors),
            "classes": deepcopy(self.classes),
        }

    def save_as_example(self):
        """Guarda el ejercicio actual como ejemplo para el selector global."""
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
            "Agregue una breve descripción del ejemplo:",
            parent=self.window
        )

        example = {
            "key": f"user_svm_{uuid.uuid4().hex[:8]}",
            "title": title,
            "description": description or "Ejercicio guardado desde SVM Dual.",
            "data": exercise_data,
        }

        try:
            add_example("svm_dual", example)
            messagebox.showinfo("Ejemplo guardado", "El ejercicio se añadió a los ejemplos disponibles.")
        except Exception as err:
            messagebox.showerror("Error", f"No se pudo guardar el ejemplo:\n{err}")
    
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
    
    def _apply_exercise_data(self, exercise_data):
        """Carga la información de un ejercicio en la UI."""
        if 'num_dimensions' in exercise_data:
            self.dimensions_var.set(str(exercise_data['num_dimensions']))
            self.num_dimensions = exercise_data['num_dimensions']
        
        if 'vectors' in exercise_data and 'classes' in exercise_data:
            vectors = exercise_data['vectors']
            classes = exercise_data['classes']
            
            self.num_vectors_var.set(str(len(vectors)))
            self._setup_vectors()
            
            for i, (vector, clase) in enumerate(zip(vectors, classes), 1):
                if i in self.vector_vars:
                    for d in range(1, self.num_dimensions + 1):
                        coord_key = f'x{d}'
                        if coord_key in self.vector_vars[i] and d-1 < len(vector):
                            self.vector_vars[i][coord_key].set(str(vector[d-1]))
                    if i in self.class_vars:
                        self.class_vars[i].set(str(clase))
        
        self._update_scroll()
    
    def open_examples(self):
        """Abre los ejemplos guiados de SVM Dual."""
        ExampleSelectorDialog(
            self.window,
            "svm_dual",
            self._apply_exercise_data,
            validator=self._validate_example_data
        )
    
    def _validate_example_data(self, data):
        """Valida que los datos del ejemplo estén completos."""
        required = ['vectors', 'classes', 'num_dimensions']
        for field in required:
            if field not in data:
                raise ValueError(f"Falta el campo '{field}' en el ejemplo.")
        
        if len(data['vectors']) != len(data['classes']):
            raise ValueError("El número de vectores debe coincidir con el número de clases.")
        
        for vector in data['vectors']:
            if len(vector) != data['num_dimensions']:
                raise ValueError(f"Todos los vectores deben tener {data['num_dimensions']} dimensiones.")
    
    def clear_all(self):
        """Limpia todos los datos y resultados."""
        self.results_text.delete("1.0", tk.END)
        self.num_vectors_var.set("3")
        self.dimensions_var.set("2")
        
        for widget in self.vectors_frame.winfo_children():
            widget.destroy()
        
        self.vector_vars = {}
        self.class_vars = {}
        self.vectors = []
        self.classes = []


def open_svm_dual_view(master):
    """Helper para abrir la vista desde el menú principal."""
    return SVMDualView(master)


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    SVMDualView(root)
    root.mainloop()

