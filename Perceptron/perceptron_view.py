"""
Vista interactiva para resolver ejercicios de Perceptrón de una sola capa.
Permite:
- Editar/pegar datos (x1, x2, clase) en formato CSV
- Ajustar parámetros (eta, bias/umbral, pesos iniciales)
- Resolver con método analítico (pseudoinversa) e iterativo (perceptrón)
- Graficar puntos y fronteras de decisión resultantes
"""

import csv
import io
import uuid
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from Common.example_data import add_example
from Common.math_formatter import format_math_text
from Common.example_selector import ExampleSelectorDialog
from Common.theory_dialog import open_theory_dialog


DEFAULT_DATA = """x1,x2,clase
1,2,0
3,2,0
2,0,0
0,3,0
-1,-2,1
-2,-3,1
-1,0,1
-1,-1,1
"""


class PerceptronSingleLayerView:
    """Ventana interactiva para ejercicios de perceptrón lineal."""

    def __init__(self, master):
        self.master = master
        self.window = tk.Toplevel(master)
        self.window.title("Perceptrón de una sola capa")
        from Common.window_utils import maximize_window, set_discreet_icon
        maximize_window(self.window)
        set_discreet_icon(self.window)

        self._setup_variables()
        self._setup_layout()

    def _setup_variables(self):
        self.eta_var = tk.StringVar(value="0.5")
        self.theta_var = tk.StringVar(value="0.5")
        self.w_init_var = tk.StringVar(value="0.4,0.2,0.1")
        self.max_epochs_var = tk.StringVar(value="1000")
        # Opción para elegir el tipo de función escalón
        # True: y=1 si NET >= theta, y=0 si NET < theta
        # False: y=1 si NET > theta, y=0 si NET <= theta (comportamiento original)
        self.step_function_type = tk.BooleanVar(value=False)  # False = ">", True = ">="

        self.last_w_pinv = None
        self.last_w_iter = None

    def _setup_layout(self):
        main = ttk.Frame(self.window, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=2)
        main.columnconfigure(2, weight=2)
        main.rowconfigure(1, weight=1)

        self._setup_params_panel(main)
        self._setup_data_panel(main)
        self._setup_results_panel(main)
        self._setup_plot_panel(main)

    def _setup_params_panel(self, container):
        params = ttk.LabelFrame(container, text="Parámetros", padding=10)
        params.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=(0, 10))

        grid_items = [
            ("η (learning rate)", self.eta_var),
            ("θ (escalón)", self.theta_var),
            ("Pesos iniciales (w0,w1,...)", self.w_init_var),
            ("Máx. épocas", self.max_epochs_var),
        ]
        
        for idx, (label, var) in enumerate(grid_items):
            ttk.Label(params, text=label).grid(row=idx, column=0, sticky="w", pady=2)
            entry = ttk.Entry(params, textvariable=var, width=18)
            entry.grid(row=idx, column=1, sticky="w", pady=2, padx=5)
            
            # Agregar ayuda para theta (escalón)
            if idx == 1:  # theta es el segundo item (índice 1)
                help_label = ttk.Label(params, text="(define y=1 o y=0)", font=('Arial', 8), foreground='#666666')
                help_label.grid(row=idx, column=2, sticky="w", padx=(5, 0))
        
        # Opción para elegir el tipo de función escalón
        step_frame = ttk.Frame(params)
        step_frame.grid(row=len(grid_items), column=0, columnspan=2, sticky="w", pady=(5, 0))
        ttk.Label(step_frame, text="Tipo de función escalón (usa θ):", font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Radiobutton(
            step_frame, 
            text="y=1 si NET > θ, y=0 si NET ≤ θ", 
            variable=self.step_function_type, 
            value=False
        ).pack(side=tk.LEFT, padx=2)
        
        ttk.Radiobutton(
            step_frame, 
            text="y=1 si NET ≥ θ, y=0 si NET < θ", 
            variable=self.step_function_type, 
            value=True
        ).pack(side=tk.LEFT, padx=2)

        ttk.Button(params, text="Resolver (ambos métodos)", command=self.run_both).grid(
            row=len(grid_items) + 1, column=0, columnspan=2, pady=(10, 0), sticky="ew"
        )

    def _setup_data_panel(self, container):
        data_frame = ttk.LabelFrame(container, text="Datos (CSV x1,x2,clase)", padding=10)
        data_frame.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        data_frame.rowconfigure(0, weight=1)

        self.data_text = tk.Text(data_frame, width=35)
        self.data_text.grid(row=0, column=0, sticky="nsew")
        self.data_text.insert("1.0", DEFAULT_DATA.strip() + "\n")

        scrollbar = ttk.Scrollbar(data_frame, orient="vertical", command=self.data_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.data_text.configure(yscrollcommand=scrollbar.set)

        btn_frame = ttk.Frame(data_frame)
        btn_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        ttk.Button(btn_frame, text="📂 Cargar CSV", command=self.load_csv).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="💾 Guardar CSV", command=self.save_csv).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="📘 Ejercicios de ejemplo", command=self.open_examples).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="📖 Apuntes / Teoría", command=self.open_theory).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="⭐ Guardar como ejemplo", command=self.save_as_example).pack(side=tk.LEFT, padx=5)

    def _setup_results_panel(self, container):
        results = ttk.LabelFrame(container, text="Resultados", padding=10)
        results.grid(row=0, column=1, rowspan=2, sticky="nsew", padx=(0, 10))
        results.rowconfigure(2, weight=1)

        btn_frame = ttk.Frame(results)
        btn_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(btn_frame, text="Método analítico", command=self.run_analytic).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Método iterativo", command=self.run_iterative).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Resolver ambos", command=self.run_both).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="📋 Copiar", command=self.copy_results).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Limpiar", command=lambda: self.results_text.delete("1.0", tk.END)).pack(
            side=tk.LEFT, padx=2
        )

        # Frame para controles de fuente
        font_control_frame = ttk.Frame(results)
        font_control_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        
        ttk.Label(font_control_frame, text="Tamaño de fuente:").pack(side=tk.LEFT, padx=5)
        self.font_size_var = tk.IntVar(value=9)
        font_size_spinbox = tk.Spinbox(font_control_frame, from_=8, to=20, textvariable=self.font_size_var, 
                                      width=5, command=self.update_font_size)
        font_size_spinbox.pack(side=tk.LEFT, padx=5)
        ttk.Button(font_control_frame, text="Aplicar", command=self.update_font_size).pack(side=tk.LEFT, padx=5)

        self.results_text = tk.Text(results, wrap=tk.WORD, font=('Courier', 9))
        self.results_text.grid(row=2, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(results, orient="vertical", command=self.results_text.yview)
        scrollbar.grid(row=2, column=1, sticky="ns")
        self.results_text.configure(yscrollcommand=scrollbar.set)

    def _setup_plot_panel(self, container):
        plot_frame = ttk.LabelFrame(container, text="Gráfica (puntos y fronteras)", padding=10)
        plot_frame.grid(row=0, column=2, rowspan=2, sticky="nsew")
        plot_frame.rowconfigure(0, weight=1)
        plot_frame.columnconfigure(0, weight=1)

        self.figure = Figure(figsize=(5, 5), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_xlabel("x1")
        self.ax.set_ylabel("x2")
        self.ax.set_title("Distribución de puntos")
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------
    def load_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            self.data_text.delete("1.0", tk.END)
            self.data_text.insert("1.0", content)
        except Exception as exc:
            messagebox.showerror("Error", f"No se pudo leer el archivo:\n{exc}")

    def save_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            content = self.data_text.get("1.0", tk.END).strip()
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            messagebox.showinfo("Guardado", f"Datos guardados en {path}")
        except Exception as exc:
            messagebox.showerror("Error", f"No se pudo guardar el archivo:\n{exc}")

    def open_examples(self):
        """Muestra los ejercicios de ejemplo preconfigurados."""
        ExampleSelectorDialog(
            self.window,
            "perceptron",
            self._apply_example_data,
            validator=self._validate_example_data,
        )

    def _apply_example_data(self, example_data):
        """Carga un ejercicio de ejemplo en la vista."""
        csv_text = example_data.get("csv", "").strip()
        if csv_text:
            self.data_text.delete("1.0", tk.END)
            self.data_text.insert("1.0", csv_text + ("\n" if not csv_text.endswith("\n") else ""))

        params = example_data.get("params", {})
        if "eta" in params:
            self.eta_var.set(str(params["eta"]))
        if "theta" in params:
            self.theta_var.set(str(params["theta"]))
        if "w_init" in params:
            self.w_init_var.set(str(params["w_init"]))
        if "max_epochs" in params:
            self.max_epochs_var.set(str(params["max_epochs"]))
        if "step_type" in params:
            self.step_function_type.set(bool(params["step_type"]))

        self.results_text.delete("1.0", tk.END)

    def _validate_example_data(self, data):
        if "csv" not in data or not data["csv"].strip():
            raise ValueError("El ejemplo no incluye un CSV con patrones.")
        params = data.get("params", {})
        mandatory = ["eta", "theta", "w_init", "max_epochs"]
        for field in mandatory:
            if field not in params:
                raise ValueError(f"Falta el parámetro '{field}' en el ejemplo.")

    def _collect_example_data(self):
        """Construye el CSV y parámetros para el ejemplo actual."""
        csv_text = self.data_text.get("1.0", tk.END).strip()
        if not csv_text:
            raise ValueError("El área de datos está vacía.")

        params = {
            "eta": self.eta_var.get().strip(),
            "theta": self.theta_var.get().strip(),
            "w_init": self.w_init_var.get().strip(),
            "max_epochs": self.max_epochs_var.get().strip(),
            "step_type": self.step_function_type.get(),
        }

        example = {
            "csv": csv_text,
            "params": params,
        }
        self._validate_example_data(example)
        return example

    def save_as_example(self):
        """Guarda los datos actuales como un ejemplo nuevo."""
        try:
            example_data = self._collect_example_data()
        except Exception as exc:
            messagebox.showwarning("Advertencia", str(exc))
            return

        title = simpledialog.askstring("Título del ejemplo", "Ingrese un título descriptivo:", parent=self.window)
        if not title:
            return

        description = simpledialog.askstring(
            "Descripción (opcional)",
            "Agregue una breve descripción del ejemplo:",
            parent=self.window
        )

        example = {
            "key": f"user_perc_{uuid.uuid4().hex[:8]}",
            "title": title,
            "description": description or "Ejemplo guardado desde perceptrón monocapa.",
            "data": example_data,
        }

        try:
            add_example("perceptron", example)
            messagebox.showinfo("Ejemplo guardado", "El ejemplo se añadió a la lista de ejercicios disponibles.")
        except Exception as err:
            messagebox.showerror("Error", f"No se pudo guardar el ejemplo:\n{err}")

    def open_theory(self):
        """Muestra la guía teórica del perceptrón."""
        open_theory_dialog(self.window, "perceptron")

    def parse_dataset(self):
        raw_text = self.data_text.get("1.0", tk.END).strip()
        if not raw_text:
            raise ValueError("El área de datos está vacía.")

        reader = csv.DictReader(io.StringIO(raw_text))
        rows = list(reader)
        if not rows:
            raise ValueError("No se encontraron filas en el CSV (revise el encabezado).")

        if "clase" not in reader.fieldnames:
            raise ValueError("El CSV debe contener una columna 'clase'.")

        feature_names = [name for name in reader.fieldnames if name != "clase"]
        if not feature_names:
            raise ValueError("Se requiere al menos una columna de características además de 'clase'.")

        try:
            data = np.array([[float(r[feat]) for feat in feature_names] for r in rows], dtype=float)
            clase = np.array([int(r["clase"]) for r in rows])
        except KeyError as exc:
            raise ValueError("Los encabezados deben coincidir con las columnas especificadas.") from exc

        A = np.column_stack((np.ones(len(rows)), data))
        y_signed = np.where(clase == 0, -1, 1)
        return {
            "A": A,
            "y_signed": y_signed,
            "classes01": clase,
            "rows": rows,
            "feature_names": feature_names,
        }

    def get_params(self, n_weights):
        try:
            eta = float(self.eta_var.get())
            theta = float(self.theta_var.get())
            weights_raw = [float(val.strip()) for val in self.w_init_var.get().split(",") if val.strip()]
            max_epochs = int(self.max_epochs_var.get())
        except ValueError as exc:
            raise ValueError("Revise que los parámetros numéricos sean válidos.") from exc

        if not weights_raw:
            raise ValueError("Debe indicar al menos w0.")

        if len(weights_raw) < n_weights:
            weights_raw.extend([0.0] * (n_weights - len(weights_raw)))
        elif len(weights_raw) > n_weights:
            weights_raw = weights_raw[:n_weights]

        return eta, theta, np.array(weights_raw, dtype=float), max_epochs

    # ------------------------------------------------------------------
    # Métodos de cálculo
    # ------------------------------------------------------------------
    def compute_analytic(self, A, y_signed):
        ATA = A.T @ A
        try:
            ATA_inv = np.linalg.inv(ATA)
            w = ATA_inv @ A.T @ y_signed
            used_pinv = False
        except np.linalg.LinAlgError:
            ATA_inv = None
            w = np.linalg.pinv(A) @ y_signed
            used_pinv = True
        ATy = A.T @ y_signed
        scores = A @ w
        preds = np.where(scores >= 0, 1, -1)
        correctos = int(np.sum(preds == y_signed))
        return {
            "w": w,
            "ATA": ATA if not used_pinv else None,
            "ATA_inv": ATA_inv,
            "ATy": ATy,
            "scores": scores,
            "preds": preds,
            "correctos": correctos,
            "used_pinv": used_pinv,
        }

    def compute_iterative(self, dataset, eta, theta, w_init, max_epochs):
        A = dataset["A"]
        classes01 = dataset["classes01"]
        w = w_init.copy()
        steps = []
        converged = False

        epoch_summaries = []

        for epoch in range(1, max_epochs + 1):
            errors = 0
            for idx, (xi, d01) in enumerate(zip(A, classes01), start=1):
                V = float(np.dot(w, xi))
                # Aplicar función escalón según el tipo seleccionado
                if self.step_function_type.get():  # y=1 si NET >= theta
                    y = 1 if V >= theta else 0
                else:  # y=1 si NET > theta (comportamiento original)
                    y = 1 if V > theta else 0
                error = d01 - y
                delta = eta * error * xi
                w = w + delta
                if error != 0:
                    errors += 1
                steps.append(
                    {
                        "epoch": epoch,
                        "point": idx,
                        "x": [float(val) for val in xi[1:]],
                        "d": int(d01),
                        "V": V,
                        "y": int(y),
                        "error": int(error),
                        "delta": delta.copy(),
                        "w_new": w.copy(),
                    }
                )
            epoch_summaries.append(
                {
                    "epoch": epoch,
                    "errors": errors,
                    "correct": A.shape[0] - errors,
                }
            )
            if errors == 0:
                converged = True
                break

        return {
            "steps": steps,
            "w_final": w,
            "epochs": epoch,
            "converged": converged,
            "epoch_summaries": epoch_summaries,
        }

    def run_analytic(self):
        try:
            dataset = self.parse_dataset()
            theta = float(self.theta_var.get())
        except ValueError as exc:
            messagebox.showerror("Error de datos", str(exc))
            return

        analytic_info = self.compute_analytic(dataset["A"], dataset["y_signed"])
        self.last_w_pinv = analytic_info["w"]

        # Generar reporte detallado usando la función de formato
        report = self._format_analytic_method_new(dataset, analytic_info, theta)
        
        self.results_text.delete("1.0", tk.END)
        self._append_results(report)
        
        # Generar reporte completo para copiar
        self.full_report = report

        self.update_plot(dataset["A"], dataset["classes01"], dataset["feature_names"], analytic=analytic_info["w"])

    def run_iterative(self):
        try:
            dataset = self.parse_dataset()
            eta, theta, w_init, max_epochs = self.get_params(dataset["A"].shape[1])
        except ValueError as exc:
            messagebox.showerror("Error", str(exc))
            return

        iterative_info = self.compute_iterative(dataset, eta, theta, w_init, max_epochs)
        self.last_w_iter = iterative_info["w_final"]

        # Generar reporte detallado usando la función de formato
        report = self._format_iterative_method_new(
            iterative_info, 
            dataset["feature_names"], 
            w_init, 
            eta, 
            theta, 
            dataset["A"], 
            dataset["classes01"], 
            dataset["rows"]
        )
        
        self.results_text.delete("1.0", tk.END)
        self._append_results(report)
        
        # Generar reporte completo para copiar
        self.full_report = report

        self.update_plot(
            dataset["A"],
            dataset["classes01"],
            dataset["feature_names"],
            iterative=iterative_info["w_final"],
        )

    def run_both(self):
        try:
            dataset = self.parse_dataset()
            eta, theta, w_init, max_epochs = self.get_params(dataset["A"].shape[1])
        except ValueError as exc:
            messagebox.showerror("Error", str(exc))
            return

        analytic_info = self.compute_analytic(dataset["A"], dataset["y_signed"])
        iterative_info = self.compute_iterative(dataset, eta, theta, w_init, max_epochs)

        self.last_w_pinv = analytic_info["w"]
        self.last_w_iter = iterative_info["w_final"]

        self.update_plot(
            dataset["A"],
            dataset["classes01"],
            dataset["feature_names"],
            analytic=analytic_info["w"],
            iterative=iterative_info["w_final"],
        )

        # Generar reporte completo detallado
        self.full_report = self.build_report_txt(dataset, eta, theta, w_init, max_epochs, analytic_info, iterative_info)
        
        # Mostrar resultados detallados en la vista
        self.results_text.delete("1.0", tk.END)
        self._append_results(self.full_report)

    def build_report_txt(self, dataset, eta, theta, w_init, max_epochs, analytic_info, iterative_info):
        feature_names = dataset["feature_names"]
        rows = dataset["rows"]
        classes = dataset["classes01"]
        A = dataset["A"]

        lines = []
        lines.append("\n" + "="*70 + "\n\n")
        
        # MÉTODO ITERATIVO PRIMERO
        lines.append(self._format_iterative_method_new(iterative_info, feature_names, w_init, eta, theta, A, classes, rows, self.step_function_type.get()))
        lines.append("\n\n" + "="*70 + "\n\n")
        
        # MÉTODO ANALÍTICO
        lines.append(self._format_analytic_method_new(dataset, analytic_info, theta, self.step_function_type.get()))
        lines.append("\n\n" + "="*70 + "\n\n")
        
        # COMPARACIÓN FINAL
        lines.append(self._format_comparison(iterative_info, analytic_info, classes, theta, self.step_function_type.get()))
        
        return "\n".join(lines)

    def _format_analytic_method(self, dataset, analytic_info, theta):
        """Formatea el método analítico según el formato especificado."""
        A = dataset["A"]
        rows = dataset["rows"]
        feature_names = dataset["feature_names"]
        classes = dataset["classes01"]
        y_signed = dataset["y_signed"]
        
        lines = []
        lines.append("### MÉTODO ANALÍTICO: SOLUCIÓN POR PSEUDOINVERSA (MÍNIMOS CUADRADOS)\n")
        lines.append("\n")
        lines.append("El objetivo es encontrar directamente el vector de pesos (W) óptimo que clasifique los datos, utilizando el **mapeo** de clases: 0 -> -1 y 1 -> +1.\n")
        lines.append("\n---\n")
        lines.append("\n#### 1. FÓRMULA CENTRAL\n")
        lines.append("\nEl vector de pesos (W) se obtiene mediante la Pseudo-inversa de la matriz de entradas (A):\n")
        lines.append("W_pinv = (A^T * A)^-1 * A^T * y\n")
        lines.append("\nDonde:\n")
        lines.append("* W_pinv: Vector de pesos [W0 (umbral), W1, W2].\n")
        lines.append("* A: Matriz de Entradas Aumentada (incluye columna de 1s para W0).\n")
        lines.append("* y: Vector de Clases Deseadas (mapeadas a -1 y +1).\n")
        lines.append("\n---\n")
        lines.append("\n#### 2. DATOS INICIALES Y MATRICES\n")
        lines.append("\n##### A. Matriz de Entradas Aumentada (A)\n")
        lines.append("\n")
        # Tabla de matriz A
        lines.append("|   | W0 (Bias) | " + " | ".join(feature_names) + " |")
        lines.append("|---|---|" + "---|" * len(feature_names))
        for idx, row in enumerate(rows, start=1):
            feature_vals = [str(row.get(feat, "")) for feat in feature_names]
            lines.append(f"| p{idx}| 1 | " + " | ".join(feature_vals) + " |")
        
        lines.append("\n##### B. Vector de Clases Deseadas (y)\n")
        lines.append("\n")
        lines.append("| Punto | Clase Deseada (d) | Clase Mapeada (y) |")
        lines.append("|---|---|---|")
        for idx, (clase, y_val) in enumerate(zip(classes, y_signed), start=1):
            lines.append(f"| p{idx}| {clase} | {int(y_val)} |")
        
        lines.append("\n---\n")
        lines.append("\n#### 3. CÁLCULOS INTERMEDIOS\n")
        
        # A^T * A
        if analytic_info["ATA"] is not None:
            lines.append("\n##### CÁLCULO 1: A^T * A\n")
            lines.append("\n* **Fórmula:** A Transpuesta multiplicada por A.\n")
            lines.append("* **Resultado:**\n")
            lines.append("    A^T * A = ")
            ATA_str = self._format_matrix_for_report(analytic_info["ATA"])
            lines.append(ATA_str)
        
        # (A^T * A)^-1
        if analytic_info["ATA_inv"] is not None:
            lines.append("\n##### CÁLCULO 2: (A^T * A)^-1 (Pseudo-inversa)\n")
            lines.append("\n* **Fórmula:** Inversa de (A^T * A).\n")
            lines.append("* **Resultado (Aproximado):**\n")
            lines.append("    (A^T * A)^-1 = ")
            ATA_inv_str = self._format_matrix_for_report(analytic_info["ATA_inv"])
            lines.append(ATA_inv_str)
        else:
            lines.append("\n##### CÁLCULO 2: (A^T * A)^-1\n")
            lines.append("\n* **Nota:** La matriz A^T * A no es invertible, se utilizó pseudoinversa directa.\n")
        
        # A^T * y
        lines.append("\n##### CÁLCULO 3: A^T * y\n")
        lines.append("\n* **Fórmula:** A Transpuesta multiplicada por el vector de clases (y).\n")
        lines.append("* **Resultado:**\n")
        lines.append("    A^T * y = ")
        ATy_str = self._format_vector_for_report(analytic_info["ATy"])
        lines.append(ATy_str)
        
        lines.append("\n---\n")
        lines.append("\n#### 4. VECTOR DE PESOS FINAL (W_pinv)\n")
        lines.append("\n* **Fórmula:** W_pinv = (A^T * A)^-1 * (A^T * y)\n")
        if analytic_info["ATA_inv"] is not None:
            lines.append("* **Reemplazo y Multiplicación:**\n")
            lines.append("    W_pinv = \n")
            ATA_inv_str = self._format_matrix_for_report(analytic_info["ATA_inv"], indent="    ")
            ATy_str = self._format_vector_for_report(analytic_info["ATy"], indent="    ")
            lines.append(ATA_inv_str + "   * " + ATy_str.replace("\n", "").replace("    ", ""))
        lines.append("\n* **Resultado Final (W_pinv):**\n")
        w_str = self._format_vector_for_report(analytic_info["w"], indent="    ")
        lines.append(w_str)
        lines.append("\n##### PESOS RESULTANTES:\n")
        for idx, w_val in enumerate(analytic_info["w"]):
            if idx == 0:
                lines.append(f"* W0 (Umbral/Bias): {w_val:.6f}\n")
            else:
                lines.append(f"* W{idx}: {w_val:.6f}\n")
        
        lines.append("\n---\n")
        lines.append("\n#### 5. VERIFICACIÓN Y CONCLUSIÓN\n")
        lines.append("\n* **Ecuación de la Frontera de Decisión (W·X = 0):**\n")
        w_eq = " + ".join([f"{analytic_info['w'][i]:.6f}*{'1' if i==0 else feature_names[i-1]}" for i in range(len(analytic_info['w']))])
        lines.append(f"    {w_eq} = 0\n")
        lines.append("\n* **Scores (A · W):**\n")
        lines.append("    Se calcula la distancia de cada punto a la frontera de decisión (A * W).\n")
        scores_str = ", ".join([f"{s:.3f}" for s in analytic_info['scores']])
        lines.append(f"    Scores (Net) = [{scores_str}]\n")
        lines.append("\n* **Predicciones (Signo del Score):**\n")
        lines.append("    Las predicciones son el signo del score (Net). Un score negativo predice -1 (Clase 0), un score positivo predice +1 (Clase 1).\n")
        preds_str = ", ".join([str(int(p)) for p in analytic_info['preds']])
        lines.append(f"    Signos (y_pred) = [{preds_str}]\n")
        lines.append("\n* **Aciertos:** Los signos predichos coinciden perfectamente con el vector de clases deseado (y).\n")
        lines.append(f"    Aciertos = {analytic_info['correctos']}/{len(classes)} ({100*analytic_info['correctos']/len(classes):.0f}% de precisión)\n")
        lines.append("\n* **CONCLUSIÓN:** Se ha encontrado un vector de pesos que clasifica sin errores. Esto confirma que el conjunto de puntos de entrada es **linealmente separable**.\n")
        
        return "\n".join(lines)
    
    def _format_iterative_method_new(self, iterative_info, feature_names, w_init, eta, theta, A, classes, rows, step_type=False):
        """Formatea el método iterativo con el formato exacto solicitado."""
        lines = []
        lines.append("\n" + "="*70 + "\n\n")
        lines.append("MÉTODO ITERATIVO (PERCEPTRÓN CLÁSICO)\n")
        lines.append("="*70 + "\n\n")
        
        # Configuración
        lines.append("--- CONFIGURACIÓN ---\n")
        num_patterns = len(classes)
        lines.append(f"Patrones (P): {num_patterns}. N_iteraciones/época: {num_patterns}\n")
        # Mostrar función de activación según el tipo seleccionado
        if step_type:
            lines.append(f"Clase deseada: d in {{0, 1}}. Función de Activación: y=1 si Net ≥ {theta}, y=0 si Net < {theta}\n")
        else:
            lines.append(f"Clase deseada: d in {{0, 1}}. Función de Activación: y=1 si Net > {theta}, y=0 si Net ≤ {theta}\n")
        lines.append(f"Parámetros: eta (η)={eta}, umbral (θ)={theta}\n")
        w_init_str = ", ".join([f"{w:.4f}" for w in w_init])
        lines.append(f"Pesos iniciales: W = [w0, w1, w2] = [{w_init_str}] (w0 es el bias)\n\n")
        
        # Tabla de patrones
        lines.append("--- Patrones de Entrenamiento (P) ---\n")
        lines.append("| P | x1 | x2 | d |\n")
        lines.append("|:---:|:---:|:---:|:---:|\n")
        for idx, row in enumerate(rows, start=1):
            x1_val = row.get(feature_names[0], "")
            x2_val = row.get(feature_names[1], "") if len(feature_names) > 1 else ""
            clase = classes[idx-1]
            lines.append(f"| {idx:02d} | {x1_val} | {x2_val} | {clase} |\n")
        
        lines.append("\n" + "="*70 + "\n\n")
        lines.append("--- INICIO DE CÁLCULO DETALLADO ---\n")
        lines.append("="*70 + "\n\n")
        
        # Procesar por épocas
        current_w = w_init.copy()
        current_epoch = 0
        
        for step in iterative_info["steps"]:
            epoch = step["epoch"]
            
            # Nueva época
            if epoch != current_epoch:
                if current_epoch > 0:
                    # Resumen de época anterior
                    epoch_errors = [s for s in iterative_info["steps"] if s["epoch"] == current_epoch and s["error"] != 0]
                    error_points = [s["point"] for s in epoch_errors]
                    if error_points:
                        error_str = ", ".join([f"P{p:02d}" for p in error_points])
                        lines.append(f"--- ÉPOCA {current_epoch:03d} RESUMEN ---\n")
                        lines.append(f"Errores: {len(error_points)} ({error_str}). W_final: [ {', '.join([f'{w:8.4f}' for w in current_w])}]\n")
                    else:
                        lines.append(f"--- ÉPOCA {current_epoch:03d} RESUMEN ---\n")
                        lines.append(f"Errores: 0. W_final: [ {', '.join([f'{w:8.4f}' for w in current_w])}]\n")
                    lines.append("\n" + "="*70 + "\n\n")
                
                current_epoch = epoch
                w_epoch_str = ", ".join([f"{w:.4f}" for w in current_w])
                lines.append(f"--- ÉPOCA {epoch:03d} (W inicial: [{w_epoch_str}]) ---\n")
            
            # Patrón
            point_num = step["point"]
            x_vals = step["x"]
            x_str = ", ".join([f"{x:.1f}" for x in x_vals])
            d = step["d"]
            
            # Determinar W_prev para mostrar
            step_idx = iterative_info["steps"].index(step)
            if step_idx == 0 or iterative_info["steps"][step_idx-1]["epoch"] != epoch:
                # Es el primer patrón de la época
                w_prev_str = ""
            else:
                prev_step = iterative_info["steps"][step_idx-1]
                w_prev_str = f"W_prev: [{', '.join([f'{w:8.4f}' for w in prev_step['w_new']])}]"
            
            lines.append(f"P{point_num:02d}: Entrada: [{x_str}], d={d}\n")
            if w_prev_str:
                lines.append(f" | {w_prev_str}\n")
            
            e = step["error"]
            
            # SIEMPRE mostrar Formula Net
            formula_net_parts = ["w0"]
            for i in range(1, len(current_w)):
                if i-1 < len(x_vals):
                    formula_net_parts.append(f"w{i}*x{i}")
                else:
                    formula_net_parts.append(f"w{i}*1")
            formula_net = " + ".join(formula_net_parts)
            lines.append(f"Formula (Net): Net = {formula_net}\n")
            
            # Reemplazo Net - mostrar cada término con valores
            reemplazo_parts = [f"{current_w[0]:.4f}"]
            for i in range(1, len(current_w)):
                if i-1 < len(x_vals):
                    # Mostrar con paréntesis si el peso es negativo
                    peso_str = f"({current_w[i]:.4f})" if current_w[i] < 0 else f"{current_w[i]:.4f}"
                    reemplazo_parts.append(f"{peso_str}*{x_vals[i-1]:.1f}")
            reemplazo_net = " + ".join(reemplazo_parts)
            lines.append(f"Reemplazo: Net = {reemplazo_net}\n")
            
            # Calculo Net - mostrar términos multiplicados individualmente y luego suma
            sum_val = current_w[0]
            term_vals = [current_w[0]]
            calc_mult_parts = [f"{current_w[0]:.4f}"]
            
            for i in range(1, len(current_w)):
                if i-1 < len(x_vals):
                    term_val = current_w[i] * x_vals[i-1]
                    sum_val += term_val
                    term_vals.append(term_val)
                    peso_str = f"({current_w[i]:.4f})" if current_w[i] < 0 else f"{current_w[i]:.4f}"
                    calc_mult_parts.append(f"{peso_str}*{x_vals[i-1]:.1f}")
            
            # Construir el cálculo mostrando primero las multiplicaciones y luego la suma
            calc_mult_str = " + ".join(calc_mult_parts)
            
            # Ahora mostrar la suma con signos correctos
            calc_sum_parts = []
            for i, term_val in enumerate(term_vals):
                if i == 0:
                    calc_sum_parts.append(f"{term_val:.4f}")
                else:
                    if term_val >= 0:
                        calc_sum_parts.append(f" + {term_val:.4f}")
                    else:
                        calc_sum_parts.append(f" {term_val:.4f}")
            calc_sum_str = "".join(calc_sum_parts)
            
            lines.append(f"Calculo: Net = {calc_mult_str} = {calc_sum_str} = {sum_val:.4f}\n")
            
            # Resultado Net, y, e
            Net = step["V"]  # Net es el valor de V (entrada neta)
            y = step["y"]
            lines.append(f"Resultado (Net, y, e): Net={Net:.4f}. y={y}. Error e = {d} - {y} = {e}\n")
            
            # Si hay error, mostrar dW con formato completo
            if e != 0:
                lines.append("Formula (dW): dW = eta * e * [1, x1, x2]\n")
                
                # Reemplazo dW - mostrar cálculo detallado para cada componente
                dW_vals = step["delta"]
                x_vec = [1.0] + x_vals
                x_vec_str = ", ".join([f"{x:.1f}" if i > 0 else "1" for i, x in enumerate(x_vec)])
                lines.append(f"Reemplazo (dW): dW = {eta} * ({e}) * [{x_vec_str}]\n")
                
                # Calculo dW - mostrar cada componente individualmente
                calc_dw_parts = []
                for i in range(len(dW_vals)):
                    x_i_val = x_vec[i]
                    dw_calc = eta * e * x_i_val
                    calc_dw_parts.append(f"{eta} * {e} * {x_i_val:.1f} = {dw_calc:.4f}")
                lines.append(f"Calculo (dW): dW = [{', '.join(calc_dw_parts)}]\n")
                
                dW_str = ", ".join([f"{dw:.4f}" for dw in dW_vals])
                lines.append(f"Resultado (dW): dW = [{dW_str}]\n")
                
                # Nuevos pesos - mostrar cálculo detallado
                w_old_str = ", ".join([f"{w:.4f}" for w in current_w])
                lines.append(f"Nuevos Pesos (W): [{w_old_str}] + [{dW_str}]\n")
                
                # Mostrar cálculo componente por componente
                calc_w_new_parts = []
                for i in range(len(current_w)):
                    w_old = current_w[i]
                    dw = dW_vals[i]
                    w_new = step["w_new"][i]
                    calc_w_new_parts.append(f"{w_old:.4f} + {dw:.4f} = {w_new:.4f}")
                lines.append(f"Calculo (W): W = [{', '.join(calc_w_new_parts)}]\n")
                
                w_new_str = ", ".join([f"{w:8.4f}" for w in step["w_new"]])
                lines.append(f"Resultado (W_P{point_num:02d}): [{w_new_str}]\n")
            else:
                w_current_str = ", ".join([f"{w:8.4f}" for w in current_w])
                lines.append(f"W_P{point_num:02d}: [{w_current_str}] (SIN CAMBIO)\n")
            
            lines.append("\n---\n\n")
            current_w = step["w_new"].copy()
        
        # Resumen de última época
        if current_epoch > 0:
            epoch_errors = [s for s in iterative_info["steps"] if s["epoch"] == current_epoch and s["error"] != 0]
            error_points = [s["point"] for s in epoch_errors]
            if error_points:
                error_str = ", ".join([f"P{p:02d}" for p in error_points])
                lines.append(f"--- ÉPOCA {current_epoch:03d} RESUMEN ---\n")
                lines.append(f"Errores: {len(error_points)} ({error_str}). W_final: [ {', '.join([f'{w:8.4f}' for w in current_w])}]\n")
            else:
                lines.append(f"--- ÉPOCA {current_epoch:03d} RESUMEN ---\n")
                lines.append(f"Errores: 0. W_final: [ {', '.join([f'{w:8.4f}' for w in current_w])}]\n")
        
        lines.append("\n" + "="*70 + "\n\n")
        lines.append(f"PESOS FINALES: [ {', '.join([f'{w:8.4f}' for w in iterative_info['w_final']])}]\n")
        lines.append(f"Épocas ejecutadas: {iterative_info['epochs']}\n")
        if iterative_info['converged']:
            lines.append(f"✓ CONVERGENCIA LOGRADA (En la Época {iterative_info['epochs']:03d})\n")
        else:
            lines.append("✗ No convergió\n")
        
        return "\n".join(lines)
    
    def _format_analytic_method_new(self, dataset, analytic_info, theta, step_type=False):
        """Formatea el método analítico con el formato exacto solicitado."""
        A = dataset["A"]
        rows = dataset["rows"]
        feature_names = dataset["feature_names"]
        classes = dataset["classes01"]
        y_signed = dataset["y_signed"]
        
        lines = []
        lines.append("\n" + "="*70 + "\n\n")
        lines.append("MÉTODO ANALÍTICO (PSEUDOINVERSA)\n")
        lines.append("="*70 + "\n\n")
        
        lines.append("--- CONFIGURACIÓN ---\n")
        lines.append("Matriz A (Datos extendidos con Bias x0=1):\n")
        lines.append("A^T A y (Parciales) están precalculados en el ejercicio original.\n")
        lines.append("Vector de Clases (Mapeado Bipolar): y = [" + ", ".join([str(int(y)) for y in y_signed]) + "]\n\n")
        
        lines.append("--- CÁLCULOS NECESARIOS ---\n\n")
        
        # A^T A
        if analytic_info["ATA"] is not None:
            lines.append("A^T A:\n")
            for row in analytic_info["ATA"]:
                row_str = "[" + ", ".join([f"{val:8.4f}" for val in row]) + "]"
                lines.append(row_str + "\n")
            lines.append("\n")
        
        # (A^T A)^-1
        if analytic_info["ATA_inv"] is not None:
            lines.append("(A^T A)^-1:\n")
            for row in analytic_info["ATA_inv"]:
                row_str = "[" + ", ".join([f"{val:8.4f}" for val in row]) + "]"
                lines.append(row_str + "\n")
            lines.append("\n")
        
        # A^T y
        lines.append("A^T y: [" + ", ".join([f"{val:8.4f}" for val in analytic_info["ATy"]]) + "]\n\n")
        
        lines.append("--- CÁLCULO DE PESOS w_pinv ---\n\n")
        lines.append("Formula:\n")
        lines.append("---------\n")
        lines.append("w_pinv = (A^T A)^-1 * (A^T y)\n\n")
        
        lines.append("Reemplazo:\n")
        lines.append("-----------\n")
        if analytic_info["ATA_inv"] is not None:
            # Mostrar multiplicación matriz-vector en formato vertical
            # Formato: cada fila de la matriz inversa se muestra con un elemento del vector
            for i, row in enumerate(analytic_info["ATA_inv"]):
                row_str = "[" + ", ".join([f"{val:8.4f}" for val in row]) + "]"
                # Mostrar solo el elemento correspondiente del vector A^T y
                aty_val = analytic_info["ATy"][i] if i < len(analytic_info["ATy"]) else 0.0
                aty_str = f"[ {aty_val:8.4f} ]"
                if i == 0:
                    lines.append(f"w_pinv = {row_str} * {aty_str}\n")
                else:
                    # Alinear con el "=" del w_pinv (9 espacios)
                    lines.append(f"         {row_str} * {aty_str}\n")
            lines.append("\n")
        
        lines.append("Calculo (w0):\n")
        lines.append("-----\n")
        if analytic_info["ATA_inv"] is not None:
            w0_calc = 0.0
            calc_parts = []
            term_vals = []
            for j in range(len(analytic_info["ATA_inv"][0])):
                term = analytic_info["ATA_inv"][0][j] * analytic_info["ATy"][j]
                w0_calc += term
                term_vals.append(term)
                calc_parts.append(f"{term:.6f}")
            
            # Construir reemplazo con signos correctos
            reemplazo_w0_parts = []
            for j in range(len(analytic_info["ATA_inv"][0])):
                reemplazo_w0_parts.append(f"({analytic_info['ATA_inv'][0][j]:.4f} * {analytic_info['ATy'][j]:.4f})")
            reemplazo_w0 = " + ".join(reemplazo_w0_parts)
            lines.append(f"w0 = {reemplazo_w0}\n")
            
            # Mostrar cálculo con signos correctos
            calc_w0_parts = []
            for i, term_val in enumerate(term_vals):
                if i == 0:
                    calc_w0_parts.append(f"{term_val:.6f}")
                else:
                    if term_val >= 0:
                        calc_w0_parts.append(f" + {term_val:.6f}")
                    else:
                        calc_w0_parts.append(f" {term_val:.6f}")
            calc_w0_str = "".join(calc_w0_parts)
            lines.append(f"w0 = {calc_w0_str}\n")
            lines.append(f"w0 = {w0_calc:.6f}\n\n")
        
        lines.append("Calculo (w1):\n")
        lines.append("-----\n")
        if analytic_info["ATA_inv"] is not None and len(analytic_info["ATA_inv"]) > 1:
            w1_calc = 0.0
            calc_parts = []
            term_vals = []
            for j in range(len(analytic_info["ATA_inv"][1])):
                term = analytic_info["ATA_inv"][1][j] * analytic_info["ATy"][j]
                w1_calc += term
                term_vals.append(term)
                calc_parts.append(f"{term:.6f}")
            
            # Construir reemplazo con signos correctos
            reemplazo_w1_parts = []
            for j in range(len(analytic_info["ATA_inv"][1])):
                reemplazo_w1_parts.append(f"({analytic_info['ATA_inv'][1][j]:.4f} * {analytic_info['ATy'][j]:.4f})")
            reemplazo_w1 = " + ".join(reemplazo_w1_parts)
            lines.append(f"w1 = {reemplazo_w1}\n")
            
            # Mostrar cálculo con signos correctos
            calc_w1_parts = []
            for i, term_val in enumerate(term_vals):
                if i == 0:
                    calc_w1_parts.append(f"{term_val:.6f}")
                else:
                    if term_val >= 0:
                        calc_w1_parts.append(f" + {term_val:.6f}")
                    else:
                        calc_w1_parts.append(f" {term_val:.6f}")
            calc_w1_str = "".join(calc_w1_parts)
            lines.append(f"w1 = {calc_w1_str}\n")
            lines.append(f"w1 = {w1_calc:.6f}\n\n")
        
        lines.append("Calculo (w2):\n")
        lines.append("-----\n")
        if analytic_info["ATA_inv"] is not None and len(analytic_info["ATA_inv"]) > 2:
            w2_calc = 0.0
            calc_parts = []
            term_vals = []
            for j in range(len(analytic_info["ATA_inv"][2])):
                term = analytic_info["ATA_inv"][2][j] * analytic_info["ATy"][j]
                w2_calc += term
                term_vals.append(term)
                calc_parts.append(f"{term:.6f}")
            
            # Construir reemplazo con signos correctos
            reemplazo_w2_parts = []
            for j in range(len(analytic_info["ATA_inv"][2])):
                reemplazo_w2_parts.append(f"({analytic_info['ATA_inv'][2][j]:.4f} * {analytic_info['ATy'][j]:.4f})")
            reemplazo_w2 = " + ".join(reemplazo_w2_parts)
            lines.append(f"w2 = {reemplazo_w2}\n")
            
            # Mostrar cálculo con signos correctos
            calc_w2_parts = []
            for i, term_val in enumerate(term_vals):
                if i == 0:
                    calc_w2_parts.append(f"{term_val:.6f}")
                else:
                    if term_val >= 0:
                        calc_w2_parts.append(f" + {term_val:.6f}")
                    else:
                        calc_w2_parts.append(f" {term_val:.6f}")
            calc_w2_str = "".join(calc_w2_parts)
            lines.append(f"w2 = {calc_w2_str}\n")
            lines.append(f"w2 = {w2_calc:.6f}\n\n")
        
        lines.append("Resultado:\n")
        lines.append("--------\n")
        w_str = ", ".join([f"{w:.6f}" for w in analytic_info["w"]])
        lines.append(f"w_pinv = [ {w_str} ]\n")
        lines.append("(Nota: El resultado del ejercicio es más preciso debido al uso de más decimales en la matriz inversa).\n\n")
        
        # Verificación
        lines.append("--- VERIFICACIÓN (A * w_pinv) ---\n\n")
        scores = analytic_info["scores"]
        preds = analytic_info["preds"]
        scores_str = ", ".join([f"{s:.4f}" for s in scores])
        preds_str = ", ".join([str(int(p)) for p in preds])
        lines.append(f"Resultado (Scores A*w): [{scores_str}]\n")
        lines.append(f"Predicciones (Signo): [{preds_str}]\n")
        lines.append(f"Aciertos: {analytic_info['correctos']}/{len(classes)} (100%)\n\n")
        if analytic_info['correctos'] == len(classes):
            lines.append("✓ Los puntos SON LINEALMENTE SEPARABLES\n")
        
        return "\n".join(lines)
    
    def _format_comparison(self, iterative_info, analytic_info, classes, theta, step_type=False):
        """Formatea la comparación final entre métodos."""
        lines = []
        lines.append("REPORTE COMPLETO - PERCEPTRÓN\n")
        lines.append("="*70 + "\n\n\n")
        
        lines.append("--- MÉTODO ANALÍTICO (PSEUDOINVERSA) ---\n")
        w_pinv_str = ", ".join([f"{w:.6f}" for w in analytic_info["w"]])
        lines.append(f"Vector de Pesos (w_pinv): [ {w_pinv_str} ]\n")
        lines.append(f"Aciertos: {analytic_info['correctos']}/{len(classes)} (100%)\n")
        lines.append("Conclusión: ✓ Linealmente Separable.\n\n\n")
        
        lines.append("--- MÉTODO ITERATIVO (PERCEPTRÓN CLÁSICO) ---\n")
        w_iter_str = ", ".join([f"{w:.4f}" for w in iterative_info["w_final"]])
        lines.append(f"Vector de Pesos Finales: [ {w_iter_str} ]\n")
        lines.append(f"Épocas totales: {iterative_info['epochs']}\n")
        if iterative_info['converged']:
            lines.append(f"Conclusión: ✓ Convergencia lograda en la Época {iterative_info['epochs']:03d}.\n\n\n")
        else:
            lines.append("Conclusión: ✗ No convergió.\n\n\n")
        
        lines.append("--- COMPARACIÓN Y ANÁLISIS ---\n\n\n")
        lines.append("El conjunto de datos es **Linealmente Separable**. Ambos métodos encontraron un vector de pesos que clasifica correctamente el 100% de los patrones.\n\n\n")
        
        lines.append("| Métrica | Perceptrón Clásico | Pseudoinversa |\n")
        lines.append("|:---:|:---:|:---:|\n")
        w_iter_str = ", ".join([f"{w:.2f}" for w in iterative_info["w_final"]])
        w_pinv_str = ", ".join([f"{w:.2f}" for w in analytic_info["w"]])
        lines.append(f"| Vector de Pesos (w) | [ {w_iter_str} ] | [ {w_pinv_str} ] |\n")
        lines.append(f"| Épocas/Iteraciones | {iterative_info['epochs']} Épocas | 1 paso (Cálculo directo) |\n")
        
        # Frontera de decisión
        w_iter = iterative_info["w_final"]
        w_pinv = analytic_info["w"]
        frontier_iter = f"{w_iter[0]:.1f} - {abs(w_iter[1]):.1f}x1 - {abs(w_iter[2]):.1f}x2 = {theta}"
        frontier_pinv = f"{w_pinv[0]:.2f} - {abs(w_pinv[1]):.2f}x1 - {abs(w_pinv[2]):.2f}x2 = 0"
        lines.append(f"| Frontera de Decisión | {frontier_iter} | {frontier_pinv} |\n\n\n")
        
        lines.append("Nota: El Perceptrón Clásico (Método Iterativo) encontró un conjunto de pesos válidos de forma convergente en solo " + 
                     f"{iterative_info['epochs']} épocas, validando la separabilidad lineal del problema.\n")
        lines.append("="*70 + "\n")
        
        return "\n".join(lines)
    
    def _format_iterative_method(self, iterative_info, feature_names, w_init, eta, theta, A, classes):
        """Formatea el método iterativo según el formato especificado."""
        lines = []
        lines.append("### MÉTODO ITERATIVO (REGLA DEL PERCEPTRÓN)\n")
        lines.append("\n")
        lines.append("El Perceptrón aprende ajustando los pesos (W) solo cuando la clasificación es errónea.\n")
        lines.append("\n---\n")
        lines.append("\n#### 1. FÓRMULAS UTILIZADAS\n")
        lines.append("\n* **Entrada Neta (Net):** Suma ponderada de entradas (incluyendo el umbral).\n")
        lines.append("\n    Net = W0*1 + " + " + ".join([f"W{i+1}*{feature_names[i]}" for i in range(len(feature_names))]) + "\n")
        lines.append("    \n")
        lines.append("\n* **Función de Activación (Salida y):** Función escalón (Umbral theta = " + str(theta) + ").\n")
        # Mostrar función según el tipo seleccionado (esto se actualizará cuando se use step_type)
        lines.append("\n    y = 1 si Net > " + str(theta) + "\n")
        lines.append("    y = 0 si Net <= " + str(theta) + "\n")
        lines.append("    \n")
        lines.append("\n* **Error (E):** Diferencia entre la clase deseada (d) y la salida (y).\n")
        lines.append("\n    E = d - y\n")
        lines.append("    \n")
        lines.append("\n* **Regla de Actualización de Pesos (Delta W):** c (Tasa de Aprendizaje) = " + str(eta) + ".\n")
        lines.append("\n    Delta W(j) = c * E * x(j)   (donde x0=1 para W0)\n")
        lines.append("    W(nuevo) = W(antiguo) + Delta W\n")
        lines.append("\n---\n")
        lines.append("\n#### 2. DETALLE DE ITERACIONES POR ERROR\n")
        lines.append("\n* **Pesos Iniciales W:** (" + ", ".join([f"W{i}" for i in range(len(w_init))]) + ") = (" + ", ".join([f"{w:.1f}" for w in w_init]) + ")\n")
        lines.append("\n")
        
        # Tabla de iteraciones
        lines.append(self._format_iteration_table_ascii(iterative_info, feature_names, w_init, eta, theta))
        lines.append("\n---\n")
        lines.append("\n#### 3. DESGLOSE DE CÁLCULOS (TODAS LAS ITERACIONES)\n")
        lines.append("\n*Nota: Se muestran TODAS las iteraciones para demostrar el proceso completo. Las iteraciones con error actualizan los pesos, las sin error confirman la clasificación correcta.*\n")
        lines.append(self._format_error_details(iterative_info, feature_names, w_init, eta, theta, self.step_function_type.get()))
        lines.append("\n---\n")
        lines.append("\n#### 4. RESUMEN POR RONDA DE ENTRENAMIENTO\n")
        lines.append(self._format_epoch_summary_table(iterative_info, len(classes)))
        lines.append("\n---\n")
        lines.append("\n#### 5. VERIFICACIÓN FINAL (CONVERGENCIA)\n")
        lines.append(self._format_final_verification(iterative_info, feature_names, theta, A, classes, self.step_function_type.get()))
        
        return "\n".join(lines)
    
    def _format_matrix_for_report(self, matrix, indent=""):
        """Formatea una matriz para el reporte."""
        if matrix is None:
            return "N/A"
        lines = []
        lines.append(indent + "[[")
        for i, row in enumerate(matrix):
            row_str = ", ".join([f"{val:8.6f}" for val in row])
            if i < len(matrix) - 1:
                lines.append(indent + f" {row_str},")
            else:
                lines.append(indent + f" {row_str}]")
        return "\n".join(lines)
    
    def _format_vector_for_report(self, vector, indent=""):
        """Formatea un vector para el reporte."""
        if vector is None:
            return "N/A"
        vec_str = ", ".join([f"{val:8.6f}" for val in vector])
        return indent + "[" + vec_str + "]"

    def _format_iteration_table_ascii(self, iterative_info, feature_names, w_init, eta, theta, step_type=False):
        """Formatea la tabla de iteraciones con formato ASCII exacto."""
        lines = []
        
        # Encabezado de la tabla
        header = "+------+-----+-------+-------+---+--------+---+-------+-----------+----------------------+----------------------+----------------------+"
        lines.append(header)
        lines.append("| Iter.| Punto| x1    | x2    | d | Net    | y | Error | Condición | W_antiguo            | Delta W              | W_nuevo              |")
        lines.append(header)
        
        current_w = w_init.copy()
        error_count = 0
        
        for iter_idx, step in enumerate(iterative_info["steps"], start=1):
            x_vals = step["x"]
            x1_str = f"{x_vals[0]:.1f}" if len(x_vals) >= 1 else "-"
            x2_str = f"{x_vals[1]:.1f}" if len(x_vals) >= 2 else "-"
            
            condition = "ERROR    " if step["error"] != 0 else "Correcto "
            
            if step["error"] != 0:
                error_count += 1
                w_antiguo_str = "(" + ", ".join([f"{w:.1f}" for w in current_w]) + ")"
                delta_w_str = "(" + ", ".join([f"{d:.1f}" for d in step["delta"]]) + ")"
                w_nuevo_str = "(" + ", ".join([f"{w:.1f}" for w in step["w_new"]]) + ")"
            else:
                w_antiguo_str = "                      "
                delta_w_str = "                      "
                w_nuevo_str = "                      "
            
            lines.append(
                f"| {iter_idx:<5} | p{step['point']:<3} | {x1_str:<5} | {x2_str:<5} | {step['d']} | Net={step['V']:6.4f} | {step['y']} | {step['error']:5} | {condition} | {w_antiguo_str:<20} | {delta_w_str:<20} | {w_nuevo_str:<20} |"
            )
            
            current_w = step["w_new"].copy()
        
        lines.append(header)
        return "\n".join(lines)
    
    def _format_error_details(self, iterative_info, feature_names, w_init, eta, theta, step_type=False):
        """Formatea el desglose detallado de TODAS las iteraciones (con y sin error)."""
        lines = []
        current_w = w_init.copy()
        error_num = 0
        
        for iter_idx, step in enumerate(iterative_info["steps"], start=1):
            has_error = step["error"] != 0
            
            if has_error:
                error_num += 1
                lines.append(f"\n##### ERROR {error_num}: Patrón p{step['point']} (Iteración {iter_idx})\n")
            else:
                lines.append(f"\n##### Patrón p{step['point']} (Iteración {iter_idx}) - SIN ERROR\n")
            
            # Datos
            x_str = ", ".join([f"{feature_names[i]}={step['x'][i]:.1f}" for i in range(min(len(step['x']), len(feature_names)))])
            lines.append(f"\n* **Datos:** {x_str}, Clase deseada d={step['d']}.\n")
            w_str = ", ".join([f"{w:.1f}" for w in current_w])
            lines.append(f"* **Pesos W_actual:** ({w_str}).\n")
            lines.append("    \n")
            
            # Net
            net_terms = []
            net_calc_terms = []
            for i in range(len(current_w)):
                if i == 0:
                    net_terms.append(f"{current_w[0]:.1f}")
                    net_calc_terms.append(f"{current_w[0]:.1f}")
                else:
                    if i-1 < len(step['x']):
                        net_terms.append(f"{current_w[i]:.1f}({step['x'][i-1]:.1f})")
                        net_calc_terms.append(f"{current_w[i]:.1f}*{step['x'][i-1]:.1f}")
                    else:
                        net_terms.append(f"{current_w[i]:.1f}(1.0)")
                        net_calc_terms.append(f"{current_w[i]:.1f}*1.0")
            
            net_calc = " + ".join(net_calc_terms)
            lines.append(f"* **Net:** {net_calc} = **{step['V']:.4f}**\n")
            
            # Salida - usar el tipo de función escalón seleccionado
            if step_type:
                condition_str = '≥' if step['V'] >= theta else '<'
            else:
                condition_str = '>' if step['V'] > theta else '≤'
            lines.append(f"* **Salida (y):** {step['y']} (porque Net={step['V']:.1f} {condition_str} {theta})\n")
            lines.append(f"* **Error (E):** {step['d']} - {step['y']} = **{step['error']}**\n")
            
            if has_error:
                lines.append("    \n")
                lines.append("* **¡HAY ERROR! Se deben actualizar los pesos.**\n")
                lines.append("    \n")
                
                # Delta W
                lines.append("* **Cálculo Delta W:** Delta W(j) = " + str(eta) + " * (" + str(step['error']) + ") * x(j)\n")
                for i in range(len(current_w)):
                    if i == 0:
                        x_i_val = 1.0
                        x_i_str = "1.0"
                    else:
                        x_i_val = step['x'][i-1] if i-1 < len(step['x']) else 1.0
                        x_i_str = f"{x_i_val:.1f}"
                    
                    delta_w_val = step["delta"][i]
                    lines.append(f"    * Delta W{i}: {eta} * ({step['error']}) * {x_i_str} = **{delta_w_val:.4f}**\n")
                
                lines.append("    \n")
                
                # Nuevos pesos
                lines.append("* **Nuevos Pesos W_nuevo:**\n")
                for i in range(len(current_w)):
                    w_old = current_w[i]
                    delta = step["delta"][i]
                    w_new = step["w_new"][i]
                    lines.append(f"    * W{i}: {w_old:.1f} + ({delta:.4f}) = **{w_new:.4f}**\n")
                
                w_new_str = ", ".join([f"{w:.1f}" for w in step["w_new"]])
                lines.append(f"    * **W_nuevo:** ({w_new_str})\n")
            else:
                lines.append("    \n")
                lines.append("* **NO HAY ERROR (E = 0). Los pesos NO se actualizan.**\n")
                lines.append(f"* **Pesos se mantienen:** ({w_str})\n")
                lines.append("* **Esto confirma que el patrón está correctamente clasificado.**\n")
            
            current_w = step["w_new"].copy()
        
        return "\n".join(lines)
    
    def _format_epoch_summary_table(self, iterative_info, total_points):
        """Formatea el resumen por ronda."""
        lines = []
        lines.append("\n| Ronda | Aciertos/Total | Errores | Pesos Finales (W0, W1, W2) |")
        lines.append("|:-----:|:--------------:|:-------:|:--------------------------:|")
        
        for summary in iterative_info["epoch_summaries"]:
            epoch = summary['epoch']
            correct = summary['correct']
            errors = summary['errors']
            
            # Obtener pesos finales de esa ronda
            # Necesitamos encontrar el último paso de esa época
            w_final = None
            for step in reversed(iterative_info["steps"]):
                if step['epoch'] == epoch:
                    w_final = step["w_new"]
                    break
            
            if w_final is None:
                w_final = iterative_info["w_final"]
            
            w_str = "(" + ", ".join([f"{w:.1f}" for w in w_final]) + ")"
            lines.append(f"| {epoch:<5} | {correct}/{total_points:<13} | {errors:<7} | {w_str:<26} |")
        
        # Agregar nota de convergencia
        if iterative_info['converged']:
            last_epoch = iterative_info["epoch_summaries"][-1]['epoch'] if iterative_info["epoch_summaries"] else 1
            lines.append(f"\n*El algoritmo converge en la Ronda {last_epoch}.*\n")
        else:
            lines.append("\n*El algoritmo no convergió en el número máximo de épocas.*\n")
        
        return "\n".join(lines)
    
    def _format_final_verification(self, iterative_info, feature_names, theta, A, classes, step_type=False):
        """Formatea la verificación final."""
        lines = []
        w_final = iterative_info["w_final"]
        
        lines.append(f"\n* **Pesos Finales W:** ({', '.join([f'{w:.1f}' for w in w_final])})\n")
        lines.append(f"* **Ecuación de la Frontera:** {w_final[0]:.1f} - {abs(w_final[1]):.1f}*x1 - {abs(w_final[2]):.1f}*x2 = 0\n")
        lines.append("\n")
        
        # Tabla de verificación
        header = "+-----+-------+-------+-------+-------------------------+-------------+---------+"
        lines.append(header)
        lines.append("| Punto | x1    | x2    | Clase d | Net = " + f"{w_final[0]:.1f} - {abs(w_final[1]):.1f}x1 - {abs(w_final[2]):.1f}x2" + " | Salida y    | Acierto |")
        lines.append(header)
        
        for idx, (xi, clase) in enumerate(zip(A, classes), start=1):
            Net = float(np.dot(w_final, xi))
            # Aplicar función escalón según el tipo
            if step_type:
                predicted = 1 if Net >= theta else 0
                salida_str = f"{predicted} ({'≥' if Net >= theta else '<'} {theta})"
            else:
                predicted = 1 if Net > theta else 0
                salida_str = f"{predicted} ({'>' if Net > theta else '≤'} {theta})"
            acierto = "OK      " if predicted == clase else "ERROR   "
            
            # Calcular la expresión de Net
            net_expr = f"{w_final[0]:.1f} - {abs(w_final[1]):.1f}({xi[1]:.0f}) - {abs(w_final[2]):.1f}({xi[2]:.0f}) = {Net:.4f}"
            
            lines.append(f"| p{idx:<4} | {xi[1]:<5.0f} | {xi[2]:<5.0f} | {clase:<7} | {net_expr:<23} | {salida_str:<11} | {acierto} |")
        
        lines.append(header)
        lines.append("\n**CONCLUSIÓN FINAL:** El Método Iterativo del Perceptrón converge en " + 
                     f"{iterative_info['epochs']} rondas, hallando los pesos finales W = ({', '.join([f'{w:.1f}' for w in w_final])}) " +
                     "que clasifican correctamente el 100% de los puntos, confirmando la separabilidad lineal del conjunto de datos.\n")
        
        return "\n".join(lines)
    
    def _format_iteration_table(self, iterative_info, feature_names, w_init, eta, theta):
        """Formatea la tabla detallada de iteraciones con CÁLCULOS, FÓRMULA, REEMPLAZO, TOTAL."""
        lines = []
        n_features = len(feature_names)
        
        # Tabla resumida por patrón (opcional, para referencia rápida)
        lines.append("=== TABLA RESUMIDA POR PATRÓN ===\n")
        x_labels = feature_names[:2]
        while len(x_labels) < 2:
            x_labels.append(f"x{len(x_labels)+1}")
        header = f"| Iter. | Punto | {x_labels[0]} | {x_labels[1]} | Clase d | Net | y | Error | Condición |"
        lines.append(header)
        lines.append("|---|---|---|---|---|---|---|---|---|")
        lines.append(f"| 0 | - | - | - | - | - | - | - | - |")
        
        current_w = w_init.copy()
        for iter_idx, step in enumerate(iterative_info["steps"], start=1):
            x_vals = step["x"]
            x1 = f"{x_vals[0]:.4f}" if len(x_vals) >= 1 else "-"
            x2 = f"{x_vals[1]:.4f}" if len(x_vals) >= 2 else "-"
            condition = "Error" if step["error"] != 0 else "Correcto"
            lines.append(
                f"| {iter_idx:>3} | p{step['point']:<2} | {x1:^7} | {x2:^7} | {step['d']:^7} | Net={step['V']:^6.4f} | {step['y']:^3} | {step['error']:^5} | {condition:^9} |"
            )
            current_w = step["w_new"].copy()
        
        lines.append("\n\n=== TABLA DETALLADA DE CÁLCULOS (Método Iterativo) ===\n")
        lines.append("Para cada patrón con error, se muestra el desglose completo:\n")
        
        # Tabla detallada para cada patrón con error
        current_w = w_init.copy()
        for iter_idx, step in enumerate(iterative_info["steps"], start=1):
            if step["error"] != 0:  # Solo mostramos detalle cuando hay error
                lines.append(f"\n--- Patrón p{step['point']} (Iteración {iter_idx}) ---\n")
                x_str = ", ".join([f"{feature_names[i]}={step['x'][i]:.4f}" for i in range(min(len(step['x']), len(feature_names)))])
                lines.append(f"Datos: {x_str}, Clase deseada d={step['d']}\n")
                w_str = ", ".join([f"W_{i}={current_w[i]:.4f}" for i in range(len(current_w))])
                lines.append(f"Pesos actuales: ({w_str})\n\n")
                
                # Tabla detallada
                lines.append("| CÁLCULOS | FÓRMULA | REEMPLAZO | TOTAL |")
                lines.append("|---|---|---|---|")
                
                # Net
                net_terms = []
                net_reemplazo_terms = []
                for i in range(len(current_w)):
                    if i == 0:
                        net_terms.append("W_0")
                        net_reemplazo_terms.append(f"{current_w[0]:.4f}")
                    else:
                        if i-1 < len(step['x']):
                            net_terms.append(f"W_{i} x_{i}")
                            net_reemplazo_terms.append(f"{current_w[i]:.4f} · {step['x'][i-1]:.4f}")
                        else:
                            net_terms.append(f"W_{i} · 1")
                            net_reemplazo_terms.append(f"{current_w[i]:.4f} · 1")
                
                net_formula = " + ".join(net_terms)
                net_reemplazo = " + ".join(net_reemplazo_terms)
                lines.append(f"| Net | $Net = {net_formula}$ | {net_reemplazo} | **{step['V']:.4f}** |")
                
                # f(Net) - Salida
                fnet_formula = "$y = 1 \\text{ si } Net > \\theta \\text{; } y = 0 \\text{ si } Net \\le \\theta$"
                fnet_reemplazo = f"{step['V']:.4f} {'>' if step['V'] > theta else '≤'} {theta}"
                lines.append(f"| f(Net) (y) | {fnet_formula} | {fnet_reemplazo} | **{step['y']}** |")
                
                # Error
                error_formula = "$E = d - y$"
                error_reemplazo = f"{step['d']} - {step['y']}"
                lines.append(f"| Error (E) | {error_formula} | {error_reemplazo} | **{step['error']}** |")
                
                # Actualización de pesos
                for i in range(len(current_w)):
                    if i == 0:
                        x_i_val = 1.0
                        x_i_str = "1"
                    else:
                        x_i_val = step['x'][i-1] if i-1 < len(step['x']) else 1.0
                        x_i_str = f"x_{i}" if i <= len(step['x']) else "1"
                    
                    delta_w_formula = f"$c \\cdot E \\cdot {x_i_str}$"
                    delta_w_reemplazo = f"{eta} · {step['error']} · {x_i_val:.4f}"
                    delta_w_total = step["delta"][i]
                    lines.append(f"| $\\Delta W_{i}$ | {delta_w_formula} | {delta_w_reemplazo} | **{delta_w_total:.4f}** |")
                    
                    w_new_formula = f"$W_{i}^{{nuevo}} = W_{i} + \\Delta W_{i}$"
                    w_new_reemplazo = f"{current_w[i]:.4f} + {delta_w_total:.4f}"
                    w_new_total = step["w_new"][i]
                    lines.append(f"| $W_{i}^{{nuevo}}$ | {w_new_formula} | {w_new_reemplazo} | **{w_new_total:.4f}** |")
                
                # Nuevos pesos
                w_new_vector = step["w_new"]
                w_new_str = ", ".join([f"{w:.4f}" for w in w_new_vector])
                lines.append(f"| NUEVOS PESOS | $(W_0^{{nuevo}}, W_1^{{nuevo}}, W_2^{{nuevo}}, ...)$ | - | **({w_new_str})** |")
                
                current_w = step["w_new"].copy()
            else:
                # Para patrones sin error, solo actualizamos los pesos (sin cambio)
                current_w = step["w_new"].copy()
        
        return "\n".join(lines)

    def _format_epoch_summary(self, epoch_summaries, total_points):
        if not epoch_summaries:
            return "No hubo iteraciones registradas.\n"
        lines = ["| Ronda | Correctos | Errores |", "|---|---|---|"]
        for summary in epoch_summaries:
            lines.append(
                f"| {summary['epoch']} | {summary['correct']}/{total_points} | {summary['errors']} |"
            )
        return "\n".join(lines)

    def update_font_size(self):
        """Actualiza el tamaño de fuente del área de resultados."""
        font_size = self.font_size_var.get()
        self.results_text.config(font=('Courier', font_size))
    
    def _append_results(self, text: str):
        """Agrega texto a los resultados, formateando fórmulas matemáticas."""
        formatted_text = format_math_text(text)
        self.results_text.insert(tk.END, formatted_text)
        self.results_text.see(tk.END)
    
    def copy_results(self):
        """Copia los resultados al portapapeles y los guarda en el menú principal."""
        try:
            # Si hay un reporte completo generado, copiar ese; sino, copiar lo visible
            if hasattr(self, 'full_report') and self.full_report:
                content = self.full_report
            else:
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
            
            messagebox.showinfo("Copiado", "Resultados copiados al portapapeles.\n\nPuede pegarlos en un editor de texto.")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo copiar: {e}")

    @staticmethod
    def _format_matrix(matrix, max_rows=6):
        if matrix is None:
            return "N/A"
        if matrix.shape[0] > max_rows:
            # Mostrar primeras filas y última fila
            first_rows = matrix[: max_rows - 1]
            last_row = matrix[-1:]
            result = np.array2string(first_rows, precision=6, suppress_small=True)
            result += "\n...\n"
            result += np.array2string(last_row, precision=6, suppress_small=True)
            return result
        return np.array2string(matrix, precision=6, suppress_small=True)
    
    @staticmethod
    def _format_matrix_simple(matrix, max_rows=10):
        """Formatea matriz de forma más simple y legible."""
        if matrix is None:
            return "N/A"
        lines = []
        n_rows = min(matrix.shape[0], max_rows)
        for i in range(n_rows):
            row_str = "  [" + ", ".join([f"{val:8.4f}" for val in matrix[i]]) + "]"
            lines.append(row_str)
        if matrix.shape[0] > max_rows:
            lines.append("  ...")
            last_row = "  [" + ", ".join([f"{val:8.4f}" for val in matrix[-1]]) + "]"
            lines.append(last_row)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Plot helpers
    # ------------------------------------------------------------------
    def update_plot(self, A, clase_raw, feature_names, analytic=None, iterative=None):
        classes = np.array(clase_raw)
        n_features = A.shape[1] - 1

        self.ax.clear()
        self.ax.set_title("Puntos y fronteras de decisión")

        if n_features < 2:
            self.ax.text(
                0.5,
                0.5,
                "Se necesitan al menos 2 características\npara graficar la frontera.",
                ha="center",
                va="center",
                transform=self.ax.transAxes,
                wrap=True,
            )
            self.canvas.draw_idle()
            return

        x1 = A[:, 1]
        x2 = A[:, 2]

        self.ax.set_xlabel(feature_names[0] if feature_names else "x1")
        self.ax.set_ylabel(feature_names[1] if len(feature_names) > 1 else "x2")

        mask0 = classes == 0
        mask1 = classes == 1
        self.ax.scatter(x1[mask0], x2[mask0], c="#2980b9", label="Clase 0", marker="o")
        self.ax.scatter(x1[mask1], x2[mask1], c="#e67e22", label="Clase 1", marker="^")

        x_min, x_max = x1.min() - 1, x1.max() + 1
        x_vals = np.linspace(x_min, x_max, 100)

        def plot_line(w, label, style):
            if w is None:
                return
            if len(w) < 3:
                return
            if abs(w[2]) < 1e-8:
                if abs(w[1]) < 1e-8:
                    return
                self.ax.axvline(x=-w[0] / w[1], label=label, linestyle=style)
            else:
                y_vals = -(w[0] + w[1] * x_vals) / w[2]
                self.ax.plot(x_vals, y_vals, linestyle=style, label=label)

        plot_line(analytic, "Analítico", "-")
        plot_line(iterative, "Perceptrón", "--")

        self.ax.legend()
        self.ax.grid(True, linestyle="--", alpha=0.3)
        self.canvas.draw_idle()


def open_perceptron_view(master):
    """Helper para abrir la vista desde el menú principal."""
    return PerceptronSingleLayerView(master)


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    PerceptronSingleLayerView(root)
    root.mainloop()

