"""Diálogo reutilizable para mostrar y cargar ejercicios de ejemplo."""

import json
from copy import deepcopy
import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox

from Common.example_data import get_examples


class ExampleSelectorDialog(tk.Toplevel):
    """Listado de ejemplos descargables y cargables."""

    def __init__(self, parent, category, on_load_callback, validator=None):
        super().__init__(parent)
        self.title("Ejercicios de ejemplo")
        self.geometry("700x520")
        self.resizable(False, False)
        self.category = category
        self.on_load_callback = on_load_callback
        self.validator = validator
        self.examples = get_examples(category)

        self._build_ui()

    def _build_ui(self):
        ttk.Label(
            self,
            text="Seleccioná uno de los 5 ejemplos preparados. Podés cargarlo en la vista o descargarlo como JSON.",
            wraplength=660,
        ).pack(padx=10, pady=(10, 5))

        list_frame = ttk.Frame(self)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10)

        canvas = tk.Canvas(list_frame, highlightthickness=0)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=canvas.yview)
        self.examples_container = ttk.Frame(canvas)

        self.examples_container.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.examples_container, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        for example in self.examples:
            self._add_example_card(example)

        preview_label = ttk.Label(self, text="Vista previa JSON del ejemplo seleccionado:")
        preview_label.pack(anchor="w", padx=10, pady=(10, 0))

        self.preview_text = scrolledtext.ScrolledText(self, height=10, wrap=tk.NONE, font=("Consolas", 9))
        self.preview_text.pack(fill=tk.BOTH, expand=False, padx=10, pady=(0, 10))
        self.preview_text.configure(state=tk.DISABLED)

    def _add_example_card(self, example):
        card = ttk.Frame(self.examples_container, padding=8)
        card.pack(fill=tk.X, pady=4)

        title = ttk.Label(card, text=example["title"], font=("Arial", 11, "bold"))
        title.pack(anchor="w")

        desc = ttk.Label(card, text=example["description"], wraplength=600, foreground="#555")
        desc.pack(anchor="w", pady=(2, 5))

        btn_frame = ttk.Frame(card)
        btn_frame.pack(fill=tk.X)

        ttk.Button(
            btn_frame,
            text="Cargar en la vista",
            command=lambda ex=example: self._load_example(ex),
            width=18,
        ).pack(side=tk.LEFT, padx=2)

        ttk.Button(
            btn_frame,
            text="Ver JSON",
            command=lambda ex=example: self._show_preview(ex),
            width=12,
        ).pack(side=tk.LEFT, padx=2)

        ttk.Button(
            btn_frame,
            text="Descargar JSON",
            command=lambda ex=example: self._download_json(ex),
            width=16,
        ).pack(side=tk.LEFT, padx=2)

    def _show_preview(self, example):
        json_text = json.dumps(example["data"], indent=2, ensure_ascii=False)
        self.preview_text.configure(state=tk.NORMAL)
        self.preview_text.delete("1.0", tk.END)
        self.preview_text.insert("1.0", json_text)
        self.preview_text.configure(state=tk.DISABLED)

    def _download_json(self, example):
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialfile=f"{example['key']}.json",
            parent=self,
        )
        if filename:
            try:
                with open(filename, "w", encoding="utf-8") as f:
                    json.dump(example["data"], f, indent=2, ensure_ascii=False)
                parent = self if self.winfo_exists() else None
                messagebox.showinfo("Éxito", f"Ejemplo guardado en:\n{filename}", parent=parent)
            except Exception as exc:
                parent = self if self.winfo_exists() else None
                messagebox.showerror("Error", f"No se pudo guardar el archivo:\n{exc}", parent=parent)

    def _load_example(self, example):
        try:
            payload = deepcopy(example["data"])
            if self.validator:
                self.validator(payload)
            self.on_load_callback(payload)

            if not self.winfo_exists():
                return

            parent = self if self.winfo_exists() else None
            messagebox.showinfo("Ejemplo cargado", f"Se cargó el ejemplo \"{example['title']}\".", parent=parent)

            if hasattr(self, "preview_text") and self.preview_text.winfo_exists():
                self.preview_text.configure(state=tk.NORMAL)
                self.preview_text.delete("1.0", tk.END)
                self.preview_text.insert(
                    "1.0", f"Ejemplo \"{example['title']}\" cargado.\nPodés descargar el JSON para compartirlo."
                )
                self.preview_text.configure(state=tk.DISABLED)
        except Exception as exc:
            parent = self if self.winfo_exists() else None
            messagebox.showerror("Error", f"No se pudo cargar el ejemplo:\n{exc}", parent=parent)

