"""
Sistema de mensajes personalizado para reemplazar messagebox estándar.
Permite copiar mensajes y es más visible.
"""

import tkinter as tk
from tkinter import ttk, scrolledtext


class CustomMessageBox:
    """Ventana de mensaje personalizada con opción de copiar."""
    
    def __init__(self, parent, title, message, msg_type="info"):
        """
        Crea una ventana de mensaje personalizada.
        
        Args:
            parent: Ventana padre
            title: Título del mensaje
            message: Texto del mensaje
            msg_type: Tipo de mensaje ("info", "warning", "error", "success")
        """
        self.result = None
        
        # Crear ventana
        self.window = tk.Toplevel(parent)
        self.window.title(title)
        self.window.geometry("500x300")
        self.window.resizable(True, True)
        
        # Centrar ventana
        self.window.update_idletasks()
        x = (self.window.winfo_screenwidth() // 2) - (500 // 2)
        y = (self.window.winfo_screenwidth() // 2) - (300 // 2)
        self.window.geometry(f"500x300+{x}+{y}")
        
        # Hacer que la ventana aparezca al frente
        self.window.lift()
        self.window.attributes('-topmost', True)
        self.window.after_idle(lambda: self.window.attributes('-topmost', False))
        
        # Colores según tipo
        colors = {
            "info": {"bg": "#e3f2fd", "border": "#2196f3", "icon": "ℹ️"},
            "warning": {"bg": "#fff3e0", "border": "#ff9800", "icon": "⚠️"},
            "error": {"bg": "#ffebee", "border": "#f44336", "icon": "❌"},
            "success": {"bg": "#e8f5e9", "border": "#4caf50", "icon": "✅"}
        }
        
        color_scheme = colors.get(msg_type, colors["info"])
        
        # Frame principal con borde de color
        main_frame = tk.Frame(self.window, bg=color_scheme["border"], padx=2, pady=2)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Frame interno
        inner_frame = tk.Frame(main_frame, bg=color_scheme["bg"])
        inner_frame.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        
        # Header con icono y título
        header_frame = tk.Frame(inner_frame, bg=color_scheme["bg"])
        header_frame.pack(fill=tk.X, padx=15, pady=15)
        
        icon_label = tk.Label(
            header_frame,
            text=color_scheme["icon"],
            font=('Arial', 24),
            bg=color_scheme["bg"]
        )
        icon_label.pack(side=tk.LEFT, padx=(0, 10))
        
        title_label = tk.Label(
            header_frame,
            text=title,
            font=('Arial', 16, 'bold'),
            bg=color_scheme["bg"],
            fg=color_scheme["border"]
        )
        title_label.pack(side=tk.LEFT)
        
        # Área de mensaje con scroll
        msg_frame = tk.Frame(inner_frame, bg=color_scheme["bg"])
        msg_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=(0, 15))
        
        msg_text = scrolledtext.ScrolledText(
            msg_frame,
            wrap=tk.WORD,
            font=('Arial', 10),
            bg='white',
            fg='#333333',
            relief=tk.SOLID,
            borderwidth=1,
            height=8,
            padx=10,
            pady=10
        )
        msg_text.pack(fill=tk.BOTH, expand=True)
        msg_text.insert("1.0", message)
        msg_text.config(state=tk.DISABLED)
        
        # Frame de botones
        button_frame = tk.Frame(inner_frame, bg=color_scheme["bg"])
        button_frame.pack(fill=tk.X, padx=15, pady=(0, 15))
        
        # Botón copiar
        copy_button = tk.Button(
            button_frame,
            text="📋 Copiar Mensaje",
            font=('Arial', 10),
            bg='#757575',
            fg='white',
            activebackground='#616161',
            activeforeground='white',
            relief=tk.FLAT,
            padx=15,
            pady=8,
            cursor='hand2',
            command=lambda: self._copy_message(message)
        )
        copy_button.pack(side=tk.LEFT, padx=(0, 10))
        
        # Botón aceptar
        ok_button = tk.Button(
            button_frame,
            text="Aceptar",
            font=('Arial', 11, 'bold'),
            bg=color_scheme["border"],
            fg='white',
            activebackground=color_scheme["border"],
            activeforeground='white',
            relief=tk.FLAT,
            padx=30,
            pady=8,
            cursor='hand2',
            command=self._ok
        )
        ok_button.pack(side=tk.RIGHT)
        
        # Bind Enter y Escape
        self.window.bind('<Return>', lambda e: self._ok())
        self.window.bind('<Escape>', lambda e: self._ok())
        ok_button.focus_set()
        
        # Hacer que la ventana sea modal
        self.window.transient(parent)
        self.window.grab_set()
        
        # Esperar a que se cierre
        self.window.wait_window()
    
    def _copy_message(self, message):
        """Copia el mensaje al portapapeles."""
        self.window.clipboard_clear()
        self.window.clipboard_append(message)
        # Mostrar confirmación breve
        copy_label = tk.Label(
            self.window,
            text="✓ Copiado al portapapeles",
            font=('Arial', 9),
            bg='#4caf50',
            fg='white',
            padx=10,
            pady=5
        )
        copy_label.place(relx=0.5, rely=0.95, anchor=tk.CENTER)
        self.window.after(2000, copy_label.destroy)
    
    def _ok(self):
        """Cierra la ventana."""
        self.result = "ok"
        self.window.destroy()


def showinfo(title, message, parent=None):
    """Muestra un mensaje de información."""
    if parent is None:
        parent = tk._default_root
    CustomMessageBox(parent, title, message, "info")
    return "ok"


def showwarning(title, message, parent=None):
    """Muestra un mensaje de advertencia."""
    if parent is None:
        parent = tk._default_root
    CustomMessageBox(parent, title, message, "warning")
    return "ok"


def showerror(title, message, parent=None):
    """Muestra un mensaje de error."""
    if parent is None:
        parent = tk._default_root
    CustomMessageBox(parent, title, message, "error")
    return "ok"


def showsuccess(title, message, parent=None):
    """Muestra un mensaje de éxito."""
    if parent is None:
        parent = tk._default_root
    CustomMessageBox(parent, title, message, "success")
    return "ok"

