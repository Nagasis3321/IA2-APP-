"""
Utilidades para gestión de ventanas - Maximización y centrado.
"""

import tkinter as tk


def maximize_window(window):
    """
    Maximiza una ventana de tkinter para usar el 100% de la pantalla disponible.
    
    Args:
        window: Instancia de tk.Tk o tk.Toplevel
    """
    try:
        # Obtener dimensiones de la pantalla
        screen_width = window.winfo_screenwidth()
        screen_height = window.winfo_screenheight()
        
        # Configurar geometría para usar toda la pantalla
        window.geometry(f"{screen_width}x{screen_height}+0+0")
        
        # En Windows, intentar maximizar
        try:
            window.state('zoomed')  # Windows
        except:
            try:
                window.attributes('-zoomed', True)  # Linux
            except:
                # Si no funciona, usar geometría completa
                window.geometry(f"{screen_width}x{screen_height}+0+0")
    except Exception as e:
        print(f"Error al maximizar ventana: {e}")


def center_window(window, width=None, height=None):
    """
    Centra una ventana en la pantalla.
    
    Args:
        window: Instancia de tk.Tk o tk.Toplevel
        width: Ancho deseado (opcional)
        height: Alto deseado (opcional)
    """
    try:
        window.update_idletasks()
        
        if width is None:
            width = window.winfo_width()
        if height is None:
            height = window.winfo_height()
        
        screen_width = window.winfo_screenwidth()
        screen_height = window.winfo_screenheight()
        
        x = (screen_width // 2) - (width // 2)
        y = (screen_height // 2) - (height // 2)
        
        window.geometry(f"{width}x{height}+{x}+{y}")
    except Exception as e:
        print(f"Error al centrar ventana: {e}")


def setup_fullscreen_window(window, use_fullscreen=True):
    """
    Configura una ventana para usar pantalla completa o maximizada.
    
    Args:
        window: Instancia de tk.Tk o tk.Toplevel
        use_fullscreen: Si True, usa pantalla completa; si False, maximiza
    """
    if use_fullscreen:
        try:
            window.attributes('-fullscreen', True)
        except:
            maximize_window(window)
    else:
        maximize_window(window)

