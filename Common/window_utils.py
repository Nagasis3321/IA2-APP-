"""
Utilidades para gestión de ventanas - Maximización y centrado.
"""

import tkinter as tk
import os
import tempfile

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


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


def set_discreet_icon(window):
    """
    Configura un icono discreto y poco llamativo para la ventana.
    Crea un pequeño punto gris muy discreto sin requerir PIL/Pillow.
    
    Args:
        window: Instancia de tk.Tk o tk.Toplevel
    """
    try:
        temp_dir = tempfile.gettempdir()
        icon_path = os.path.join(temp_dir, 'discreet_app_icon.ico')
        # Asegurar ruta absoluta
        icon_path = os.path.abspath(icon_path)
        
        # Crear el icono si no existe o si necesitamos recrearlo
        create_icon = True
        if os.path.exists(icon_path):
            # Verificar que el archivo tenga el tamaño correcto
            if os.path.getsize(icon_path) < 100:  # Muy pequeño, probablemente corrupto
                create_icon = True
            else:
                create_icon = False
        
        if create_icon:
            if HAS_PIL:
                # Método con PIL: crear un icono muy discreto
                icon_size = 16
                img = Image.new('RGBA', (icon_size, icon_size), (0, 0, 0, 0))
                draw = ImageDraw.Draw(img)
                
                center = icon_size // 2
                radius = 2
                
                draw.ellipse(
                    [center - radius, center - radius, center + radius, center + radius],
                    fill=(224, 224, 224, 200)
                )
                
                img.save(icon_path, format='ICO', sizes=[(icon_size, icon_size)])
            else:
                # Método sin PIL: crear un archivo ICO básico usando bytes
                ico_data = _create_simple_ico()
                with open(icon_path, 'wb') as f:
                    f.write(ico_data)
        
        # Verificar que el archivo existe y tiene contenido
        if not os.path.exists(icon_path) or os.path.getsize(icon_path) < 100:
            return  # No continuar si el archivo no es válido
        
        # Intentar establecer el icono usando diferentes métodos
        icon_set = False
        
        # Método 1: iconbitmap (más común en Windows) - usar ruta absoluta
        try:
            # En Windows, iconbitmap requiere ruta absoluta
            window.iconbitmap(default=icon_path)
            icon_set = True
        except Exception:
            try:
                # Intentar sin el parámetro default
                window.iconbitmap(icon_path)
                icon_set = True
            except Exception:
                pass
        
        # Método 2: iconphoto (alternativa, solo si PIL está disponible)
        if not icon_set and HAS_PIL:
            try:
                from PIL import ImageTk
                img = Image.open(icon_path)
                photo = ImageTk.PhotoImage(img)
                window.iconphoto(False, photo)
                window._icon_photo = photo  # Guardar referencia para evitar garbage collection
                icon_set = True
            except Exception:
                pass
                
    except Exception:
        # Si todo falla, no hacer nada (usará el predeterminado)
        # No mostrar error para no interrumpir la ejecución
        pass


def _create_simple_ico():
    """
    Crea un archivo ICO simple sin PIL.
    Retorna bytes de un ICO con un punto gris muy discreto.
    """
    # ICO header: 6 bytes
    # - Reserved (2 bytes): 0
    # - Type (2 bytes): 1 (ICO)
    # - Number of images (2 bytes): 1
    
    # Directory entry: 16 bytes por imagen
    # - Width (1 byte): 16
    # - Height (1 byte): 16
    # - Color palette (1 byte): 0
    # - Reserved (1 byte): 0
    # - Color planes (2 bytes): 1
    # - Bits per pixel (2 bytes): 32
    # - Image size (4 bytes): tamaño del BMP
    # - Offset (4 bytes): offset desde inicio del archivo
    
    # BMP embebido: 40 bytes header + datos de imagen
    # Para 16x16 a 32 bits: 16 * 16 * 4 = 1024 bytes de datos
    
    # Crear un BMP simple con un punto gris claro
    bmp_header_size = 40
    bmp_data_size = 16 * 16 * 4  # 16x16 RGBA
    bmp_total_size = 14 + bmp_header_size + bmp_data_size  # 14 = BMP file header
    
    # BMP File Header (14 bytes)
    bmp_file_header = b'BM'  # Signature
    bmp_file_header += bmp_total_size.to_bytes(4, 'little')  # File size
    bmp_file_header += b'\x00\x00'  # Reserved
    bmp_file_header += b'\x00\x00'  # Reserved
    bmp_file_header += (14 + bmp_header_size).to_bytes(4, 'little')  # Offset to pixel data
    
    # BMP Info Header (40 bytes)
    bmp_info_header = bmp_header_size.to_bytes(4, 'little')  # Header size
    bmp_info_header += (16).to_bytes(4, 'little')  # Width
    bmp_info_header += (32).to_bytes(4, 'little')  # Height (16*2 porque BMP es bottom-up)
    bmp_info_header += (1).to_bytes(2, 'little')  # Planes
    bmp_info_header += (32).to_bytes(2, 'little')  # Bits per pixel
    bmp_info_header += (0).to_bytes(4, 'little')  # Compression
    bmp_info_header += bmp_data_size.to_bytes(4, 'little')  # Image size
    bmp_info_header += (0).to_bytes(4, 'little')  # X pixels per meter
    bmp_info_header += (0).to_bytes(4, 'little')  # Y pixels per meter
    bmp_info_header += (0).to_bytes(4, 'little')  # Colors used
    bmp_info_header += (0).to_bytes(4, 'little')  # Important colors
    
    # Crear datos de imagen: fondo transparente con un punto gris claro
    # BMP almacena filas de abajo hacia arriba, y cada pixel es BGRA
    image_data = bytearray(bmp_data_size)
    
    # Color gris claro: #E0E0E0 = (224, 224, 224)
    gray_b = 224
    gray_g = 224
    gray_r = 224
    alpha = 200  # Semi-transparente
    
    # Dibujar un pequeño punto en el centro (pixel 8,8 en coordenadas de imagen)
    # Pero en BMP las filas están invertidas, así que es fila 8 desde abajo
    center_x, center_y = 8, 8
    radius = 2
    
    for y in range(16):
        for x in range(16):
            # Calcular distancia desde el centro
            dx = x - center_x
            dy = y - center_y
            dist_sq = dx * dx + dy * dy
            
            # BMP: filas de abajo hacia arriba, pixel formato BGRA
            # Fila en BMP: 15 - y (porque BMP es bottom-up)
            bmp_y = 15 - y
            pixel_offset = (bmp_y * 16 + x) * 4
            
            if dist_sq <= radius * radius:
                # Punto gris claro
                image_data[pixel_offset] = gray_b  # B
                image_data[pixel_offset + 1] = gray_g  # G
                image_data[pixel_offset + 2] = gray_r  # R
                image_data[pixel_offset + 3] = alpha  # A
            else:
                # Transparente
                image_data[pixel_offset] = 0  # B
                image_data[pixel_offset + 1] = 0  # G
                image_data[pixel_offset + 2] = 0  # R
                image_data[pixel_offset + 3] = 0  # A
    
    # Construir ICO completo
    ico_header = b'\x00\x00'  # Reserved
    ico_header += b'\x01\x00'  # Type (ICO)
    ico_header += b'\x01\x00'  # Number of images
    
    ico_directory = bytes([16, 16, 0, 0, 1, 0, 32, 0])  # Width, Height, Palette, Reserved, Planes, BPP
    ico_directory += bmp_total_size.to_bytes(4, 'little')  # Image size
    ico_directory += (6 + 16).to_bytes(4, 'little')  # Offset (header + directory)
    
    # Combinar todo
    ico_data = ico_header + ico_directory + bmp_file_header + bmp_info_header + bytes(image_data)
    
    return ico_data


def _set_empty_icon(window):
    """
    Intenta establecer un icono vacío o usar un método alternativo.
    """
    try:
        # En Windows, podemos intentar usar un icono del sistema muy simple
        # O simplemente no establecer nada (el predeterminado será menos visible)
        pass
    except:
        pass

