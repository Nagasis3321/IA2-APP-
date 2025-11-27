import os
import sys
import subprocess

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def _create_simple_ico(icon_path):
    """Crea un icono simple con un punto gris, sin dependencias externas."""
    ico_header = b'\x00\x00\x01\x00\x01\x00'
    bmp_header_size = 40
    width, height = 16, 16
    bmp_data_size = width * height * 4
    bmp_total_size = 14 + bmp_header_size + bmp_data_size

    ico_directory = bytes([width, height, 0, 0, 1, 0, 32, 0])
    ico_directory += bmp_total_size.to_bytes(4, 'little')
    ico_directory += (6 + 16).to_bytes(4, 'little')

    bmp_file_header = b'BM'
    bmp_file_header += bmp_total_size.to_bytes(4, 'little')
    bmp_file_header += b'\x00\x00\x00\x00'
    bmp_file_header += (14 + bmp_header_size).to_bytes(4, 'little')

    bmp_info_header = bmp_header_size.to_bytes(4, 'little')
    bmp_info_header += width.to_bytes(4, 'little')
    bmp_info_header += (height * 2).to_bytes(4, 'little')
    bmp_info_header += (1).to_bytes(2, 'little')
    bmp_info_header += (32).to_bytes(2, 'little')
    bmp_info_header += (0).to_bytes(4, 'little')
    bmp_info_header += bmp_data_size.to_bytes(4, 'little')
    bmp_info_header += (0).to_bytes(16, 'little')

    image_data = bytearray(bmp_data_size)
    cx = width // 2
    cy = height // 2
    radius = 2
    for y in range(height):
        for x in range(width):
            dx = x - cx
            dy = y - cy
            dist_sq = dx * dx + dy * dy
            alpha = 200 if dist_sq <= radius * radius else 0
            idx = ((height - 1 - y) * width + x) * 4
            if alpha:
                image_data[idx:idx + 4] = bytes([224, 224, 224, alpha])
            else:
                image_data[idx:idx + 4] = bytes([0, 0, 0, 0])

    with open(icon_path, 'wb') as f:
        f.write(ico_header)
        f.write(ico_directory)
        f.write(bmp_file_header)
        f.write(bmp_info_header)
        f.write(image_data)


def create_icon(icon_path):
    """Genera el archivo ICO que usará la aplicación."""
    if HAS_PIL:
        img = Image.new('RGBA', (16, 16), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.ellipse((6, 6, 10, 10), fill=(224, 224, 224, 200))
        img.save(icon_path, format='ICO', sizes=[(16, 16)])
    else:
        _create_simple_ico(icon_path)


def build_executable():
    cwd = os.getcwd()
    icon_path = os.path.join(cwd, 'app_icon.ico')
    create_icon(icon_path)

    cmd = [
        sys.executable,
        '-m',
        'PyInstaller',
        '--onefile',
        '--windowed',
        '--name=Ejercicios_IA',
        f'--icon={icon_path}',
        '--add-data=Common;Common',
        '--add-data=KNN;KNN',
        '--add-data=MLP;MLP',
        '--add-data=Naive_Bayes;Naive_Bayes',
        '--add-data=Perceptron;Perceptron',
        '--add-data=SVM;SVM',
        'inicio.py',
    ]

    print("Ejecutando PyInstaller...")
    subprocess.run(cmd, check=True)
    print("\n[OK] Ejecutable generado en dist/Ejercicios_IA.exe")


if __name__ == "__main__":
    build_executable()

