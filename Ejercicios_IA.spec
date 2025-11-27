# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['inicio.py'],
    pathex=[],
    binaries=[],
    datas=[('Common', 'Common'), ('KNN', 'KNN'), ('MLP', 'MLP'), ('Naive_Bayes', 'Naive_Bayes'), ('Perceptron', 'Perceptron'), ('SVM', 'SVM')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='Ejercicios_IA',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['D:\\Facultad\\5to\\IA 2\\App recu\\app_icon.ico'],
)
