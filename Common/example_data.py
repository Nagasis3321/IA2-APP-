"""
Repositorio centralizado de ejercicios de ejemplo para cada vista.

Cada ejemplo incluye:
- key: identificador interno
- title: título descriptivo
- description: breve explicación del escenario
- data: estructura de datos nativa que cada vista puede cargar directamente
"""

import json
import re
from pathlib import Path
from copy import deepcopy


BASE_EXAMPLES = {
    "mlp_calculation": [
        {
            "key": "mlp_lineal_basico",
            "title": "Lineal 2x2 balanceada",
            "description": "Dos entradas lineales con dos neuronas ocultas lineales y dos salidas directas.",
            "data": {
                "learning_rate": 0.5,
                "neurons": [
                    {"name": "X1", "type": "input", "activation": "Lineal"},
                    {"name": "X2", "type": "input", "activation": "Lineal"},
                    {"name": "O1", "type": "hidden", "activation": "Lineal"},
                    {"name": "O2", "type": "hidden", "activation": "Lineal"},
                    {"name": "S1", "type": "output", "activation": "Lineal"},
                    {"name": "S2", "type": "output", "activation": "Lineal"},
                ],
                "connections": [
                    {"from": "X1", "to": "O1", "weight": 0.1, "has_weight": True},
                    {"from": "X2", "to": "O1", "weight": 0.2, "has_weight": True},
                    {"from": "X1", "to": "O2", "weight": 0.5, "has_weight": True},
                    {"from": "X2", "to": "O2", "weight": 0.9, "has_weight": True},
                    {"from": "O1", "to": "S1", "weight": 1.0, "has_weight": False},
                    {"from": "O1", "to": "S2", "weight": 0.2, "has_weight": True},
                    {"from": "O2", "to": "S1", "weight": 0.1, "has_weight": True},
                    {"from": "O2", "to": "S2", "weight": 1.0, "has_weight": False},
                ],
                "inputs": {"X1": 5.0, "X2": 9.0},
                "targets": {"S1": 1.0, "S2": 1.0},
            },
        },
        {
            "key": "mlp_mixto_control_temperatura",
            "title": "Control mixto 3 entradas",
            "description": "Tres entradas (temperatura, humedad, presión) con capa oculta sigmoidal y salida lineal.",
            "data": {
                "learning_rate": 0.3,
                "neurons": [
                    {"name": "X1", "type": "input", "activation": "Lineal"},
                    {"name": "X2", "type": "input", "activation": "Lineal"},
                    {"name": "X3", "type": "input", "activation": "Lineal"},
                    {"name": "O1", "type": "hidden", "activation": "Sigmoidal"},
                    {"name": "O2", "type": "hidden", "activation": "Sigmoidal"},
                    {"name": "O3", "type": "hidden", "activation": "Lineal"},
                    {"name": "S1", "type": "output", "activation": "Lineal"},
                ],
                "connections": [
                    {"from": "X1", "to": "O1", "weight": 0.4, "has_weight": True},
                    {"from": "X2", "to": "O1", "weight": -0.2, "has_weight": True},
                    {"from": "X3", "to": "O1", "weight": 0.7, "has_weight": True},
                    {"from": "X1", "to": "O2", "weight": 0.1, "has_weight": True},
                    {"from": "X2", "to": "O2", "weight": 0.3, "has_weight": True},
                    {"from": "X3", "to": "O2", "weight": 0.9, "has_weight": True},
                    {"from": "O1", "to": "O3", "weight": 0.5, "has_weight": True},
                    {"from": "O2", "to": "O3", "weight": 0.6, "has_weight": True},
                    {"from": "O3", "to": "S1", "weight": 1.0, "has_weight": False},
                ],
                "inputs": {"X1": 18.0, "X2": 0.45, "X3": 1013.0},
                "targets": {"S1": 0.8},
            },
        },
        {
            "key": "mlp_dos_capas_sigmoidales",
            "title": "Arquitectura con cadena sigmoidal",
            "description": "Ejemplo de dos capas ocultas sigmoides para clasificar tres etiquetas.",
            "data": {
                "learning_rate": 0.45,
                "neurons": [
                    {"name": "X1", "type": "input", "activation": "Lineal"},
                    {"name": "X2", "type": "input", "activation": "Lineal"},
                    {"name": "X3", "type": "input", "activation": "Lineal"},
                    {"name": "H1", "type": "hidden", "activation": "Sigmoidal"},
                    {"name": "H2", "type": "hidden", "activation": "Sigmoidal"},
                    {"name": "H3", "type": "hidden", "activation": "Sigmoidal"},
                    {"name": "O1", "type": "hidden", "activation": "Sigmoidal"},
                    {"name": "S1", "type": "output", "activation": "Lineal"},
                    {"name": "S2", "type": "output", "activation": "Lineal"},
                    {"name": "S3", "type": "output", "activation": "Lineal"},
                ],
                "connections": [
                    {"from": "X1", "to": "H1", "weight": -0.3, "has_weight": True},
                    {"from": "X2", "to": "H1", "weight": 0.25, "has_weight": True},
                    {"from": "X3", "to": "H1", "weight": -0.1, "has_weight": True},
                    {"from": "X1", "to": "H2", "weight": 0.45, "has_weight": True},
                    {"from": "X2", "to": "H2", "weight": -0.35, "has_weight": True},
                    {"from": "X3", "to": "H2", "weight": 0.2, "has_weight": True},
                    {"from": "X1", "to": "H3", "weight": 0.15, "has_weight": True},
                    {"from": "X2", "to": "H3", "weight": 0.32, "has_weight": True},
                    {"from": "X3", "to": "H3", "weight": 0.28, "has_weight": True},
                    {"from": "H1", "to": "O1", "weight": 0.6, "has_weight": True},
                    {"from": "H2", "to": "O1", "weight": -0.4, "has_weight": True},
                    {"from": "H3", "to": "O1", "weight": 0.5, "has_weight": True},
                    {"from": "O1", "to": "S1", "weight": 1.0, "has_weight": False},
                    {"from": "O1", "to": "S2", "weight": 0.8, "has_weight": True},
                    {"from": "O1", "to": "S3", "weight": 0.3, "has_weight": True},
                ],
                "inputs": {"X1": 0.7, "X2": -1.2, "X3": 2.2},
                "targets": {"S1": 0.0, "S2": 1.0, "S3": 0.0},
            },
        },
        {
            "key": "mlp_detector_energia",
            "title": "Detector de energía con conexiones directas",
            "description": "Mezcla conexiones entrada→salida implícitas para mostrar rutas cortas.",
            "data": {
                "learning_rate": 0.4,
                "neurons": [
                    {"name": "X1", "type": "input", "activation": "Lineal"},
                    {"name": "X2", "type": "input", "activation": "Lineal"},
                    {"name": "O1", "type": "hidden", "activation": "Lineal"},
                    {"name": "O2", "type": "hidden", "activation": "Sigmoidal"},
                    {"name": "S1", "type": "output", "activation": "Lineal"},
                ],
                "connections": [
                    {"from": "X1", "to": "O1", "weight": 0.2, "has_weight": True},
                    {"from": "X2", "to": "O1", "weight": -0.1, "has_weight": True},
                    {"from": "X1", "to": "O2", "weight": 0.6, "has_weight": True},
                    {"from": "O1", "to": "O2", "weight": 0.9, "has_weight": True},
                    {"from": "O2", "to": "S1", "weight": 1.0, "has_weight": False},
                    {"from": "X2", "to": "S1", "weight": 0.4, "has_weight": True},
                ],
                "inputs": {"X1": 1.5, "X2": -0.8},
                "targets": {"S1": 0.6},
            },
        },
        {
            "key": "mlp_sensor_multisalida",
            "title": "Sensor multisalida 4→3",
            "description": "Cuatro sensores de entrada, tres neuronas ocultas sigmoides y tres salidas para eventos.",
            "data": {
                "learning_rate": 0.25,
                "neurons": [
                    {"name": "X1", "type": "input", "activation": "Lineal"},
                    {"name": "X2", "type": "input", "activation": "Lineal"},
                    {"name": "X3", "type": "input", "activation": "Lineal"},
                    {"name": "X4", "type": "input", "activation": "Lineal"},
                    {"name": "O1", "type": "hidden", "activation": "Sigmoidal"},
                    {"name": "O2", "type": "hidden", "activation": "Sigmoidal"},
                    {"name": "O3", "type": "hidden", "activation": "Sigmoidal"},
                    {"name": "S1", "type": "output", "activation": "Lineal"},
                    {"name": "S2", "type": "output", "activation": "Lineal"},
                    {"name": "S3", "type": "output", "activation": "Lineal"},
                ],
                "connections": [
                    {"from": "X1", "to": "O1", "weight": 0.3, "has_weight": True},
                    {"from": "X2", "to": "O1", "weight": 0.1, "has_weight": True},
                    {"from": "X3", "to": "O1", "weight": -0.2, "has_weight": True},
                    {"from": "X4", "to": "O1", "weight": 0.7, "has_weight": True},
                    {"from": "X1", "to": "O2", "weight": -0.4, "has_weight": True},
                    {"from": "X2", "to": "O2", "weight": 0.6, "has_weight": True},
                    {"from": "X3", "to": "O2", "weight": 0.2, "has_weight": True},
                    {"from": "X4", "to": "O2", "weight": -0.1, "has_weight": True},
                    {"from": "X1", "to": "O3", "weight": 0.5, "has_weight": True},
                    {"from": "X2", "to": "O3", "weight": 0.5, "has_weight": True},
                    {"from": "X3", "to": "O3", "weight": -0.3, "has_weight": True},
                    {"from": "X4", "to": "O3", "weight": 0.4, "has_weight": True},
                    {"from": "O1", "to": "S1", "weight": 0.8, "has_weight": True},
                    {"from": "O2", "to": "S1", "weight": -0.2, "has_weight": True},
                    {"from": "O3", "to": "S1", "weight": 0.6, "has_weight": True},
                    {"from": "O1", "to": "S2", "weight": -0.4, "has_weight": True},
                    {"from": "O2", "to": "S2", "weight": 0.9, "has_weight": True},
                    {"from": "O3", "to": "S2", "weight": 0.5, "has_weight": True},
                    {"from": "O1", "to": "S3", "weight": 0.3, "has_weight": True},
                    {"from": "O2", "to": "S3", "weight": 0.4, "has_weight": True},
                    {"from": "O3", "to": "S3", "weight": 0.8, "has_weight": True},
                ],
                "inputs": {"X1": -0.5, "X2": 0.8, "X3": 1.2, "X4": -1.0},
                "targets": {"S1": 0.0, "S2": 1.0, "S3": 1.0},
            },
        },
    ],
    "mlp_design": [
        {
            "key": "design_lineal_2x2",
            "title": "Red 2-2-1 lineal",
            "description": "Dos entradas, dos ocultas lineales y una salida para pruebas rápidas.",
            "data": {
                "learning_rate": 0.5,
                "inputs": {"X1": 1.0, "X2": 0.5},
                "targets": {"S1": 1.0},
                "neurons": [
                    {"name": "X1", "type": "input", "x": 100, "y": 150, "activation": "Lineal"},
                    {"name": "X2", "type": "input", "x": 100, "y": 250, "activation": "Lineal"},
                    {"name": "O1", "type": "hidden", "x": 300, "y": 150, "activation": "Lineal"},
                    {"name": "O2", "type": "hidden", "x": 300, "y": 250, "activation": "Lineal"},
                    {"name": "S1", "type": "output", "x": 520, "y": 200, "activation": "Lineal"},
                ],
                "connections": [
                    {"from": "X1", "to": "O1", "weight": 0.2, "has_weight": True},
                    {"from": "X1", "to": "O2", "weight": -0.1, "has_weight": True},
                    {"from": "X2", "to": "O1", "weight": 0.4, "has_weight": True},
                    {"from": "X2", "to": "O2", "weight": 0.3, "has_weight": True},
                    {"from": "O1", "to": "S1", "weight": 1.0, "has_weight": False},
                    {"from": "O2", "to": "S1", "weight": 1.0, "has_weight": False},
                ],
            },
        },
        {
            "key": "design_sigmoidal_3x3",
            "title": "Red 3 entradas + ocultas sigmoidales",
            "description": "Tres entradas, tres ocultas sigmoidales y dos salidas.",
            "data": {
                "learning_rate": 0.35,
                "inputs": {"X1": 0.8, "X2": -0.1, "X3": 1.2},
                "targets": {"S1": 0.0, "S2": 1.0},
                "neurons": [
                    {"name": "X1", "type": "input", "x": 100, "y": 120, "activation": "Lineal"},
                    {"name": "X2", "type": "input", "x": 100, "y": 210, "activation": "Lineal"},
                    {"name": "X3", "type": "input", "x": 100, "y": 300, "activation": "Lineal"},
                    {"name": "O1", "type": "hidden", "x": 320, "y": 120, "activation": "Sigmoidal"},
                    {"name": "O2", "type": "hidden", "x": 320, "y": 210, "activation": "Sigmoidal"},
                    {"name": "O3", "type": "hidden", "x": 320, "y": 300, "activation": "Sigmoidal"},
                    {"name": "S1", "type": "output", "x": 560, "y": 170, "activation": "Lineal"},
                    {"name": "S2", "type": "output", "x": 560, "y": 260, "activation": "Lineal"},
                ],
                "connections": [
                    {"from": "X1", "to": "O1", "weight": 0.5, "has_weight": True},
                    {"from": "X1", "to": "O2", "weight": -0.2, "has_weight": True},
                    {"from": "X2", "to": "O2", "weight": 0.3, "has_weight": True},
                    {"from": "X3", "to": "O3", "weight": 0.6, "has_weight": True},
                    {"from": "O1", "to": "S1", "weight": 1.0, "has_weight": False},
                    {"from": "O2", "to": "S1", "weight": 0.4, "has_weight": True},
                    {"from": "O2", "to": "S2", "weight": 0.7, "has_weight": True},
                    {"from": "O3", "to": "S2", "weight": 1.0, "has_weight": False},
                ],
            },
        },
        {
            "key": "design_cascade_hidden",
            "title": "Red con dos capas ocultas",
            "description": "Demuestra conexiones ocultas→ocultas y salidas directas.",
            "data": {
                "learning_rate": 0.4,
                "inputs": {"X1": -1.0, "X2": 0.5},
                "targets": {"S1": 0.3},
                "neurons": [
                    {"name": "X1", "type": "input", "x": 100, "y": 180, "activation": "Lineal"},
                    {"name": "X2", "type": "input", "x": 100, "y": 260, "activation": "Lineal"},
                    {"name": "O1", "type": "hidden", "x": 280, "y": 150, "activation": "Lineal"},
                    {"name": "O2", "type": "hidden", "x": 280, "y": 250, "activation": "Sigmoidal"},
                    {"name": "O3", "type": "hidden", "x": 420, "y": 200, "activation": "Sigmoidal"},
                    {"name": "S1", "type": "output", "x": 600, "y": 210, "activation": "Lineal"},
                ],
                "connections": [
                    {"from": "X1", "to": "O1", "weight": 0.25, "has_weight": True},
                    {"from": "X2", "to": "O2", "weight": 0.75, "has_weight": True},
                    {"from": "O1", "to": "O3", "weight": 0.6, "has_weight": True},
                    {"from": "O2", "to": "O3", "weight": -0.3, "has_weight": True},
                    {"from": "O3", "to": "S1", "weight": 1.0, "has_weight": False},
                ],
            },
        },
        {
            "key": "design_direct_inputs_to_output",
            "title": "Entradas directas a salida",
            "description": "Muestra conexiones entrada→salida junto con ocultas.",
            "data": {
                "learning_rate": 0.6,
                "inputs": {"X1": 0.2, "X2": -0.4, "X3": 1.0},
                "targets": {"S1": 0.9},
                "neurons": [
                    {"name": "X1", "type": "input", "x": 80, "y": 140, "activation": "Lineal"},
                    {"name": "X2", "type": "input", "x": 80, "y": 220, "activation": "Lineal"},
                    {"name": "X3", "type": "input", "x": 80, "y": 300, "activation": "Lineal"},
                    {"name": "O1", "type": "hidden", "x": 280, "y": 180, "activation": "Sigmoidal"},
                    {"name": "O2", "type": "hidden", "x": 280, "y": 260, "activation": "Lineal"},
                    {"name": "S1", "type": "output", "x": 520, "y": 220, "activation": "Lineal"},
                ],
                "connections": [
                    {"from": "X1", "to": "O1", "weight": 0.55, "has_weight": True},
                    {"from": "X2", "to": "O1", "weight": -0.25, "has_weight": True},
                    {"from": "X3", "to": "O2", "weight": 0.35, "has_weight": True},
                    {"from": "O1", "to": "S1", "weight": 1.0, "has_weight": False},
                    {"from": "O2", "to": "S1", "weight": 1.0, "has_weight": False},
                    {"from": "X2", "to": "S1", "weight": 0.4, "has_weight": True},
                ],
            },
        },
        {
            "key": "design_sensor_multisalida",
            "title": "Sensor multisalida 4-3-2",
            "description": "Cuatro entradas, tres ocultas sigmoides y dos salidas para experimentos.",
            "data": {
                "learning_rate": 0.3,
                "inputs": {"X1": 0.6, "X2": -0.2, "X3": 1.4, "X4": 0.0},
                "targets": {"S1": 0.0, "S2": 1.0},
                "neurons": [
                    {"name": "X1", "type": "input", "x": 70, "y": 120, "activation": "Lineal"},
                    {"name": "X2", "type": "input", "x": 70, "y": 200, "activation": "Lineal"},
                    {"name": "X3", "type": "input", "x": 70, "y": 280, "activation": "Lineal"},
                    {"name": "X4", "type": "input", "x": 70, "y": 360, "activation": "Lineal"},
                    {"name": "O1", "type": "hidden", "x": 300, "y": 150, "activation": "Sigmoidal"},
                    {"name": "O2", "type": "hidden", "x": 300, "y": 240, "activation": "Sigmoidal"},
                    {"name": "O3", "type": "hidden", "x": 300, "y": 330, "activation": "Sigmoidal"},
                    {"name": "S1", "type": "output", "x": 560, "y": 190, "activation": "Lineal"},
                    {"name": "S2", "type": "output", "x": 560, "y": 300, "activation": "Lineal"},
                ],
                "connections": [
                    {"from": "X1", "to": "O1", "weight": 0.45, "has_weight": True},
                    {"from": "X2", "to": "O1", "weight": 0.12, "has_weight": True},
                    {"from": "X3", "to": "O2", "weight": -0.3, "has_weight": True},
                    {"from": "X4", "to": "O3", "weight": 0.52, "has_weight": True},
                    {"from": "O1", "to": "S1", "weight": 1.0, "has_weight": False},
                    {"from": "O2", "to": "S1", "weight": 0.25, "has_weight": True},
                    {"from": "O2", "to": "S2", "weight": 0.6, "has_weight": True},
                    {"from": "O3", "to": "S2", "weight": 1.0, "has_weight": False},
                ],
            },
        },
    ],
    "perceptron": [
        {
            "key": "perc_or_lineal",
            "title": "Operador OR clásico",
            "description": "Ejemplo linealmente separable para repasar la regla delta.",
            "data": {
                "csv": "x1,x2,clase\n0,0,0\n0,1,1\n1,0,1\n1,1,1\n",
                "params": {"eta": "0.3", "theta": "0.5", "w_init": "0.1,0.0,0.0", "max_epochs": "50"},
            },
        },
        {
            "key": "perc_and_ruidoso",
            "title": "AND con ruido controlado",
            "description": "Permite observar ajustes de pesos frente a ejemplos adicionales negativos.",
            "data": {
                "csv": "x1,x2,clase\n0,0,0\n0,1,0\n1,0,0\n1,1,1\n-0.2,1.0,0\n1.1,-0.1,0\n",
                "params": {"eta": "0.4", "theta": "0.5", "w_init": "0.2,-0.1,0.05", "max_epochs": "80"},
            },
        },
        {
            "key": "perc_xor_no_separable",
            "title": "Patrón XOR (no separable)",
            "description": "Caso clásico en el que el perceptrón monocapa no converge.",
            "data": {
                "csv": "x1,x2,clase\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n",
                "params": {"eta": "0.2", "theta": "0.5", "w_init": "0.0,0.0,0.0", "max_epochs": "200"},
            },
        },
        {
            "key": "perc_tres_caracteristicas",
            "title": "Clasificación con 3 atributos",
            "description": "Ejercicio para practicar con x1,x2,x3 y analizar la frontera en R3.",
            "data": {
                "csv": "x1,x2,x3,clase\n1,2,0,0\n2,1,1,0\n3,0,1,0\n-1,-2,-1,1\n-2,-1,-1,1\n-1,-3,0,1\n",
                "params": {"eta": "0.35", "theta": "0.2", "w_init": "0.3,-0.2,0.1,0.0", "max_epochs": "120"},
            },
        },
        {
            "key": "perc_datos_desbalanceados",
            "title": "Dataset desbalanceado",
            "description": "Muestra el efecto del desbalance clase 0 vs clase 1.",
            "data": {
                "csv": "x1,x2,clase\n2,3,0\n2,2,0\n1,2,0\n0,1,0\n-2,-3,1\n-3,-2,1\n-1,-4,1\n-2,-2,1\n-3,-4,1\n",
                "params": {"eta": "0.45", "theta": "0.4", "w_init": "0.5,0.1,-0.2", "max_epochs": "150"},
            },
        },
    ],
    "naive_bayes_gaussian": [
        {
            "key": "nbg_basico_bivariado",
            "title": "Dos clases, dos atributos",
            "description": "Escenario similar al ejercicio guía con distribución bivariada.",
            "data": {
                "classes": ["C1", "C2"],
                "class_counts": {"C1": 30, "C2": 20},
                "attributes": ["d1", "d2"],
                "gaussian_params": {
                    "C1": {"d1": {"mu": -2.3, "sigma": 0.81}, "d2": {"mu": 11.16, "sigma": 2.08}},
                    "C2": {"d1": {"mu": 5.8, "sigma": 1.2}, "d2": {"mu": -1.5, "sigma": 2.27}},
                },
                "instances": [
                    {"name": "In1", "values": {"d1": 2.5, "d2": -1.8}},
                    {"name": "In2", "values": {"d1": -2.6, "d2": 10.0}},
                ],
            },
        },
        {
            "key": "nbg_con_tres_atributos",
            "title": "Tres atributos continuos",
            "description": "Clasificación de sensores (temperatura, humedad, vibración).",
            "data": {
                "classes": ["Normal", "Alerta"],
                "class_counts": {"Normal": 45, "Alerta": 15},
                "attributes": ["temp", "hum", "vib"],
                "gaussian_params": {
                    "Normal": {
                        "temp": {"mu": 22.0, "sigma": 1.8},
                        "hum": {"mu": 45.0, "sigma": 5.0},
                        "vib": {"mu": 0.5, "sigma": 0.15},
                    },
                    "Alerta": {
                        "temp": {"mu": 28.5, "sigma": 2.3},
                        "hum": {"mu": 60.0, "sigma": 6.0},
                        "vib": {"mu": 0.9, "sigma": 0.2},
                    },
                },
                "instances": [
                    {"name": "Lote_A", "values": {"temp": 24.0, "hum": 50.0, "vib": 0.6}},
                    {"name": "Lote_B", "values": {"temp": 29.0, "hum": 62.0, "vib": 0.95}},
                ],
            },
        },
        {
            "key": "nbg_tres_clases",
            "title": "Tres clases con atributos correlacionados",
            "description": "Atributos de color y textura para clasificar frutas.",
            "data": {
                "classes": ["Manzana", "Pera", "Ciruela"],
                "class_counts": {"Manzana": 25, "Pera": 18, "Ciruela": 12},
                "attributes": ["color", "textura"],
                "gaussian_params": {
                    "Manzana": {"color": {"mu": 0.8, "sigma": 0.05}, "textura": {"mu": 0.4, "sigma": 0.08}},
                    "Pera": {"color": {"mu": 0.6, "sigma": 0.07}, "textura": {"mu": 0.5, "sigma": 0.1}},
                    "Ciruela": {"color": {"mu": 0.4, "sigma": 0.06}, "textura": {"mu": 0.3, "sigma": 0.05}},
                },
                "instances": [
                    {"name": "Muestra_R1", "values": {"color": 0.7, "textura": 0.45}},
                    {"name": "Muestra_R2", "values": {"color": 0.38, "textura": 0.32}},
                ],
            },
        },
        {
            "key": "nbg_distribucion_estudiantes",
            "title": "Notas de estudiantes (aprobado/desaprobado)",
            "description": "Usa atributos examen y proyecto para modelar aprobaciones.",
            "data": {
                "classes": ["Aprueba", "Recupera"],
                "class_counts": {"Aprueba": 60, "Recupera": 25},
                "attributes": ["examen", "proyecto"],
                "gaussian_params": {
                    "Aprueba": {"examen": {"mu": 7.5, "sigma": 1.1}, "proyecto": {"mu": 8.0, "sigma": 0.8}},
                    "Recupera": {"examen": {"mu": 4.2, "sigma": 1.3}, "proyecto": {"mu": 5.1, "sigma": 1.4}},
                },
                "instances": [
                    {"name": "Alumno_X", "values": {"examen": 6.8, "proyecto": 7.6}},
                    {"name": "Alumno_Y", "values": {"examen": 4.5, "proyecto": 5.0}},
                ],
            },
        },
        {
            "key": "nbg_sensor_triaxial",
            "title": "Sensores triaxiales (vibración)",
            "description": "Clasifica maquinaria en estado Estable o Crítico según vibraciones xyz.",
            "data": {
                "classes": ["Estable", "Crítico"],
                "class_counts": {"Estable": 40, "Crítico": 10},
                "attributes": ["vx", "vy", "vz"],
                "gaussian_params": {
                    "Estable": {
                        "vx": {"mu": 0.05, "sigma": 0.01},
                        "vy": {"mu": 0.04, "sigma": 0.015},
                        "vz": {"mu": 0.06, "sigma": 0.02},
                    },
                    "Crítico": {
                        "vx": {"mu": 0.15, "sigma": 0.04},
                        "vy": {"mu": 0.13, "sigma": 0.035},
                        "vz": {"mu": 0.2, "sigma": 0.05},
                    },
                },
                "instances": [
                    {"name": "Equipo_A", "values": {"vx": 0.07, "vy": 0.05, "vz": 0.08}},
                    {"name": "Equipo_B", "values": {"vx": 0.18, "vy": 0.14, "vz": 0.19}},
                ],
            },
        },
    ],
    "naive_bayes_histogram": [
        {
            "key": "nbh_credito_clientes",
            "title": "Perfil crediticio (3 clases)",
            "description": "Replica el ejercicio con scoring (Sc) y compras (Co) en rangos.",
            "data": {
                "total_samples": 250000,
                "classes": ["C1", "C2", "C3"],
                "class_priors": {"C1": 0.3, "C2": 0.2, "C3": 0.5},
                "attributes": ["Sc", "Co"],
                "histogram_data": {
                    "Sc": {
                        "ranges": [[None, -1.5], [-1.5, 1], [1, 2.5], [2.5, 4], [4, 6], [6, None]],
                        "C1": [2, 21000, 11000, 30000, 12980, 18],
                        "C2": [10, 10000, 10000, 24000, 5980, 10],
                        "C3": [20, 60000, 20000, 20000, 24960, 20],
                    },
                    "Co": {
                        "ranges": [[None, -900], [-900, -200], [-200, 500], [500, 1000], [1000, 1500], [1500, None]],
                        "C1": [8, 11000, 10000, 40000, 13980, 12],
                        "C2": [4, 2000, 18000, 20000, 9980, 16],
                        "C3": [20, 50000, 30000, 14000, 30960, 20],
                    },
                },
                "instances": [
                    {"name": "N1", "values": {"Sc": 1.4, "Co": 3500}},
                    {"name": "N2", "values": {"Sc": -4.0, "Co": -800}},
                ],
            },
        },
        {
            "key": "nbh_morfologia_flores",
            "title": "Histogramas de pétalos",
            "description": "Clasifica flores en tres especies usando largo y ancho del pétalo.",
            "data": {
                "total_samples": 150,
                "classes": ["Setosa", "Versicolor", "Virginica"],
                "class_priors": {"Setosa": 0.33, "Versicolor": 0.34, "Virginica": 0.33},
                "attributes": ["petal_len", "petal_wid"],
                "histogram_data": {
                    "petal_len": {
                        "ranges": [[None, 1.5], [1.5, 4.5], [4.5, None]],
                        "Setosa": [50, 0, 0],
                        "Versicolor": [0, 48, 2],
                        "Virginica": [0, 6, 44],
                    },
                    "petal_wid": {
                        "ranges": [[None, 0.5], [0.5, 1.5], [1.5, None]],
                        "Setosa": [45, 5, 0],
                        "Versicolor": [0, 47, 3],
                        "Virginica": [0, 10, 40],
                    },
                },
                "instances": [
                    {"name": "Flor_A", "values": {"petal_len": 1.3, "petal_wid": 0.3}},
                    {"name": "Flor_B", "values": {"petal_len": 5.1, "petal_wid": 1.7}},
                ],
            },
        },
        {
            "key": "nbh_segmentacion_clientes",
            "title": "Segmentación retail con dos atributos",
            "description": "Histograma de visitas mensuales y ticket promedio.",
            "data": {
                "total_samples": 1200,
                "classes": ["Digital", "Mixto"],
                "class_priors": {"Digital": 0.55, "Mixto": 0.45},
                "attributes": ["visitas", "ticket"],
                "histogram_data": {
                    "visitas": {
                        "ranges": [[None, 2], [2, 5], [5, 10], [10, None]],
                        "Digital": [100, 260, 180, 120],
                        "Mixto": [80, 150, 170, 140],
                    },
                    "ticket": {
                        "ranges": [[None, 20], [20, 40], [40, 80], [80, None]],
                        "Digital": [200, 250, 150, 60],
                        "Mixto": [90, 140, 190, 130],
                    },
                },
                "instances": [
                    {"name": "Cliente_X", "values": {"visitas": 4.0, "ticket": 30}},
                    {"name": "Cliente_Y", "values": {"visitas": 11.0, "ticket": 95}},
                ],
            },
        },
        {
            "key": "nbh_salud_pacientes",
            "title": "Rangos de glucosa y presión",
            "description": "Clasifica pacientes en Bajo Riesgo / Riesgo según mediciones discretizadas.",
            "data": {
                "total_samples": 800,
                "classes": ["Bajo", "Riesgo"],
                "class_priors": {"Bajo": 0.65, "Riesgo": 0.35},
                "attributes": ["glucosa", "presion"],
                "histogram_data": {
                    "glucosa": {
                        "ranges": [[None, 90], [90, 110], [110, 140], [140, None]],
                        "Bajo": [180, 230, 80, 30],
                        "Riesgo": [15, 40, 65, 90],
                    },
                    "presion": {
                        "ranges": [[None, 70], [70, 90], [90, 110], [110, None]],
                        "Bajo": [160, 190, 110, 32],
                        "Riesgo": [10, 45, 70, 55],
                    },
                },
                "instances": [
                    {"name": "Paciente_A", "values": {"glucosa": 95, "presion": 88}},
                    {"name": "Paciente_B", "values": {"glucosa": 150, "presion": 120}},
                ],
            },
        },
        {
            "key": "nbh_ventas_multicanal",
            "title": "Ventas online vs tienda física",
            "description": "Incluye atributo de recurrencia y promedio de compra.",
            "data": {
                "total_samples": 500,
                "classes": ["Online", "Híbrido"],
                "class_priors": {"Online": 0.4, "Híbrido": 0.6},
                "attributes": ["recurrencia", "ticket_prom"],
                "histogram_data": {
                    "recurrencia": {
                        "ranges": [[None, 1], [1, 3], [3, 6], [6, None]],
                        "Online": [40, 90, 45, 25],
                        "Híbrido": [20, 80, 110, 90],
                    },
                    "ticket_prom": {
                        "ranges": [[None, 30], [30, 60], [60, 100], [100, None]],
                        "Online": [60, 80, 45, 15],
                        "Híbrido": [20, 60, 110, 110],
                    },
                },
                "instances": [
                    {"name": "Perfil_A", "values": {"recurrencia": 2.0, "ticket_prom": 35}},
                    {"name": "Perfil_B", "values": {"recurrencia": 7.5, "ticket_prom": 120}},
                ],
            },
        },
    ],
    "knn": [
        {
            "key": "knn_r2_basico",
            "title": "Clasificación R2 balanceada",
            "description": "Mismo set que el ejemplo guía (k=3, no ponderado).",
            "data": {
                "num_dimensions": 2,
                "k_inicial": 3,
                "use_weighted": False,
                "datos_entrenamiento": [
                    {"x1": -3.1, "x2": 13.7, "clase": 0},
                    {"x1": -1.2, "x2": 11.2, "clase": 0},
                    {"x1": -2.7, "x2": 8.6, "clase": 0},
                    {"x1": 5.1, "x2": 1.5, "clase": 1},
                    {"x1": 4.8, "x2": -4.0, "clase": 1},
                    {"x1": 7.5, "x2": -2.0, "clase": 1},
                ],
                "instancias_a_clasificar": [
                    {"nombre": "In1", "x1": 2.5, "x2": -1.8},
                    {"nombre": "In2", "x1": -2.6, "x2": 10.0},
                ],
            },
        },
        {
            "key": "knn_r3_ponderado",
            "title": "R3 ponderado (sensor N)",
            "description": "Tres dimensiones, k=3 y ponderación 1/d².",
            "data": {
                "num_dimensions": 3,
                "k_inicial": 3,
                "use_weighted": True,
                "datos_entrenamiento": [
                    {"x1": 9.2, "x2": 5.2, "x3": 1.3, "clase": "C1"},
                    {"x1": 8.7, "x2": 7.9, "x3": 1.4, "clase": "C1"},
                    {"x1": 5.7, "x2": 4.1, "x3": 2.1, "clase": "C2"},
                    {"x1": 4.7, "x2": 5.8, "x3": 1.8, "clase": "C2"},
                    {"x1": 7.0, "x2": 4.6, "x3": 1.4, "clase": "C1"},
                    {"x1": 2.4, "x2": 3.4, "x3": 2.0, "clase": "C2"},
                ],
                "instancias_a_clasificar": [
                    {"nombre": "N", "x1": 1.0, "x2": -1.0, "x3": 1.0},
                ],
            },
        },
        {
            "key": "knn_k_grande_sensible",
            "title": "Sensibilidad al k grande",
            "description": "Dato diseñado para mostrar que k=7 produce sobre-suavizado.",
            "data": {
                "num_dimensions": 2,
                "k_inicial": 7,
                "use_weighted": False,
                "datos_entrenamiento": [
                    {"x1": -2, "x2": 0, "clase": 0},
                    {"x1": -1.5, "x2": 0.5, "clase": 0},
                    {"x1": -1.0, "x2": -0.5, "clase": 0},
                    {"x1": 0.5, "x2": 0.5, "clase": 1},
                    {"x1": 1.0, "x2": 0.0, "clase": 1},
                    {"x1": 1.5, "x2": -0.5, "clase": 1},
                    {"x1": 2.0, "x2": 0.2, "clase": 1},
                    {"x1": 0.0, "x2": 1.5, "clase": 0},
                    {"x1": 0.0, "x2": -1.5, "clase": 1},
                ],
                "instancias_a_clasificar": [
                    {"nombre": "P", "x1": 0.2, "x2": 0.1},
                ],
            },
        },
        {
            "key": "knn_cluster_multiclase",
            "title": "Tres clases en R2",
            "description": "Ideal para practicar votaciones con más de dos etiquetas.",
            "data": {
                "num_dimensions": 2,
                "k_inicial": 5,
                "use_weighted": False,
                "datos_entrenamiento": [
                    {"x1": -4, "x2": 4, "clase": "A"},
                    {"x1": -3, "x2": 3, "clase": "A"},
                    {"x1": -4, "x2": 2, "clase": "A"},
                    {"x1": 3, "x2": 4, "clase": "B"},
                    {"x1": 4, "x2": 3, "clase": "B"},
                    {"x1": 3, "x2": 2, "clase": "B"},
                    {"x1": 0, "x2": -4, "clase": "C"},
                    {"x1": 1, "x2": -3, "clase": "C"},
                    {"x1": -1, "x2": -3.5, "clase": "C"},
                ],
                "instancias_a_clasificar": [
                    {"nombre": "Centro", "x1": 0.0, "x2": 0.0},
                ],
            },
        },
        {
            "key": "knn_ponderado_con_datos_ruidosos",
            "title": "KNN ponderado con ruido",
            "description": "Incluye puntos alejados para mostrar la ventaja del ponderado.",
            "data": {
                "num_dimensions": 2,
                "k_inicial": 4,
                "use_weighted": True,
                "datos_entrenamiento": [
                    {"x1": 1.0, "x2": 2.0, "clase": 1},
                    {"x1": 1.5, "x2": 1.8, "clase": 1},
                    {"x1": 2.0, "x2": 2.2, "clase": 1},
                    {"x1": -2.0, "x2": -2.2, "clase": 0},
                    {"x1": -1.5, "x2": -2.5, "clase": 0},
                    {"x1": -2.5, "x2": -1.7, "clase": 0},
                    {"x1": 4.5, "x2": 4.8, "clase": 1},  # ruido
                    {"x1": -4.8, "x2": -4.5, "clase": 0},  # ruido
                ],
                "instancias_a_clasificar": [
                    {"nombre": "Q", "x1": 0.8, "x2": 0.6},
                ],
            },
        },
    ],
    "svm_dual": [
        {
            "key": "svm_dual_ejemplo_1",
            "title": "SVM Dual - Ejemplo básico R2 (3 puntos)",
            "description": "Ejemplo del ejercicio guía con 3 vectores en R2: X1=[0,2], X2=[-2,-1], X3=[-1,0] con clases 1, -1, -1.",
            "data": {
                "num_dimensions": 2,
                "vectors": [[0, 2], [-2, -1], [-1, 0]],
                "classes": [1, -1, -1]
            },
        },
        {
            "key": "svm_dual_ejemplo_2",
            "title": "SVM Dual - 4 puntos linealmente separables",
            "description": "Conjunto de 4 puntos en R2 con separación clara entre clases.",
            "data": {
                "num_dimensions": 2,
                "vectors": [[1, 1], [2, 2], [-1, -1], [-2, -2]],
                "classes": [1, 1, -1, -1]
            },
        },
        {
            "key": "svm_dual_ejemplo_3",
            "title": "SVM Dual - R3 con 5 puntos",
            "description": "Ejemplo en espacio tridimensional con 5 vectores de entrenamiento.",
            "data": {
                "num_dimensions": 3,
                "vectors": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0]],
                "classes": [1, 1, 1, -1, -1]
            },
        },
        {
            "key": "svm_dual_ejemplo_4",
            "title": "SVM Dual - Caso no balanceado",
            "description": "Más ejemplos de una clase que de la otra para ver el efecto en la matriz de Gram.",
            "data": {
                "num_dimensions": 2,
                "vectors": [[2, 1], [3, 2], [1, 3], [-1, -1], [-2, -2]],
                "classes": [1, 1, 1, -1, -1]
            },
        },
        {
            "key": "svm_dual_ejemplo_5",
            "title": "SVM Dual - 6 puntos en R2",
            "description": "Conjunto más grande para ver el desarrollo completo de la función dual.",
            "data": {
                "num_dimensions": 2,
                "vectors": [[0, 0], [1, 1], [2, 2], [-1, -1], [-2, -2], [0, -1]],
                "classes": [1, 1, 1, -1, -1, -1]
            },
        },
    ],
}

EXAMPLES = {category: list(items) for category, items in BASE_EXAMPLES.items()}

_SAVED_EXAMPLES_FILE = Path(__file__).parent / "examples_saved.json"
_GUARDADOS_DIR = Path(__file__).resolve().parents[1] / "Guardados"
_saved_examples_cache = None


def _ensure_category(category):
    if category not in EXAMPLES:
        EXAMPLES[category] = []


def _load_saved_examples():
    global _saved_examples_cache
    if _saved_examples_cache is not None:
        return _saved_examples_cache

    if _SAVED_EXAMPLES_FILE.exists():
        try:
            with open(_SAVED_EXAMPLES_FILE, 'r', encoding='utf-8') as f:
                _saved_examples_cache = json.load(f)
        except json.JSONDecodeError:
            _saved_examples_cache = {}
    else:
        _saved_examples_cache = {}

    return _saved_examples_cache


def _save_saved_examples(data):
    with open(_SAVED_EXAMPLES_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    global _saved_examples_cache
    _saved_examples_cache = data


def _slugify(value):
    value = value.lower()
    value = re.sub(r'[^a-z0-9]+', '_', value)
    return value.strip('_') or 'example'


def _initialize_examples():
    saved = _load_saved_examples()
    for category, examples in saved.items():
        _ensure_category(category)
        EXAMPLES[category].extend(examples)

    guardados = _load_guardados_examples()
    for category, examples in guardados.items():
        _ensure_category(category)
        EXAMPLES[category].extend(examples)


def _load_guardados_examples():
    guard_examples = {}
    if not _GUARDADOS_DIR.exists():
        return guard_examples

    for subdir in _GUARDADOS_DIR.iterdir():
        if not subdir.is_dir():
            continue

        for file_path in sorted(subdir.glob("*.json")):
            try:
                data = json.loads(file_path.read_text(encoding='utf-8'))
            except Exception:
                continue

            category = _infer_guard_category(subdir.name, data)
            if not category:
                continue

            example_data = _convert_guard_data(category, data)
            title = file_path.stem
            description = f"Importado desde Guardados/{subdir.name}/{file_path.name}"
            example = {
                "key": f"guardado_{category}_{_slugify(file_path.stem)}",
                "title": title,
                "description": description,
                "data": example_data,
            }

            guard_examples.setdefault(category, []).append(example)

    return guard_examples


def _infer_guard_category(dir_name, data):
    lc = dir_name.lower()
    if lc == "knn":
        return "knn"
    if lc == "mlp":
        return "mlp_design"
    if lc == "perceptron":
        return "perceptron"
    if lc == "svm":
        return "svm_dual"
    if lc == "naive_bayes":
        if "histogram_data" in data:
            return "naive_bayes_histogram"
        if "gaussian_params" in data:
            return "naive_bayes_gaussian"
    return None


def _convert_guard_data(category, raw):
    if category == "knn":
        return _convert_knn_guard_data(raw)
    return raw


def _convert_knn_guard_data(raw):
    training = raw.get("datos_entrenamiento", [])
    if not isinstance(training, list) or not training:
        return raw

    coord_keys = _extract_coordinate_keys(training[0])
    if not coord_keys:
        coord_keys = sorted([k for k in training[0] if k not in ("clase", "class", "label")])

    converted_training = _normalize_knn_records(training, coord_keys)
    instances = _normalize_knn_records(raw.get("instancias_a_clasificar", []), coord_keys, is_instance=True)

    return {
        "num_dimensions": raw.get("num_dimensions", len(coord_keys)),
        "k_inicial": raw.get("k_inicial", raw.get("k", 3)),
        "use_weighted": bool(raw.get("use_weighted", False)),
        "datos_entrenamiento": converted_training,
        "instancias_a_clasificar": instances,
    }


def _extract_coordinate_keys(sample):
    excluded = {"clase", "class", "label", "nombre", "name"}
    keys = [k for k in sample.keys() if k not in excluded]
    def sort_key(key):
        match = re.match(r'^[xX](\d+)$', key)
        if match:
            return (0, int(match.group(1)))
        if key.lower() in ("x", "y", "z"):
            order = {"x": 0, "y": 1, "z": 2}
            return (1, order.get(key.lower(), 99))
        return (2, key.lower())
    return sorted(keys, key=sort_key)


def _normalize_knn_records(records, coord_keys, is_instance=False):
    normalized = []
    for record in records:
        point = {}
        for idx, coord_key in enumerate(coord_keys):
            value = record.get(coord_key)
            point[f"x{idx+1}"] = _to_number(value)

        if not is_instance:
            clase = (
                record.get("clase")
                or record.get("class")
                or record.get("label")
            )
            point["clase"] = clase
        else:
            point["nombre"] = record.get("nombre") or record.get("name") or f"In{len(normalized)+1}"

        normalized.append(point)
    return normalized


def _to_number(value):
    if isinstance(value, (int, float)):
        return value
    if value is None:
        return 0.0
    try:
        return float(str(value).replace(",", "."))
    except Exception:
        return value


_initialize_examples()


def get_examples(category):
    """Retorna una copia profunda de los ejemplos para evitar mutaciones externas."""
    return deepcopy(EXAMPLES.get(category, []))


def get_example(category, key):
    """Obtiene un ejemplo específico por clave."""
    for example in EXAMPLES.get(category, []):
        if example["key"] == key:
            return deepcopy(example)
    return None


def add_example(category, example):
    """Agrega un ejemplo guardado persistente."""
    if "key" not in example or "title" not in example or "data" not in example:
        raise ValueError("El ejemplo debe tener key, title y data.")

    _ensure_category(category)
    EXAMPLES[category].append(example)

    saved = _load_saved_examples()
    saved.setdefault(category, [])
    saved[category].append(example)
    _save_saved_examples(saved)

