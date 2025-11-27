"""
Módulo de utilidades para formatear texto matemático con símbolos Unicode.
Aplica formato consistente en toda la aplicación.
"""


def format_math_text(text):
    """
    Convierte texto matemático a formato Unicode mejorado para mejor visualización.
    
    Reemplazos:
    - sqrt -> √ (raíz cuadrada)
    - ^2, **2 -> ² (superíndice 2)
    - ^3, **3 -> ³ (superíndice 3)
    - Y otros exponentes comunes
    
    Args:
        text: Texto que puede contener fórmulas matemáticas
        
    Returns:
        Texto formateado con símbolos Unicode matemáticos
    """
    if not isinstance(text, str):
        text = str(text)
    
    # Reemplazar sqrt con símbolo Unicode de raíz cuadrada
    text = text.replace('sqrt', '√')
    
    # Reemplazar exponentes con superíndices Unicode
    # Orden importante: primero los negativos, luego los positivos de mayor a menor
    text = text.replace('^-2', '⁻²')
    text = text.replace('**-2', '⁻²')
    text = text.replace('^-1', '⁻¹')
    text = text.replace('**-1', '⁻¹')
    
    # Exponentes positivos
    text = text.replace('^9', '⁹')
    text = text.replace('**9', '⁹')
    text = text.replace('^8', '⁸')
    text = text.replace('**8', '⁸')
    text = text.replace('^7', '⁷')
    text = text.replace('**7', '⁷')
    text = text.replace('^6', '⁶')
    text = text.replace('**6', '⁶')
    text = text.replace('^5', '⁵')
    text = text.replace('**5', '⁵')
    text = text.replace('^4', '⁴')
    text = text.replace('**4', '⁴')
    text = text.replace('^3', '³')
    text = text.replace('**3', '³')
    text = text.replace('^2', '²')
    text = text.replace('**2', '²')
    text = text.replace('^1', '¹')
    text = text.replace('**1', '¹')
    text = text.replace('^0', '⁰')
    text = text.replace('**0', '⁰')
    
    return text


def format_formula(formula_str):
    """
    Formatea una fórmula matemática completa.
    Útil para fórmulas que se muestran en secciones específicas.
    
    Args:
        formula_str: String con la fórmula matemática
        
    Returns:
        Fórmula formateada con símbolos Unicode
    """
    return format_math_text(formula_str)

