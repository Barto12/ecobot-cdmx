"""
Materiales que reconoce el clasificador visual y su traducción a la base de conocimiento.

Módulo sin dependencias pesadas: lo comparten el entrenamiento (PyTorch) y el despliegue (ONNX Runtime).
"""

CLASES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NOMBRE_ES = {"cardboard": "cartón", "glass": "vidrio", "metal": "metal", "paper": "papel",
             "plastic": "plástico", "trash": "basura no reciclable"}
# Material -> id de residuo en base_conocimiento.json (None = categoría genérica)
A_RESIDUO = {"cardboard": "cartón", "glass": "vidrio", "metal": "latas y metales", "paper": "papel",
             "plastic": "envases de plástico rígido", "trash": None}
# Material -> categoría NADF-024 (se usa para razonar sobre el contenedor, no sobre el material)
A_CATEGORIA = {"cardboard": "reciclable", "glass": "reciclable", "metal": "reciclable", "paper": "reciclable",
               "plastic": "reciclable", "trash": "no_reciclable"}
