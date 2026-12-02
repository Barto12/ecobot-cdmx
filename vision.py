"""
Servicio de visión de EcoBot CDMX para despliegue (Proyecto final).

Corre la CNN exportada a ONNX con ONNX Runtime en CPU: no necesita PyTorch, lo que reduce
la instalación en Streamlit Community Cloud de ~2 GB a ~20 MB y la latencia por imagen a la mitad.
El preprocesamiento reproduce exactamente el de entrenamiento (torchvision):
Resize(256) del lado corto con interpolación bilineal de PIL -> CenterCrop(224) -> normalización ImageNet.

Además de la clase, devuelve la probabilidad agregada por CATEGORÍA de la NADF-024, que es lo que
el agente usa para decidir el contenedor aunque dude entre dos materiales del mismo contenedor.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from materiales import A_CATEGORIA, CLASES

MAX_PIXELES = 40_000_000          # protege contra imágenes descomunales (bombas de descompresión)


class ImagenInvalida(ValueError):
    """La entrada no es una imagen legible."""


def abrir_imagen(origen) -> Image.Image:
    """Acepta ruta, bytes, archivo o PIL.Image; corrige la orientación EXIF de las fotos de celular."""
    try:
        if isinstance(origen, Image.Image):
            img = origen
        elif isinstance(origen, (bytes, bytearray)):
            img = Image.open(io.BytesIO(origen))
        else:
            img = Image.open(origen)
        if img.width * img.height > MAX_PIXELES:
            raise ImagenInvalida("La imagen es demasiado grande.")
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ImagenInvalida("No pude leer la imagen; envía un JPG, PNG o WEBP.") from e


def preprocesar(img: Image.Image, tam: int = 224, lado: int = 256, media=(0.485, 0.456, 0.406),
                desv=(0.229, 0.224, 0.225)) -> np.ndarray:
    w, h = img.size
    if w <= h:
        nw, nh = lado, int(lado * h / w)
    else:
        nw, nh = int(lado * w / h), lado
    img = img.resize((nw, nh), Image.BILINEAR)
    top, left = int(round((nh - tam) / 2.0)), int(round((nw - tam) / 2.0))
    img = img.crop((left, top, left + tam, top + tam))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.array(media, dtype=np.float32)) / np.array(desv, dtype=np.float32)
    return x.transpose(2, 0, 1)[None]


class ClasificadorONNX:
    """Misma interfaz que ClasificadorResiduos (PyTorch) del Avance 2."""

    def __init__(self, ruta_modelo: str | Path):
        import onnxruntime as ort
        ruta_modelo = Path(ruta_modelo)
        meta = json.loads(ruta_modelo.with_suffix(".json").read_text(encoding="utf-8"))
        self.arquitectura, self.clases, self.umbral = meta["arquitectura"], meta["clases"], meta["umbral"]
        self.umbral_categoria = meta.get("umbral_categoria", self.umbral)
        self.meta = meta
        opciones = ort.SessionOptions()
        opciones.intra_op_num_threads = 2
        self.sesion = ort.InferenceSession(str(ruta_modelo), opciones, providers=["CPUExecutionProvider"])
        self.entrada = self.sesion.get_inputs()[0].name

    def probabilidades(self, imagen) -> np.ndarray:
        x = preprocesar(abrir_imagen(imagen), self.meta["tam_entrada"], media=self.meta["media"], desv=self.meta["desv"])
        z = self.sesion.run(None, {self.entrada: x})[0][0]
        e = np.exp(z - z.max())
        return e / e.sum()

    def predecir(self, imagen) -> tuple[str, float, list[tuple[str, float]]]:
        """Devuelve (clase, probabilidad, top-3), igual que en el Avance 2."""
        p = self.probabilidades(imagen)
        orden = np.argsort(p)[::-1]
        top = [(self.clases[i], float(p[i])) for i in orden[:3]]
        return top[0][0], top[0][1], top

    def analizar(self, imagen) -> dict:
        """Salida completa para el agente: material, top-3 y probabilidad por categoría NADF-024."""
        p = self.probabilidades(imagen)
        orden = np.argsort(p)[::-1]
        por_cat: dict[str, float] = {}
        for c, q in zip(self.clases, p):
            por_cat[A_CATEGORIA[c]] = por_cat.get(A_CATEGORIA[c], 0.0) + float(q)
        cat = max(por_cat, key=por_cat.get)
        return {"material": self.clases[orden[0]], "confianza": float(p[orden[0]]),
                "top3": [(self.clases[i], float(p[i])) for i in orden[:3]],
                "categoria": cat, "confianza_categoria": por_cat[cat],
                "por_categoria": {k: round(v, 4) for k, v in por_cat.items()}}


def cargar_clasificador(ruta: str | Path):
    """ONNX si la ruta es .onnx (despliegue); el modelo PyTorch del Avance 2 en otro caso."""
    if str(ruta).endswith(".onnx"):
        return ClasificadorONNX(ruta)
    from clasificador_imagen import ClasificadorResiduos   # importa PyTorch solo si hace falta
    return ClasificadorResiduos(ruta)


assert CLASES == ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
