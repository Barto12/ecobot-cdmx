"""
API REST de EcoBot CDMX con Flask (Proyecto final).

Expone los servicios de inferencia y el agente. Todas las respuestas son JSON y llevan
X-Request-ID y X-Latencia-ms; los errores siguen el formato {"error": {"codigo", "mensaje", "request_id"}}.

    GET  /api/salud                  estado del servicio y de los modelos
    POST /api/chat                   turno completo del agente (texto y/o imagen) + traza
    POST /api/nlp/intencion          solo el clasificador de intenciones (+ etapas de preprocesamiento)
    POST /api/vision/clasificar      solo la CNN (material, top-3, categoría NADF-024)
    POST /api/sesion/reiniciar       borra el contexto de una sesión
    GET  /api/metricas               monitoreo: peticiones, errores, latencias, intenciones, categorías

Las imágenes se aceptan como multipart/form-data (campo «imagen») o como base64 en JSON
(«imagen_base64»). Se procesan en memoria y no se guardan.

Ejecución:  python api.py   (puerto 5000; variables ECOBOT_PUERTO y ECOBOT_HOST)
"""

from __future__ import annotations

import base64
import binascii
import logging
import os
import threading
import time
import uuid
from collections import Counter, deque

from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException

from agente import MAX_CARACTERES, AgenteEcoBot
from clasificador_texto import etapas
from materiales import NOMBRE_ES
from vision import ImagenInvalida, abrir_imagen

VERSION = "3.0.0"
MAX_MB = 8
SESION_TTL_S = 60 * 60          # una hora sin actividad
MAX_SESIONES = 500

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("ecobot.api")


class ErrorAPI(Exception):
    def __init__(self, codigo: int, mensaje: str):
        super().__init__(mensaje)
        self.codigo, self.mensaje = codigo, mensaje


# --------------------------------------------------------------------------- #
# Monitoreo
# --------------------------------------------------------------------------- #
class Metricas:
    def __init__(self):
        self.lock = threading.Lock()
        self.inicio = time.time()
        self.peticiones = Counter()
        self.errores = Counter()
        self.latencias = {}
        self.intenciones = Counter()
        self.categorias = Counter()
        self.capas = Counter()
        self.acciones = Counter()
        self.con_imagen = 0
        self.ultimos_errores = deque(maxlen=20)

    def registrar(self, ruta: str, estado: int, ms: float):
        with self.lock:
            self.peticiones[ruta] += 1
            self.latencias.setdefault(ruta, deque(maxlen=1000)).append(ms)
            if estado >= 400:
                self.errores[f"{ruta} {estado}"] += 1

    def registrar_turno(self, r: dict, con_imagen: bool):
        with self.lock:
            self.intenciones[r["intencion"]] += 1
            self.capas[r["capa"]] += 1
            self.acciones[r["accion"]] += 1
            if r["categoria"]:
                self.categorias[r["categoria"]] += 1
            self.con_imagen += int(con_imagen)

    def error(self, rid: str, ruta: str, estado: int, mensaje: str):
        with self.lock:
            self.ultimos_errores.append({"request_id": rid, "ruta": ruta, "estado": estado, "mensaje": mensaje,
                                         "hora": time.strftime("%Y-%m-%d %H:%M:%S")})

    def resumen(self, sesiones: int) -> dict:
        def pct(xs, q):
            xs = sorted(xs)
            return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1) if xs else None
        with self.lock:
            total = sum(self.peticiones.values())
            errores = sum(self.errores.values())
            return {
                "version": VERSION, "activo_desde_s": round(time.time() - self.inicio),
                "sesiones_activas": sesiones, "peticiones_totales": total, "errores_totales": errores,
                "tasa_error": round(errores / total, 4) if total else 0.0,
                "peticiones_por_ruta": dict(self.peticiones), "errores_por_ruta": dict(self.errores),
                "latencia_ms": {r: {"p50": pct(v, .5), "p95": pct(v, .95), "n": len(v)} for r, v in self.latencias.items()},
                "turnos_con_imagen": self.con_imagen, "intenciones": dict(self.intenciones),
                "categorias": dict(self.categorias), "capas_del_agente": dict(self.capas),
                "acciones_del_agente": dict(self.acciones), "ultimos_errores": list(self.ultimos_errores),
            }


# --------------------------------------------------------------------------- #
# Sesiones: cada usuario tiene su propio agente (contexto), los modelos se comparten
# --------------------------------------------------------------------------- #
class Sesiones:
    def __init__(self):
        self.lock = threading.Lock()
        self.datos: dict[str, tuple[AgenteEcoBot, threading.Lock, float]] = {}

    def obtener(self, sid: str | None) -> tuple[str, AgenteEcoBot, threading.Lock]:
        with self.lock:
            self._limpiar()
            if not sid or sid not in self.datos:
                sid = sid if sid and len(sid) <= 64 else uuid.uuid4().hex
                self.datos[sid] = (AgenteEcoBot(), threading.Lock(), time.time())
            agente, candado, _ = self.datos[sid]
            self.datos[sid] = (agente, candado, time.time())
            return sid, agente, candado

    def reiniciar(self, sid: str) -> bool:
        with self.lock:
            return self.datos.pop(sid, None) is not None

    def _limpiar(self):
        ahora = time.time()
        for s in [s for s, (_, _, t) in self.datos.items() if ahora - t > SESION_TTL_S]:
            del self.datos[s]
        while len(self.datos) >= MAX_SESIONES:
            del self.datos[min(self.datos, key=lambda s: self.datos[s][2])]

    def __len__(self):
        return len(self.datos)


# --------------------------------------------------------------------------- #
# Entradas
# --------------------------------------------------------------------------- #
def leer_entrada() -> tuple[dict, bytes | None]:
    """Devuelve (campos, bytes de imagen) desde JSON o multipart."""
    if request.files or request.form:
        campos = request.form.to_dict()
        archivo = request.files.get("imagen")
        datos = archivo.read() if archivo and archivo.filename else None
    elif request.is_json or request.data:
        campos = request.get_json(silent=True)
        if not isinstance(campos, dict):
            raise ErrorAPI(400, "El cuerpo debe ser un objeto JSON válido.")
        datos = None
        if campos.get("imagen_base64"):
            b64 = str(campos["imagen_base64"])
            b64 = b64.split(",", 1)[1] if b64.startswith("data:") else b64
            try:
                datos = base64.b64decode(b64, validate=True)
            except (binascii.Error, ValueError):
                raise ErrorAPI(400, "imagen_base64 no es base64 válido.")
    else:
        campos, datos = {}, None
    texto = campos.get("texto", "")
    if not isinstance(texto, str):
        raise ErrorAPI(400, "El campo «texto» debe ser una cadena.")
    if len(texto) > MAX_CARACTERES:
        raise ErrorAPI(400, f"El texto supera {MAX_CARACTERES} caracteres.")
    if datos is not None and len(datos) == 0:
        datos = None
    return campos, datos


def validar_imagen(datos: bytes):
    try:
        return abrir_imagen(datos)
    except ImagenInvalida as e:
        raise ErrorAPI(400, str(e))


# --------------------------------------------------------------------------- #
# Aplicación
# --------------------------------------------------------------------------- #
def crear_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
    app.json.ensure_ascii = False
    app.json.sort_keys = False
    metricas, sesiones = Metricas(), Sesiones()
    modelo_base = AgenteEcoBot()          # carga los modelos una vez al arrancar (falla rápido si faltan)
    app.extensions["ecobot"] = {"metricas": metricas, "sesiones": sesiones}

    @app.before_request
    def _inicio():
        g.t0 = time.perf_counter()
        g.rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]

    @app.after_request
    def _fin(resp):
        ms = round((time.perf_counter() - g.t0) * 1000, 1)
        ruta = request.url_rule.rule if request.url_rule else "desconocida"
        metricas.registrar(ruta, resp.status_code, ms)
        resp.headers["X-Request-ID"] = g.rid
        resp.headers["X-Latencia-ms"] = str(ms)
        log.info("rid=%s %s %s -> %s %.1fms", g.rid, request.method, request.path, resp.status_code, ms)
        return resp

    def error_json(codigo: int, mensaje: str):
        ruta = request.url_rule.rule if request.url_rule else request.path
        metricas.error(g.rid, ruta, codigo, mensaje)
        return jsonify({"error": {"codigo": codigo, "mensaje": mensaje, "request_id": g.rid}}), codigo

    @app.errorhandler(ErrorAPI)
    def _error_api(e: ErrorAPI):
        log.warning("rid=%s error %s: %s", g.rid, e.codigo, e.mensaje)
        return error_json(e.codigo, e.mensaje)

    @app.errorhandler(HTTPException)
    def _error_http(e: HTTPException):
        mensajes = {404: "Ruta no encontrada.", 405: "Método no permitido en esta ruta.",
                    413: f"La imagen supera el límite de {MAX_MB} MB."}
        return error_json(e.code, mensajes.get(e.code, e.description))

    @app.errorhandler(Exception)
    def _error_interno(e: Exception):
        log.exception("rid=%s error interno", g.rid)
        return error_json(500, "Ocurrió un error interno; intenta de nuevo. Si persiste, reporta el request_id.")

    # ---------------------------------------------------------------- rutas
    @app.get("/")
    def raiz():
        return jsonify({"servicio": "EcoBot CDMX API", "version": VERSION,
                        "rutas": ["/api/salud", "/api/chat", "/api/nlp/intencion", "/api/vision/clasificar",
                                  "/api/sesion/reiniciar", "/api/metricas"]})

    @app.get("/api/salud")
    def salud():
        return jsonify({"estado": "ok", "version": VERSION,
                        "modelos": {"nlp": f"{modelo_base.nlu.rep} + {modelo_base.nlu.clf}",
                                    "vision": f"{modelo_base.vision.arquitectura} ({type(modelo_base.vision).__name__})",
                                    "umbral_material": modelo_base.umbral_material,
                                    "umbral_contenedor": modelo_base.umbral_categoria},
                        "base_conocimiento": modelo_base.kb["metadatos"]["version"],
                        "sesiones_activas": len(sesiones)})

    @app.post("/api/chat")
    def chat():
        campos, datos = leer_entrada()
        texto = (campos.get("texto") or "").strip()
        if not texto and datos is None:
            raise ErrorAPI(400, "Envía «texto», una imagen o ambos.")
        imagen = validar_imagen(datos) if datos is not None else None
        sid, agente, candado = sesiones.obtener(campos.get("sesion_id"))
        with candado:
            try:
                r = agente.procesar(texto, imagen)
            except ValueError as e:
                raise ErrorAPI(400, str(e))
        metricas.registrar_turno(r, imagen is not None)
        return jsonify({"sesion_id": sid, "request_id": g.rid, **r})

    @app.post("/api/nlp/intencion")
    def nlp():
        campos, _ = leer_entrada()
        texto = (campos.get("texto") or "").strip()
        if not texto:
            raise ErrorAPI(400, "Falta el campo «texto».")
        intencion, conf, top = modelo_base.nlu.predecir(texto)
        residuos = modelo_base.detectar_residuos(__import__("ecobot").preprocesar(texto))
        return jsonify({"texto": texto, "intencion": str(intencion), "confianza": round(conf, 4),
                        "top3": [(str(i), round(p, 4)) for i, p in top],
                        "entidades": [r["id"] for r in residuos], "etapas": etapas(texto)})

    @app.post("/api/vision/clasificar")
    def vision():
        _, datos = leer_entrada()
        if datos is None:
            raise ErrorAPI(400, "Falta la imagen (campo «imagen» o «imagen_base64»).")
        v = modelo_base.vision.analizar(validar_imagen(datos))
        c = modelo_base._cat(v["categoria"])
        return jsonify({"material": v["material"], "material_es": NOMBRE_ES[v["material"]],
                        "confianza": round(v["confianza"], 4),
                        "top3": [(m, NOMBRE_ES[m], round(q, 4)) for m, q in v["top3"]],
                        "categoria": v["categoria"], "categoria_nombre": c["nombre"], "contenedor": c["color"],
                        "confianza_categoria": round(v["confianza_categoria"], 4),
                        "material_seguro": v["confianza"] >= modelo_base.umbral_material,
                        "contenedor_seguro": v["confianza_categoria"] >= modelo_base.umbral_categoria})

    @app.post("/api/sesion/reiniciar")
    def reiniciar():
        campos, _ = leer_entrada()
        sid = campos.get("sesion_id")
        if not sid:
            raise ErrorAPI(400, "Falta «sesion_id».")
        return jsonify({"sesion_id": sid, "reiniciada": sesiones.reiniciar(sid)})

    @app.get("/api/metricas")
    def ver_metricas():
        return jsonify(metricas.resumen(len(sesiones)))

    return app


if __name__ == "__main__":
    crear_app().run(host=os.environ.get("ECOBOT_HOST", "0.0.0.0"), port=int(os.environ.get("ECOBOT_PUERTO", 5000)),
                    threaded=True)
