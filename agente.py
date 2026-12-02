"""
Agente inteligente de EcoBot CDMX (Proyecto final).

Arquitectura HÍBRIDA en capas sobre los componentes de los avances anteriores:

    PERCEPCIÓN      texto  -> [NLP] preprocesamiento NLTK + clasificador de intenciones + entidades
                    imagen -> [Visión] CNN EfficientNet-B0 (ONNX): material, top-3 y prob. por categoría
    CREENCIAS       estado de la sesión: última categoría, foto dudosa pendiente, fallos seguidos
    CAPA REACTIVA   reglas condición -> acción para estímulos que no requieren razonar:
                    saludos, agradecimientos, despedidas, confirmación de una foto dudosa,
                    preguntas informativas fijas (norma, programas, ayuda) y fuera de alcance.
    CAPA            meta: que el usuario sepa en qué contenedor va su residuo y cómo/cuándo entregarlo.
    DELIBERATIVA    1) reúne evidencia sobre el objeto (entidad del texto, foto, contexto) con su confianza;
                    2) la fusiona: si texto y foto coinciden, se refuerzan; si se contradicen, prevalece lo que
                       el usuario nombra y se le advierte de la discrepancia;
                    3) razona sobre el CONTENEDOR y no solo sobre el material: si la CNN duda entre dos
                       materiales que van al mismo contenedor, responde el contenedor;
                    4) si ninguna evidencia alcanza la meta, planea una acción de información
                       (pedir confirmación, una foto o el material).
    ACCIÓN          redacta la respuesta con la base de conocimiento NADF-024 y actualiza las creencias.

Cada turno produce una TRAZA con lo que cada componente recibió y devolvió; la API la expone y la
interfaz la muestra, como evidencia del flujo de coordinación entre chatbot, clasificador visual y agente.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

from clasificador_texto import INTENCION_FUERA, ClasificadorIntenciones, etapas
from ecobot import Contexto, EcoBot, preprocesar, quitar_acentos
from ecobot_multimodal import AFIRMACION, CONTEXTO_COLOR, DEBILES, SOBRE_LA_FOTO, EcoBotMultimodal, TurnoMultimodal
from materiales import A_CATEGORIA, A_RESIDUO, NOMBRE_ES
from vision import cargar_clasificador

MAX_CARACTERES = 500
SOCIALES = {"saludo", "agradecimiento", "despedida"}
INFORMATIVAS = {"normativa", "reciclatron", "mercado_trueque", "ayuda"}
UMBRAL_SOCIAL = 0.5
# La CNN no conoce pilas ni electrónicos (no están en TrashNet): una pila se vería como «metal» y un
# cargador como «plástico». Por seguridad, las respuestas por foto de esos materiales lo advierten.
ADVERTENCIA_ESPECIAL = {"metal", "plastic"}
ADVERTENCIA = (" ⚠️ Si es una pila, batería, foco o aparato electrónico, no va aquí: es de manejo especial "
               "(Reciclatrón o centros de acopio).")
NOMBRE_CAT = {"organico": "orgánicos", "reciclable": "inorgánicos reciclables",
              "no_reciclable": "inorgánicos no reciclables", "manejo_especial": "manejo especial"}


@lru_cache(maxsize=4)
def _modelos(ruta_texto: str, ruta_imagen: str):
    """Los modelos se cargan una sola vez por proceso y los comparten todas las sesiones."""
    return ClasificadorIntenciones.cargar(ruta_texto), cargar_clasificador(ruta_imagen)


@lru_cache(maxsize=4)
def _base(ruta_kb: str, ruta_intenciones: str) -> EcoBot:
    return EcoBot(ruta_kb=ruta_kb, ruta_intenciones=ruta_intenciones)


@dataclass
class Paso:
    componente: str
    accion: str
    detalle: dict
    ms: float = 0.0


@dataclass
class AgenteEcoBot(EcoBotMultimodal):
    traza: list = field(default_factory=list)

    def __post_init__(self) -> None:
        # Base de conocimiento, intenciones y alias preprocesados: se calculan una vez por proceso y se
        # comparten entre sesiones (crear una sesión pasó de ~20 ms a <1 ms).
        base = _base(str(self.ruta_kb), str(self.ruta_intenciones))
        for k in ("kb", "intenciones", "fallback", "patrones", "alias", "contaminantes"):
            setattr(self, k, getattr(base, k))
        self._rotacion = {}
        self.nlu, self.vision = _modelos(self.ruta_texto, self.ruta_imagen)
        self.por_id = {r["id"]: r for r in self.kb["residuos"]}
        self.umbral_material = self.vision.umbral
        self.umbral_categoria = getattr(self.vision, "umbral_categoria", self.vision.umbral)

    # ================================================================== #
    # Percepción
    # ================================================================== #
    def _registrar(self, componente: str, accion: str, detalle: dict, t0: float) -> None:
        self.traza.append(Paso(componente, accion, detalle, round((time.perf_counter() - t0) * 1000, 1)))

    def _percibir_texto(self, texto: str) -> dict:
        t0 = time.perf_counter()
        e = etapas(texto)
        self._registrar("NLP", "preprocesamiento NLTK",
                        {"normalizado": e["normalizado"], "tokens": e["tokens"], "raices": e["raices"]}, t0)
        t0 = time.perf_counter()
        intencion, conf, top = self.nlu.predecir(texto)
        self._registrar("NLP", "clasificador de intenciones (BoW + SVM)",
                        {"intencion": intencion, "confianza": round(conf, 3),
                         "top3": [(i, round(p, 3)) for i, p in top]}, t0)
        t0 = time.perf_counter()
        tokens = preprocesar(texto)
        residuos = self.detectar_residuos(tokens)
        cat_txt = self.detectar_categoria(tokens) if not residuos else None
        color = self._color_mencionado(tokens)
        if color == "no_reciclable" and residuos and not (CONTEXTO_COLOR & set(tokens)):
            color = None     # «naranja» es fruta aquí («cáscaras de naranja»), igual que la regla de «café»
        self._registrar("NLP", "extracción de entidades (n-gramas + distancia de edición)",
                        {"residuos": [r["id"] for r in residuos], "categoria_mencionada": cat_txt,
                         "color_mencionado": color}, t0)
        return {"tokens": tokens, "intencion": intencion, "confianza": conf, "top3": top,
                "residuos": residuos, "categoria_txt": cat_txt, "color": color}

    def _percibir_imagen(self, imagen) -> dict:
        t0 = time.perf_counter()
        if hasattr(self.vision, "analizar"):
            v = self.vision.analizar(imagen)
        else:                                            # modelo PyTorch del Avance 2
            clase, p, top = self.vision.predecir(imagen)
            v = {"material": clase, "confianza": p, "top3": top, "categoria": A_CATEGORIA[clase],
                 "confianza_categoria": sum(q for c, q in top if A_CATEGORIA[c] == A_CATEGORIA[clase]),
                 "por_categoria": {}}
        self._registrar("Visión", "CNN EfficientNet-B0 (ONNX Runtime)",
                        {"material": v["material"], "confianza": round(v["confianza"], 3),
                         "top3": [(c, round(q, 3)) for c, q in v["top3"]],
                         "categoria": v["categoria"], "confianza_categoria": round(v["confianza_categoria"], 3)}, t0)
        return v

    # ================================================================== #
    # Utilidades de respuesta
    # ================================================================== #
    def _categoria_residuo(self, r: dict) -> str:
        return r["categoria"]

    def _cat_de_material(self, clase: str) -> str:
        rid = A_RESIDUO[clase]
        return "no_reciclable" if rid is None else self.por_id[rid]["categoria"]

    def _respuesta_contenedor(self, cat: str, v: dict) -> str:
        """Respuesta cuando la CNN duda del material pero no del contenedor."""
        c = self._cat(cat)
        mismos = [(m, q) for m, q in v["top3"] if A_CATEGORIA[m] == cat][:2]
        dudas = " o ".join(f"{NOMBRE_ES[m]} ({q:.0%})" for m, q in mismos)
        texto = (f"En la foto no distingo bien el material (podría ser {dudas}), pero en cualquier caso va en "
                 f"{c['nombre'].upper()} (contenedor {c['color']}), con {v['confianza_categoria']:.0%} de confianza. "
                 f"Se recoge {c['dias']}. {c['preparacion']}")
        if any(m in ("paper", "cardboard") for m, _ in mismos):
            texto += " Si es papel o cartón, solo se recicla limpio y seco."
        return texto

    def _fusionar(self, residuos: list, v: dict) -> tuple[str, str | None]:
        """Contrasta el residuo que nombra el usuario con lo que ve la CNN."""
        cat_txt = residuos[0]["categoria"]
        cat_img = self._cat_de_material(v["material"]) if v["confianza"] >= self.umbral_material else (
            v["categoria"] if v["confianza_categoria"] >= self.umbral_categoria else None)
        nota, regla = "", None
        if cat_img is None:
            decision = "foto no concluyente: se ignora"
        elif cat_img == cat_txt:
            decision = "texto y foto coinciden en el contenedor"
            if A_RESIDUO.get(v["material"]) == residuos[0]["id"]:
                nota = f"\n(La foto coincide: veo {NOMBRE_ES[v['material']]}.)"
            else:
                nota = (f"\n(En la foto me parece {NOMBRE_ES[v['material']]}, pero de todos modos "
                        f"va en el mismo contenedor.)")
        else:
            decision = "conflicto texto-foto: prevalece lo que nombra el usuario"
            c2 = self._cat(cat_img)
            nota = (f"\nOjo: en la foto me parece {NOMBRE_ES[v['material']]}, que iría en "
                    f"{c2['nombre'].lower()} (contenedor {c2['color']}). Respondí según lo que escribiste; "
                    f"si la foto es la correcta, dímelo.")
            regla = "D7 conflicto texto-foto → prevalece el texto y se advierte"
        self.traza.append(Paso("Agente", "fusiona texto e imagen",
                               {"categoria_texto": cat_txt, "categoria_imagen": cat_img, "decision": decision}))
        return nota, regla

    # ================================================================== #
    # Ciclo del agente
    # ================================================================== #
    def procesar(self, texto: str = "", imagen=None) -> dict:
        """Ejecuta un turno completo y devuelve la respuesta con su traza."""
        t_inicio = time.perf_counter()
        self.traza = []
        texto = (texto or "").strip()
        if len(texto) > MAX_CARACTERES:
            raise ValueError(f"El mensaje supera {MAX_CARACTERES} caracteres.")
        if not texto and imagen is None:
            raise ValueError("Envía un texto, una foto o ambos.")
        ctx = self.contexto

        # ---------------- Percepción ----------------
        if texto:
            pt = self._percibir_texto(texto)
        else:   # foto sin texto = «¿dónde va esto?»
            pt = {"tokens": [], "intencion": "clasificar_residuo", "confianza": 1.0, "top3": [],
                  "residuos": [], "categoria_txt": None, "color": None}
        v = self._percibir_imagen(imagen) if imagen is not None else None
        intencion, conf_t, residuos, tokens = pt["intencion"], pt["confianza"], pt["residuos"], pt["tokens"]
        creencias = {"ultima_categoria": ctx.ultima_categoria, "foto_pendiente": bool(self.candidatos),
                     "fallos_seguidos": ctx.fallos_seguidos}
        self.traza.append(Paso("Agente", "actualiza creencias", creencias))

        respuesta, regla, cat, capa, accion = "", "", None, "deliberativa", "responder"
        t0 = time.perf_counter()

        # ================= CAPA REACTIVA =================
        if self.candidatos and imagen is None and not residuos and AFIRMACION.match(quitar_acentos(texto.lower())):
            clase = self.candidatos[0][0]
            texto_kb, cat = self._respuesta_material(clase, tokens)
            respuesta = f"Perfecto, lo tomo como {NOMBRE_ES[clase]}. {texto_kb}"
            regla, intencion, capa = "R1 confirmación de foto dudosa", "clasificar_residuo", "reactiva"
            v = {"material": clase, "confianza": self.candidatos[0][1]}
            self.candidatos = []
        elif (imagen is None and not residuos and intencion in SOCIALES and conf_t >= UMBRAL_SOCIAL):
            respuesta = self._rotar(self.intenciones[intencion]["respuestas"], intencion)
            regla, capa = f"R2 estímulo social → respuesta fija ({intencion})", "reactiva"
        elif intencion in INFORMATIVAS - {"ayuda"} or (intencion == "ayuda" and not residuos and imagen is None):
            if intencion in ("reciclatron", "mercado_trueque"):
                respuesta = self.respuesta_programa(intencion)
            else:
                respuesta = self._rotar(self.intenciones[intencion]["respuestas"], intencion)
            regla, capa = f"R3 pregunta informativa → base de conocimiento ({intencion})", "reactiva"

        # ================= CAPA DELIBERATIVA =================
        # Caso A: hay foto y el texto no nombra otro residuo -> la foto es la evidencia principal
        elif v is not None and not residuos and (intencion in DEBILES or intencion in SOBRE_LA_FOTO):
            seguro_material = v["confianza"] >= self.umbral_material
            seguro_contenedor = v["confianza_categoria"] >= self.umbral_categoria
            self.traza.append(Paso("Agente", "evalúa evidencia visual",
                                   {"material_seguro": seguro_material, "contenedor_seguro": seguro_contenedor,
                                    "umbral_material": self.umbral_material,
                                    "umbral_contenedor": self.umbral_categoria}))
            if not (seguro_material or seguro_contenedor):
                alternativas = ", ".join(f"{NOMBRE_ES[c]} ({q:.0%})" for c, q in v["top3"][1:3])
                respuesta = (f"En la foto creo ver {NOMBRE_ES[v['material']]} ({v['confianza']:.0%} de confianza), "
                             f"pero no estoy seguro; también podría ser {alternativas}. ¿Me confirmas qué material es? "
                             f"Responde «sí» o escribe el material.")
                regla, accion, intencion = "D1 evidencia insuficiente → pedir confirmación", "pedir_confirmacion", "clasificar_residuo"
                self.candidatos = v["top3"]
            else:
                cat = self._cat_de_material(v["material"]) if seguro_material else v["categoria"]
                prefijo = (f"En la foto veo {NOMBRE_ES[v['material']]} ({v['confianza']:.0%})." if seguro_material
                           else f"No distingo bien el material, pero va en el contenedor de {NOMBRE_ES_CAT(cat)} "
                                f"({v['confianza_categoria']:.0%}).")
                if intencion == "dias_recoleccion":
                    respuesta, regla = f"{prefijo} {self.respuesta_dias(cat)}", "D2 días sobre el objeto de la foto"
                elif intencion == "preparacion":
                    respuesta, regla = f"{prefijo} {self._cat(cat)['preparacion']}", "D2 preparación sobre el objeto de la foto"
                elif intencion == "colores":
                    respuesta = f"{prefijo} Va en el contenedor {self._cat(cat)['color'].upper()}."
                    regla = "D2 color sobre el objeto de la foto"
                elif seguro_material:
                    texto_kb, cat = self._respuesta_material(v["material"], tokens)
                    respuesta = f"En la foto veo {NOMBRE_ES[v['material']]} ({v['confianza']:.0%} de confianza). {texto_kb}"
                    if v["material"] in ADVERTENCIA_ESPECIAL:
                        respuesta += ADVERTENCIA
                    regla, intencion = "D3 material seguro → contenedor", "clasificar_residuo"
                else:
                    respuesta = self._respuesta_contenedor(cat, v)
                    if any(m in ADVERTENCIA_ESPECIAL for m, _ in v["top3"][:2]):
                        respuesta += ADVERTENCIA
                    regla, intencion = "D4 material dudoso pero contenedor seguro → contenedor", "clasificar_residuo"
                self.candidatos = []

        # Caso B: pregunta inversa por color («¿qué va en el bote naranja?»)
        elif pt["color"] and intencion in DEBILES | {"colores"} and v is None:
            cat = pt["color"]
            c = self._cat(cat)
            respuesta = (f"El contenedor {c['color'].upper()} es para {c['nombre'].lower()}: {c['descripcion']}. "
                         f"Recolección: {c['dias']}.")
            regla, intencion = "D5 color → categoría (índice inverso)", "colores"

        # Caso C: el texto nombra residuos -> evidencia principal; la foto, si hay, se contrasta
        elif residuos and (intencion in DEBILES or intencion in SOCIALES):
            partes = []
            for r in residuos:
                t, cat = self.respuesta_residuo(r, tokens)
                partes.append(t)
            respuesta, regla, intencion = "\n".join(partes), "D6 residuo nombrado → base de conocimiento", "clasificar_residuo"
            if v is not None:
                nota, regla_f = self._fusionar(residuos, v)
                respuesta += nota
                regla = regla_f or regla
            self.candidatos = []

        elif intencion == "clasificar_residuo":
            respuesta = ("No tengo ese residuo en mi base o no lo reconocí. ¿Me mandas una foto o me dices "
                         "de qué material es (plástico, vidrio, papel, cartón, metal…)?")
            regla, accion = "D8 meta sin evidencia → pedir foto o material", "pedir_informacion"

        elif intencion == "dias_recoleccion":
            cat = residuos[0]["categoria"] if residuos else (pt["categoria_txt"] or ctx.ultima_categoria)
            fuente = "residuo" if residuos else ("texto" if pt["categoria_txt"] else ("contexto" if cat else "ninguna"))
            respuesta, regla = self.respuesta_dias(cat), f"D9 días (categoría tomada de: {fuente})"
            if residuos and v is not None:
                nota, regla_f = self._fusionar(residuos, v)
                respuesta, regla = respuesta + nota, regla_f or regla
        elif intencion == "preparacion":
            cat = residuos[0]["categoria"] if residuos else (pt["categoria_txt"] or ctx.ultima_categoria)
            base = self.intenciones["preparacion"]["respuestas"][0]
            respuesta = base + (f"\nPara {self._cat(cat)['nombre'].lower()}: {self._cat(cat)['preparacion']}" if cat else "")
            regla = "D10 preparación"
            if residuos and v is not None:
                nota, regla_f = self._fusionar(residuos, v)
                respuesta, regla = respuesta + nota, regla_f or regla
        elif intencion == "info_categoria" and (pt["categoria_txt"] or ctx.ultima_categoria):
            cat = pt["categoria_txt"] or ctx.ultima_categoria
            respuesta, regla = self.respuesta_categoria(cat), "D11 descripción de categoría"
        elif intencion == "colores" and (pt["categoria_txt"] or ctx.ultima_categoria):
            cat = pt["categoria_txt"] or ctx.ultima_categoria
            c = self._cat(cat)
            respuesta, regla = f"El contenedor de {c['nombre'].lower()} es {c['color'].upper()}.", "D12 color de categoría"
        elif intencion in self.intenciones and self.intenciones[intencion]["respuestas"]:
            respuesta = self._rotar(self.intenciones[intencion]["respuestas"], intencion)
            regla, capa = f"R4 respuesta de la intención ({intencion})", "reactiva"
        else:
            intencion, capa, accion = INTENCION_FUERA, "reactiva", "fallback"
            ctx.fallos_seguidos += 1
            if ctx.fallos_seguidos >= 2:
                respuesta, regla = self.intenciones["ayuda"]["respuestas"][0], "R5 fuera de alcance repetido → menú de ayuda"
            else:
                respuesta, regla = self._rotar(self.fallback, "fallback"), "R5 fuera de alcance → reformular"

        # ---------------- Acción: actualizar creencias ----------------
        if intencion != INTENCION_FUERA:
            ctx.fallos_seguidos = 0
        if cat:
            ctx.ultima_categoria = cat
        self._registrar("Agente", f"capa {capa}: {regla}", {"accion": accion, "categoria": cat}, t0)

        resultado = {
            "respuesta": respuesta, "intencion": intencion, "confianza_texto": round(conf_t, 3),
            "top3_texto": [(i, round(p, 3)) for i, p in pt["top3"]],
            "entidades": [r["id"] for r in residuos],
            "material": v["material"] if v else None,
            "confianza_material": round(v["confianza"], 3) if v else None,
            "top3_material": [(c, round(q, 3)) for c, q in v.get("top3", [])] if v else [],
            "confianza_contenedor": round(v["confianza_categoria"], 3) if v and "confianza_categoria" in v else None,
            "categoria": cat, "contenedor": self._cat(cat)["color"] if cat else None,
            "capa": capa, "regla": regla, "accion": accion,
            "traza": [p.__dict__ for p in self.traza],
            "latencia_ms": round((time.perf_counter() - t_inicio) * 1000, 1),
        }
        # Compatibilidad con la evaluación del Avance 2 (evaluar_integracion.py)
        self.turnos.append(TurnoMultimodal(texto, None if imagen is None else str(imagen)[:80], intencion,
                                           round(conf_t, 3), resultado["entidades"], resultado["material"],
                                           resultado["confianza_material"], cat, regla, respuesta))
        return resultado

    def responder(self, texto: str = "", imagen=None) -> str:
        return self.procesar(texto, imagen)["respuesta"]

    def reiniciar(self) -> None:
        self.contexto, self.candidatos, self.traza = Contexto(), [], []


def NOMBRE_ES_CAT(cat: str) -> str:
    return NOMBRE_CAT.get(cat, cat)


def conversar() -> None:
    """Modo consola: escribe texto; para una foto:  foto:/ruta/imagen.jpg  [texto]."""
    agente = AgenteEcoBot()
    print("EcoBot CDMX (agente) — «foto:ruta.jpg ¿dónde va?» para enviar imagen, «salir» para terminar.\n")
    while True:
        entrada = input("Tú: ").strip()
        if entrada.lower() in ("salir", "exit"):
            break
        imagen = None
        if entrada.startswith("foto:"):
            partes = entrada[5:].split(maxsplit=1)
            imagen, entrada = partes[0], (partes[1] if len(partes) > 1 else "")
        r = agente.procesar(entrada, imagen)
        print(f"EcoBot [{r['capa']} · {r['regla']}]:", r["respuesta"], "\n")


if __name__ == "__main__":
    conversar()
