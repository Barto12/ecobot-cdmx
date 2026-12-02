"""
Interfaz web de EcoBot CDMX con Streamlit (Proyecto final).

La interfaz no carga modelos: todo pasa por la API REST de Flask.
  * Si se define ECOBOT_API_URL (variable de entorno o secreto de Streamlit), usa esa API remota
    (por ejemplo, la API corriendo en Google Colab expuesta con Cloudflare Tunnel).
  * Si no, arranca la API de Flask en un hilo dentro del mismo contenedor (127.0.0.1:5000) y la
    consume por HTTP. Así funciona en Streamlit Community Cloud con una sola URL pública.

Ejecución local:  streamlit run app.py
"""

from __future__ import annotations

import os
import threading
import time
import uuid

import requests
import streamlit as st

st.set_page_config(page_title="EcoBot CDMX", page_icon="♻️", layout="wide")

PUERTO_LOCAL = int(os.environ.get("ECOBOT_PUERTO", 5000))
TIEMPO_ESPERA = 30
COLORES = {"verde": "#2e7d32", "gris": "#757575", "naranja": "#ef6c00", "café": "#6d4c41"}
NOMBRE_CAT = {"organico": "Orgánicos", "reciclable": "Inorgánicos reciclables",
              "no_reciclable": "Inorgánicos no reciclables", "manejo_especial": "Manejo especial"}
EJEMPLOS = ["¿Dónde tiro las pilas?", "¿Qué día pasan por los orgánicos?", "¿Qué va en el bote naranja?",
            "¿El Reciclatrón recibe celulares?", "Tengo una caja de pizza con grasa"]


def _secreto(nombre: str) -> str | None:
    try:
        return st.secrets.get(nombre)
    except Exception:          # no hay secrets.toml
        return None


@st.cache_resource(show_spinner="Iniciando los modelos de EcoBot…")
def iniciar_api() -> tuple[str, str]:
    """Devuelve (url_base, modo). Arranca la API embebida solo una vez por proceso."""
    remota = os.environ.get("ECOBOT_API_URL") or _secreto("ECOBOT_API_URL")
    if remota:
        return remota.rstrip("/"), "remota"
    url = f"http://127.0.0.1:{PUERTO_LOCAL}"
    try:
        if requests.get(f"{url}/api/salud", timeout=2).ok:
            return url, "embebida"
    except requests.RequestException:
        pass
    from werkzeug.serving import make_server
    from api import crear_app
    servidor = make_server("127.0.0.1", PUERTO_LOCAL, crear_app(), threaded=True)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    for _ in range(60):
        try:
            if requests.get(f"{url}/api/salud", timeout=2).ok:
                break
        except requests.RequestException:
            time.sleep(0.5)
    return url, "embebida"


def llamar(metodo: str, ruta: str, **kw) -> tuple[dict | None, str | None]:
    """Llama a la API y traduce cualquier falla a un mensaje para el usuario."""
    try:
        r = requests.request(metodo, f"{API}{ruta}", timeout=TIEMPO_ESPERA, **kw)
    except requests.Timeout:
        return None, "La API tardó demasiado en responder. Intenta de nuevo en unos segundos."
    except requests.ConnectionError:
        return None, "No pude conectarme con la API de EcoBot. Revisa que el servicio esté activo."
    try:
        datos = r.json()
    except ValueError:
        return None, f"La API respondió algo inesperado (HTTP {r.status_code})."
    if not r.ok:
        e = datos.get("error", {})
        return None, f"{e.get('mensaje', 'Error de la API')} (código {r.status_code}, id {e.get('request_id', '-')})"
    return datos, None


def insignia(texto: str, color: str) -> str:
    return (f"<span style='background:{color};color:white;padding:2px 10px;border-radius:12px;"
            f"font-size:0.8rem;margin-right:6px'>{texto}</span>")


def mostrar_detalle(r: dict) -> None:
    chips = []
    if r.get("categoria"):
        chips.append(insignia(f"Contenedor {r['contenedor']} · {NOMBRE_CAT[r['categoria']]}",
                              COLORES.get(r["contenedor"], "#455a64")))
    nlu = r["top3_texto"][0][0] if r.get("top3_texto") else r["intencion"]
    etiqueta = f"NLU: {nlu} ({r['confianza_texto']:.0%})" + (f" → agente: {r['intencion']}" if nlu != r["intencion"] else "")
    chips.append(insignia(etiqueta, "#37474f"))
    if r.get("material"):
        chips.append(insignia(f"Foto: {r['material']} ({r['confianza_material']:.0%})", "#00695c"))
    chips.append(insignia(f"Capa {r['capa']}", "#5e35b1"))
    st.markdown("".join(chips), unsafe_allow_html=True)
    with st.expander("¿Cómo lo decidió el agente?"):
        st.caption(f"Regla aplicada: **{r['regla']}** · acción: {r['accion']} · {r['latencia_ms']} ms")
        st.dataframe([{"componente": p["componente"], "acción": p["accion"], "ms": p["ms"],
                       "salida": str(p["detalle"])} for p in r["traza"]], hide_index=True, use_container_width=True)


API, MODO = iniciar_api()
if "sesion" not in st.session_state:
    st.session_state.sesion = uuid.uuid4().hex
    st.session_state.mensajes = []

# --------------------------------------------------------------------------- barra lateral
with st.sidebar:
    st.title("♻️ EcoBot CDMX")
    st.caption("Asistente para separar residuos según la norma NADF-024-AMBT-2013.")
    salud, err = llamar("GET", "/api/salud")
    if salud:
        st.success(f"API activa ({MODO}) · v{salud['version']}")
        st.caption(f"NLP: {salud['modelos']['nlp']} · Visión: {salud['modelos']['vision']} · "
                   f"Base de conocimiento v{salud['base_conocimiento']}")
    else:
        st.error(err)
    if st.button("🔄 Nueva conversación", use_container_width=True):
        llamar("POST", "/api/sesion/reiniciar", json={"sesion_id": st.session_state.sesion})
        st.session_state.sesion, st.session_state.mensajes = uuid.uuid4().hex, []
        st.rerun()
    st.markdown("**Prueba con:**")
    for e in EJEMPLOS:
        if st.button(e, use_container_width=True):
            st.session_state.pendiente = e
    st.divider()
    st.caption("🔒 Las fotos se procesan en memoria y no se guardan. Las respuestas son orientativas: los días "
               "de recolección pueden variar por alcaldía; confirma con el servicio de limpia de tu colonia.")

tab_chat, tab_foto, tab_monitor, tab_acerca = st.tabs(["💬 Chat", "📷 Analizar foto", "📈 Monitoreo", "ℹ️ Acerca de"])

# --------------------------------------------------------------------------- chat
with tab_chat:
    st.subheader("Pregúntame dónde va un residuo o mándame una foto")
    for m in st.session_state.mensajes:
        with st.chat_message(m["rol"], avatar="🧑" if m["rol"] == "user" else "♻️"):
            if m.get("imagen") is not None:
                st.image(m["imagen"], width=220)
            if m.get("texto"):
                st.markdown(m["texto"].replace("\n", "  \n"))
            if m.get("error"):
                st.error(m["error"])
            if m.get("detalle"):
                mostrar_detalle(m["detalle"])

    entrada = st.chat_input("Escribe tu pregunta y, si quieres, adjunta una foto…", accept_file=True,
                            file_type=["jpg", "jpeg", "png", "webp"])
    texto, archivo = "", None
    if entrada:
        texto, archivo = entrada.text or "", (entrada.files[0] if entrada.files else None)
    elif st.session_state.get("pendiente"):
        texto = st.session_state.pop("pendiente")

    if texto or archivo:
        bytes_img = archivo.getvalue() if archivo else None
        st.session_state.mensajes.append({"rol": "user", "texto": texto, "imagen": bytes_img})
        with st.spinner("EcoBot está pensando…"):
            datos = {"texto": texto, "sesion_id": st.session_state.sesion}
            if archivo:
                r, err = llamar("POST", "/api/chat", data=datos,
                                files={"imagen": (archivo.name, bytes_img, archivo.type)})
            else:
                r, err = llamar("POST", "/api/chat", json=datos)
        if r:
            st.session_state.mensajes.append({"rol": "assistant", "texto": r["respuesta"], "detalle": r})
        else:
            st.session_state.mensajes.append({"rol": "assistant", "error": err})
        st.rerun()

# --------------------------------------------------------------------------- foto
with tab_foto:
    st.subheader("Clasificador visual")
    st.caption("La CNN (EfficientNet-B0 con transferencia de aprendizaje, TrashNet) reconoce 6 materiales; "
               "el contenedor sale de la base de conocimiento NADF-024.")
    c1, c2 = st.columns([1, 1])
    with c1:
        foto = st.file_uploader("Sube una foto del residuo", type=["jpg", "jpeg", "png", "webp"])
        if st.toggle("Usar la cámara"):
            foto = st.camera_input("Toma la foto") or foto
    with c2:
        if foto:
            st.image(foto, width=260)
            v, err = llamar("POST", "/api/vision/clasificar", files={"imagen": (foto.name, foto.getvalue(), foto.type)})
            if err:
                st.error(err)
            else:
                st.markdown(insignia(f"Contenedor {v['contenedor']} · {v['categoria_nombre']}",
                                     COLORES.get(v["contenedor"], "#455a64")), unsafe_allow_html=True)
                st.metric("Material más probable", v["material_es"], f"{v['confianza']:.0%} de confianza")
                st.bar_chart({m_es: q for _, m_es, q in v["top3"]}, horizontal=True, height=180)
                if not v["material_seguro"] and v["contenedor_seguro"]:
                    st.info("No estoy seguro del material, pero sí del contenedor.")
                elif not v["contenedor_seguro"]:
                    st.warning("Confianza baja: en el chat te pediría confirmar el material.")

# --------------------------------------------------------------------------- monitoreo
with tab_monitor:
    st.subheader("Monitoreo del servicio")
    m, err = llamar("GET", "/api/metricas")
    if err:
        st.error(err)
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Peticiones", m["peticiones_totales"])
        k2.metric("Tasa de error", f"{m['tasa_error']:.1%}")
        k3.metric("Sesiones activas", m["sesiones_activas"])
        lat = m["latencia_ms"].get("/api/chat", {})
        k4.metric("Latencia /api/chat p95", f"{lat.get('p95') or 0} ms")
        a, b = st.columns(2)
        with a:
            st.markdown("**Intenciones atendidas**")
            if m["intenciones"]:
                st.bar_chart(m["intenciones"], horizontal=True)
            st.markdown("**Capa del agente que resolvió cada turno**")
            if m["capas_del_agente"]:
                st.bar_chart(m["capas_del_agente"], horizontal=True, height=160)
        with b:
            st.markdown("**Latencia por ruta (ms)**")
            st.dataframe([{"ruta": r, **v} for r, v in m["latencia_ms"].items()], hide_index=True)
            st.markdown("**Últimos errores**")
            st.dataframe(m["ultimos_errores"] or [{"mensaje": "sin errores"}], hide_index=True)
        st.caption(f"API {MODO}: {API}")

# --------------------------------------------------------------------------- acerca de
with tab_acerca:
    st.subheader("Cómo funciona")
    st.markdown(
        "1. **Chatbot NLP**: preprocesamiento NLTK (normalización, tokenización, stopwords, stemming) y un "
        "clasificador de intenciones Bag of Words + SVM lineal (13 intenciones); extracción de residuos por n-gramas.\n"
        "2. **Clasificador visual**: EfficientNet-B0 preentrenada en ImageNet con cabeza lineal entrenada en "
        "TrashNet (6 materiales), servida con ONNX Runtime.\n"
        "3. **Agente híbrido**: una capa reactiva responde estímulos simples; una capa deliberativa fusiona texto "
        "y foto, razona sobre el contenedor y decide si responder, advertir un conflicto o pedir confirmación.\n"
        "4. **API REST (Flask)** con manejo de errores y métricas; esta interfaz solo la consume.")
    st.markdown("**Limitaciones**: el modelo visual se entrenó con fotos de un objeto sobre fondo blanco; con "
                "fondos saturados o varios objetos la confianza baja y el agente pide confirmación. No reconoce "
                "orgánicos ni residuos de manejo especial por foto: esos se identifican por texto.")
    st.caption("Proyecto final · MBIA2602 Desarrollo de Aplicaciones con IA · Universidad Tecmilenio · "
               "Nazir Enoch Rosas Salgado")
