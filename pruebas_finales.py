"""
Pruebas del sistema integrado de EcoBot CDMX (Proyecto final).

1. Pruebas funcionales de la API REST (cliente de pruebas de Flask): casos válidos y de error.
2. Escenarios conversacionales de varios turnos que ejercitan la coordinación chatbot–visión–agente.
3. Métricas del chatbot: intención final en los dos conjuntos de prueba del Avance 2 y en un conjunto
   NUEVO (datos/prueba_final.csv, 40 consultas escritas para esta entrega y evaluadas una sola vez).
4. Prueba de extremo a extremo con las 380 fotos de prueba de TrashNet a través del agente.
5. Desempeño: latencia por ruta y concurrencia (1, 4 y 8 usuarios) contra un servidor HTTP real.

Salidas en evidencias/final/: pruebas_*.csv, pruebas_escenarios.txt y pruebas_resumen.json.
"""

from __future__ import annotations

import base64
import io
import json
import resource
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, f1_score

from agente import AgenteEcoBot
from api import crear_app
from materiales import A_CATEGORIA

RAIZ = Path(__file__).resolve().parent
EV = RAIZ / "evidencias" / "final"
FOTOS = RAIZ / "datos_imagenes" / "dataset-resized"
URL_TRASHNET = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"


def obtener_fotos() -> None:
    if FOTOS.exists():
        return
    FOTOS.parent.mkdir(exist_ok=True)
    z = FOTOS.parent / "trashnet.zip"
    print("Descargando TrashNet…")
    urllib.request.urlretrieve(URL_TRASHNET, z)
    zipfile.ZipFile(z).extractall(FOTOS.parent)


def foto_prueba(clase: str, i: int = 0) -> Path:
    part = pd.read_csv(RAIZ / "evidencias" / "avance2" / "imagen_particion.csv")
    fila = part[(part.conjunto == "prueba") & (part.clase == clase)].iloc[i]
    return FOTOS / clase / fila.archivo


# --------------------------------------------------------------------------- 1. API
def pruebas_api(cliente) -> pd.DataFrame:
    vidrio = foto_prueba("glass").read_bytes()
    plastico = foto_prueba("plastic").read_bytes()
    png = io.BytesIO()
    __import__("PIL.Image").Image.open(foto_prueba("metal")).save(png, "PNG")
    casos = []

    def caso(id_, desc, metodo, ruta, esperado, verif=lambda j: True, **kw):
        r = getattr(cliente, metodo)(ruta, **kw)
        j = r.get_json(silent=True) or {}
        ok = r.status_code == esperado and bool(verif(j))
        casos.append({"id": id_, "prueba": desc, "ruta": f"{metodo.upper()} {ruta}", "esperado": esperado,
                      "obtenido": r.status_code, "resultado": "OK" if ok else "FALLA",
                      "detalle": (j.get("respuesta") or (j.get("error") or {}).get("mensaje") or
                                  j.get("estado") or j.get("material") or j.get("intencion") or "")[:110],
                      "latencia_ms": float(r.headers.get("X-Latencia-ms", 0))})
        return j

    mp = "multipart/form-data"
    caso("F01", "Salud del servicio y modelos cargados", "get", "/api/salud", 200, lambda j: j["estado"] == "ok")
    j = caso("F02", "Chat solo texto: clasificar residuo", "post", "/api/chat", 200,
             lambda j: j["categoria"] == "manejo_especial", json={"texto": "¿Dónde tiro las pilas?"})
    sid = j.get("sesion_id")
    caso("F03", "Contexto: «¿qué día pasan?» usa la categoría anterior", "post", "/api/chat", 200,
         lambda j: "contexto" in j["regla"] or j["categoria"] == "manejo_especial",
         json={"texto": "¿y qué día pasan?", "sesion_id": sid})
    caso("F04", "Chat solo foto (multipart)", "post", "/api/chat", 200,
         lambda j: j["material"] == "glass" and j["categoria"] == "reciclable",
         data={"imagen": (io.BytesIO(vidrio), "v.jpg")}, content_type=mp)
    caso("F05", "Chat solo foto (base64 en JSON)", "post", "/api/chat", 200, lambda j: j["material"] is not None,
         json={"imagen_base64": base64.b64encode(plastico).decode()})
    caso("F06", "Foto PNG", "post", "/api/chat", 200, lambda j: j["material"] is not None,
         data={"imagen": (io.BytesIO(png.getvalue()), "m.png")}, content_type=mp)
    caso("F07", "Texto + foto que coinciden", "post", "/api/chat", 200,
         lambda j: any(p["accion"] == "fusiona texto e imagen" and "coinciden" in p["detalle"]["decision"] for p in j["traza"]),
         data={"texto": "es un frasco de vidrio", "imagen": (io.BytesIO(vidrio), "v.jpg")}, content_type=mp)
    caso("F08", "Texto + foto en conflicto: prevalece el texto y se advierte", "post", "/api/chat", 200,
         lambda j: j["regla"].startswith("D7") and j["categoria"] == "no_reciclable",
         data={"texto": "voy a tirar un pañal", "imagen": (io.BytesIO(vidrio), "v.jpg")}, content_type=mp)
    caso("F09", "Pregunta de días sobre la foto", "post", "/api/chat", 200, lambda j: j["regla"].startswith("D2"),
         data={"texto": "¿qué día pasan por esto?", "imagen": (io.BytesIO(vidrio), "v.jpg")}, content_type=mp)
    caso("F10", "Capa reactiva: saludo", "post", "/api/chat", 200, lambda j: j["capa"] == "reactiva",
         json={"texto": "hola"})
    caso("F11", "Capa reactiva: programa Reciclatrón", "post", "/api/chat", 200,
         lambda j: j["intencion"] == "reciclatron", json={"texto": "¿El Reciclatrón recibe celulares?"})
    caso("F12", "Fuera de alcance", "post", "/api/chat", 200, lambda j: j["intencion"] == "fuera_de_alcance",
         json={"texto": "¿quién ganó el partido?"})
    caso("F13", "Endpoint NLP con etapas de preprocesamiento", "post", "/api/nlp/intencion", 200,
         lambda j: j["intencion"] == "dias_recoleccion" and j["etapas"]["raices"],
         json={"texto": "¿Qué días pasan por los orgánicos?"})
    caso("F14", "Endpoint de visión", "post", "/api/vision/clasificar", 200,
         lambda j: j["contenedor"] == "gris", data={"imagen": (io.BytesIO(vidrio), "v.jpg")}, content_type=mp)
    caso("F15", "Reiniciar sesión", "post", "/api/sesion/reiniciar", 200, lambda j: j["reiniciada"],
         json={"sesion_id": sid})
    caso("F16", "Métricas de monitoreo", "get", "/api/metricas", 200, lambda j: j["peticiones_totales"] > 0)
    # Errores controlados
    caso("E01", "Sin texto ni imagen", "post", "/api/chat", 400, lambda j: "error" in j, json={})
    caso("E02", "JSON mal formado", "post", "/api/chat", 400, lambda j: "error" in j, data="{no json",
         content_type="application/json")
    caso("E03", "Base64 inválido", "post", "/api/chat", 400, lambda j: "error" in j, json={"imagen_base64": "%%%"})
    caso("E04", "Archivo que no es imagen", "post", "/api/chat", 400, lambda j: "error" in j,
         data={"imagen": (io.BytesIO(b"esto no es una imagen"), "x.jpg")}, content_type=mp)
    caso("E05", "Texto de más de 500 caracteres", "post", "/api/chat", 400, lambda j: "error" in j,
         json={"texto": "a" * 600})
    caso("E06", "Tipo de dato incorrecto en «texto»", "post", "/api/chat", 400, lambda j: "error" in j,
         json={"texto": 123})
    caso("E07", "Imagen de más de 8 MB", "post", "/api/chat", 413, lambda j: "error" in j,
         data={"imagen": (io.BytesIO(b"0" * (9 * 1024 * 1024)), "g.jpg")}, content_type=mp)
    caso("E08", "Método no permitido", "get", "/api/chat", 405, lambda j: "error" in j)
    caso("E09", "Ruta inexistente", "get", "/api/no-existe", 404, lambda j: "error" in j)
    caso("E10", "Visión sin imagen", "post", "/api/vision/clasificar", 400, lambda j: "error" in j, json={})
    caso("E11", "Reiniciar sin sesion_id", "post", "/api/sesion/reiniciar", 400, lambda j: "error" in j, json={})
    df = pd.DataFrame(casos)
    df.to_csv(EV / "pruebas_funcionales.csv", index=False)
    return df


# --------------------------------------------------------------------------- 2. escenarios
def escenarios() -> pd.DataFrame:
    pol = pd.read_csv(EV / "vision_politica_prueba.csv")
    dudosa = pol[pol.nivel == "pregunta"].iloc[0]
    solo_cont = pol[pol.nivel == "categoria"].iloc[0]
    f = lambda r: FOTOS / r.real / r.archivo
    vidrio, metal, carton = foto_prueba("glass"), foto_prueba("metal"), foto_prueba("cardboard")
    E = [
        ("S01 Consulta por texto con seguimiento de contexto",
         [("hola", None), ("¿dónde tiro las cáscaras de plátano?", None), ("¿y qué día pasan?", None), ("gracias", None)],
         lambda rs: rs[1]["categoria"] == "organico" and "martes" in rs[2]["respuesta"]),
        ("S02 Foto con material seguro", [("", vidrio)], lambda rs: rs[0]["regla"].startswith("D3")),
        ("S03 Foto con material dudoso pero contenedor seguro", [("¿dónde va?", f(solo_cont))],
         lambda rs: rs[0]["regla"].startswith("D4") and rs[0]["categoria"] == solo_cont.categoria_real),
        ("S04 Foto dudosa → pide confirmación → usuario confirma", [("", f(dudosa)), ("sí", None)],
         lambda rs: rs[0]["accion"] == "pedir_confirmacion" and rs[1]["regla"].startswith("R1")),
        ("S05 Foto dudosa → usuario corrige escribiendo el material", [("", f(dudosa)), ("es una lata", None)],
         lambda rs: rs[1]["entidades"] == ["latas y metales"] and rs[1]["categoria"] == "reciclable"),
        ("S06 Texto y foto coinciden", [("tengo una lata de refresco", metal)],
         lambda rs: any(p["accion"] == "fusiona texto e imagen" for p in rs[0]["traza"])),
        ("S07 Conflicto texto-foto", [("¿dónde va este unicel?", carton)], lambda rs: rs[0]["regla"].startswith("D7")),
        ("S08 Pregunta de preparación sobre la foto", [("¿cómo lo preparo?", carton)],
         lambda rs: rs[0]["regla"].startswith("D2")),
        ("S09 Residuo de manejo especial y programa", [("tengo una laptop vieja", None), ("¿y el reciclatrón?", None)],
         lambda rs: rs[0]["categoria"] == "manejo_especial" and rs[1]["intencion"] == "reciclatron"),
        ("S10 Fuera de alcance repetido → menú de ayuda", [("¿quién ganó el futbol?", None), ("cuéntame un chiste", None)],
         lambda rs: "menú" in rs[1]["regla"]),
        ("S11 Pregunta inversa por color", [("¿qué va en el bote naranja?", None)],
         lambda rs: rs[0]["categoria"] == "no_reciclable"),
        ("S12 Residuo sin entidad → pide foto o material", [("¿dónde tiro esta cosa?", None)],
         lambda rs: rs[0]["accion"] in ("pedir_informacion",) or "foto" in rs[0]["respuesta"]),
    ]
    agente, filas, texto = AgenteEcoBot(), [], []
    for nombre, turnos, criterio in E:
        agente.reiniciar()
        rs = [agente.procesar(t, i) for t, i in turnos]
        ok = bool(criterio(rs))
        filas.append({"escenario": nombre, "turnos": len(turnos), "reglas": " → ".join(r["regla"] for r in rs),
                      "resultado": "OK" if ok else "FALLA"})
        texto.append(f"=== {nombre} [{'OK' if ok else 'FALLA'}]")
        for (t, i), r in zip(turnos, rs):
            texto.append(f"Usuario: {t or '(sin texto)'}" + (f"  [foto: {Path(i).name}]" if i else ""))
            texto.append(f"EcoBot [{r['capa']} · {r['regla']}]: {r['respuesta']}")
        texto.append("")
    (EV / "pruebas_escenarios.txt").write_text("\n".join(texto), encoding="utf-8")
    df = pd.DataFrame(filas)
    df.to_csv(EV / "pruebas_escenarios.csv", index=False)
    return df


# --------------------------------------------------------------------------- 3. chatbot
def metricas_chatbot() -> dict:
    agente = AgenteEcoBot()
    entrenamiento = set(pd.read_csv(RAIZ / "datos" / "intenciones_entrenamiento.csv").iloc[:, 0].str.lower())
    salida, filas = {}, []
    conjuntos = {"prueba_externa": RAIZ / "datos" / "prueba_externa.csv",
                 "prueba_nueva": RAIZ / "datos" / "prueba_nueva.csv",
                 "prueba_final": RAIZ / "datos" / "prueba_final.csv"}
    for nombre, ruta in conjuntos.items():
        df = pd.read_csv(ruta)
        df = df[df["intencion"].notna()]
        pred, lat, fallback, capa = [], [], 0, []
        for t in df["texto"]:
            agente.reiniciar()
            r = agente.procesar(t)
            pred.append(r["intencion"]); lat.append(r["latencia_ms"]); capa.append(r["capa"])
        df["prediccion"], df["capa"] = pred, capa
        df.to_csv(EV / f"chatbot_{nombre}.csv", index=False)
        salida[nombre] = {
            "consultas": len(df), "accuracy": round(accuracy_score(df.intencion, df.prediccion), 4),
            "f1_macro": round(f1_score(df.intencion, df.prediccion, average="macro", zero_division=0), 4),
            "tasa_fuera_de_alcance_predicha": round(float((df.prediccion == "fuera_de_alcance").mean()), 4),
            "falsos_fuera_de_alcance": int(((df.prediccion == "fuera_de_alcance") & (df.intencion != "fuera_de_alcance")).sum()),
            "latencia_ms_p50": round(float(np.median(lat)), 1),
            "solapamiento_exacto_con_entrenamiento": int(df["texto"].str.lower().isin(entrenamiento).sum()),
            "errores": df.loc[df.intencion != df.prediccion, ["texto", "intencion", "prediccion"]].to_dict("records"),
        }
    return salida


# --------------------------------------------------------------------------- 4. extremo a extremo
def extremo_a_extremo() -> dict:
    part = pd.read_csv(RAIZ / "evidencias" / "avance2" / "imagen_particion.csv")
    prueba = part[part.conjunto == "prueba"]
    agente, filas = AgenteEcoBot(), []
    for _, f in prueba.iterrows():
        agente.reiniciar()
        r = agente.procesar("¿dónde tiro esto?", FOTOS / f.clase / f.archivo)
        filas.append({"archivo": f.archivo, "clase_real": f.clase, "categoria_real": A_CATEGORIA[f.clase],
                      "material": r["material"], "regla": r["regla"][:2], "accion": r["accion"],
                      "categoria_comunicada": r["categoria"], "latencia_ms": r["latencia_ms"]})
    df = pd.DataFrame(filas)
    df.to_csv(EV / "pruebas_extremo_a_extremo.csv", index=False)
    resp = df[df.accion != "pedir_confirmacion"]
    return {"fotos": len(df), "responde_material": int((df.regla == "D3").sum()),
            "responde_solo_contenedor": int((df.regla == "D4").sum()),
            "pide_confirmacion": int((df.accion == "pedir_confirmacion").sum()),
            "contenedor_correcto_en_respondidas": round(float((resp.categoria_comunicada == resp.categoria_real).mean()), 4),
            "errores_de_contenedor": int((resp.categoria_comunicada != resp.categoria_real).sum()),
            "material_correcto": round(float((df.material == df.clase_real).mean()), 4),
            "latencia_agente_ms_p50": round(float(df.latencia_ms.median()), 1),
            "latencia_agente_ms_p95": round(float(df.latencia_ms.quantile(.95)), 1)}


# --------------------------------------------------------------------------- 5. desempeño
def desempeno() -> dict:
    from werkzeug.serving import make_server
    srv = make_server("127.0.0.1", 5055, crear_app(), threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:5055"
    fotos = [foto_prueba(c, i).read_bytes() for c in ("glass", "paper", "plastic", "metal") for i in range(5)]
    textos = ["¿Dónde tiro las pilas?", "¿qué día pasan los orgánicos?", "hola", "¿el reciclatrón recibe celulares?",
              "tengo una caja de pizza con grasa"]

    def chat_texto(i):
        t0 = time.perf_counter()
        r = requests.post(f"{url}/api/chat", json={"texto": textos[i % len(textos)]}, timeout=30)
        return (time.perf_counter() - t0) * 1000, r.status_code

    def chat_foto(i):
        t0 = time.perf_counter()
        r = requests.post(f"{url}/api/chat", files={"imagen": ("f.jpg", fotos[i % len(fotos)], "image/jpeg")}, timeout=30)
        return (time.perf_counter() - t0) * 1000, r.status_code

    for i in range(5):            # calentamiento
        chat_texto(i); chat_foto(i)
    res = {}
    for nombre, fn in (("texto", chat_texto), ("foto", chat_foto)):
        for usuarios in (1, 4, 8):
            n = 40 * usuarios if usuarios > 1 else 60
            t0 = time.perf_counter()
            with ThreadPoolExecutor(usuarios) as ex:
                out = list(ex.map(fn, range(n)))
            dur = time.perf_counter() - t0
            lat = [l for l, _ in out]
            res[f"{nombre}_{usuarios}_usuarios"] = {
                "peticiones": n, "errores": sum(s != 200 for _, s in out),
                "p50_ms": round(float(np.median(lat)), 1), "p95_ms": round(float(np.percentile(lat, 95)), 1),
                "rendimiento_peticiones_s": round(n / dur, 1)}
    res["memoria_maxima_proceso_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    res["nucleos_cpu"] = __import__("os").cpu_count()
    srv.shutdown()
    pd.DataFrame([{"prueba": k, **v} for k, v in res.items() if isinstance(v, dict)]).to_csv(
        EV / "pruebas_desempeno.csv", index=False)
    return res


def main():
    EV.mkdir(parents=True, exist_ok=True)
    obtener_fotos()
    app = crear_app()
    t0 = time.time()
    api = pruebas_api(app.test_client())
    print(api[["id", "prueba", "esperado", "obtenido", "resultado"]].to_string(index=False))
    esc = escenarios()
    print(esc.to_string(index=False))
    chat = metricas_chatbot()
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "errores"} for k, v in chat.items()}, ensure_ascii=False, indent=1))
    e2e = extremo_a_extremo()
    print(json.dumps(e2e, ensure_ascii=False, indent=1))
    des = desempeno()
    print(json.dumps(des, ensure_ascii=False, indent=1))
    resumen = {"pruebas_funcionales": {"total": len(api), "ok": int((api.resultado == "OK").sum())},
               "escenarios": {"total": len(esc), "ok": int((esc.resultado == "OK").sum())},
               "chatbot": chat, "extremo_a_extremo": e2e, "desempeno": des,
               "duracion_s": round(time.time() - t0, 1)}
    (EV / "pruebas_resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
