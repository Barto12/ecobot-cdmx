"""
Modelo visual de despliegue de EcoBot CDMX (Proyecto final).

En el Avance 2 el modelo con mejor F1 en validación fue ResNet50 congelada + cabeza lineal.
En prueba, EfficientNet-B0 congelada + cabeza lineal quedó prácticamente empatada con ella
(accuracy 87.6 % vs 87.9 %, F1 macro 0.859 vs 0.857) con 5 veces menos parámetros. Para
desplegar en Streamlit Community Cloud (CPU compartido, ~1 GB de RAM) se usa EfficientNet-B0.

Este script:
  1. Reproduce la partición 70/15/15 del Avance 2 (misma semilla) y el experimento A con
     EfficientNet-B0 (características congeladas + regresión logística, C elegido en validación).
  2. Calibra el umbral de confianza en validación (≥ 95 % de aciertos en lo que se responde sin preguntar).
  3. Exporta la red completa a ONNX, comprueba que ONNX y PyTorch dan las mismas probabilidades
     y evalúa el modelo ONNX (el que realmente corre en producción) en el conjunto de prueba.
  4. Mide la latencia en CPU de EfficientNet-B0 (PyTorch y ONNX Runtime) y de ResNet50.

Salidas: modelos/clasificador_residuos.onnx, modelos/clasificador_residuos.json y evidencias/final/vision_*.
"""

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from clasificador_imagen import CLASES, NOMBRE_ES, TRANSF_EVAL, crear_red
from entrenar_imagen import SEMILLA, experimento_a, log, metricas, obtener_datos, probabilidades
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parent
SALIDA = RAIZ / "evidencias" / "final"
MODELOS = RAIZ / "modelos"


def latencia(fn, x, repeticiones=30):
    for _ in range(3):
        fn(x)
    t = []
    for _ in range(repeticiones):
        t0 = time.perf_counter(); fn(x); t.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(t)), 1), round(float(np.percentile(t, 95)), 1)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True); MODELOS.mkdir(exist_ok=True)
    cache = RAIZ / ".cache_caracteristicas"; cache.mkdir(exist_ok=True)
    carpeta = obtener_datos(RAIZ / "datos_imagenes")
    rutas, y = [], []
    for i, c in enumerate(CLASES):
        for f in sorted((carpeta / c).glob("*.jpg")):
            rutas.append(str(f)); y.append(i)
    rutas, y = np.array(rutas), np.array(y)
    r_tr, r_tmp, y_tr, y_tmp = train_test_split(rutas, y, test_size=0.30, stratify=y, random_state=SEMILLA)
    r_va, r_te, y_va, y_te = train_test_split(r_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEMILLA)
    part = {"tr": (r_tr, y_tr), "va": (r_va, y_va), "te": (r_te, y_te)}

    # Comprobación: la partición es idéntica a la del Avance 2
    previa = pd.read_csv(RAIZ / "evidencias" / "avance2" / "imagen_particion.csv")
    previa_te = set(previa.loc[previa.conjunto == "prueba", "archivo"])
    misma = previa_te == {Path(r).name for r in r_te}
    log("Partición de prueba idéntica al Avance 2:", misma)

    red, info = experimento_a("efficientnet_b0", part, cache)
    red.eval()
    p_va_pt = probabilidades(red, r_va)
    p_te_pt = probabilidades(red, r_te)

    # Umbral en validación (mismo criterio que el Avance 2)
    filas_u = []
    for u in np.round(np.arange(0.3, 0.96, 0.05), 2):
        m = p_va_pt.max(1) >= u
        filas_u.append({"umbral": float(u), "cobertura": round(m.mean(), 4),
                        "accuracy_cubierta": round(accuracy_score(y_va[m], p_va_pt[m].argmax(1)), 4)})
    tu = pd.DataFrame(filas_u); tu.to_csv(SALIDA / "vision_umbral.csv", index=False)
    ok = tu[tu["accuracy_cubierta"] >= 0.95]
    umbral = float(ok["umbral"].min()) if len(ok) else 0.9

    # ---- Exportación a ONNX ------------------------------------------------------
    ruta_onnx = MODELOS / "clasificador_residuos.onnx"
    x0 = torch.randn(1, 3, 224, 224)
    torch.onnx.export(red.cpu(), x0, str(ruta_onnx), input_names=["imagen"], output_names=["logits"],
                      dynamic_axes={"imagen": {0: "lote"}, "logits": {0: "lote"}}, opset_version=17,
                      dynamo=False)
    sesion = ort.InferenceSession(str(ruta_onnx), providers=["CPUExecutionProvider"])

    def prob_onnx(rs):
        out = []
        for i in range(0, len(rs), 32):
            xb = torch.stack([TRANSF_EVAL(__import__("PIL").Image.open(r).convert("RGB")) for r in rs[i:i + 32]]).numpy()
            lg = sesion.run(None, {"imagen": xb})[0]
            e = np.exp(lg - lg.max(1, keepdims=True)); out.append(e / e.sum(1, keepdims=True))
        return np.concatenate(out)

    p_te = prob_onnx(r_te)
    dif = float(np.abs(p_te - p_te_pt).max())
    log("Diferencia máxima de probabilidad ONNX vs PyTorch:", dif)
    pred = p_te.argmax(1)
    m_te = p_te.max(1) >= umbral
    rep = classification_report(y_te, pred, target_names=CLASES, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(4).to_csv(SALIDA / "vision_reporte_por_clase.csv")
    pd.DataFrame(confusion_matrix(y_te, pred), index=CLASES, columns=CLASES).to_csv(SALIDA / "vision_matriz_confusion.csv")
    pd.DataFrame({"archivo": [Path(r).name for r in r_te], "real": [CLASES[i] for i in y_te],
                  "prediccion": [CLASES[i] for i in pred], "confianza": p_te.max(1).round(4)}
                 ).to_csv(SALIDA / "vision_predicciones_prueba.csv", index=False)

    # ---- Latencia en CPU (1 imagen) ---------------------------------------------
    torch.set_num_threads(2)
    x1 = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        lat_b0_pt = latencia(lambda t: red(t), x1)
        r50 = crear_red("resnet50", preentrenada=False).eval()
        lat_r50_pt = latencia(lambda t: r50(t), x1)
    lat_b0_onnx = latencia(lambda t: sesion.run(None, {"imagen": t}), x1.numpy())
    tam = lambda m: round(sum(p.numel() for p in m.parameters()) * 4 / 1e6, 1)

    meta = {"arquitectura": "efficientnet_b0", "formato": "onnx", "clases": CLASES,
            "nombres": {c: NOMBRE_ES[c] for c in CLASES}, "umbral": umbral, "tam_entrada": 224,
            "media": [0.485, 0.456, 0.406], "desv": [0.229, 0.224, 0.225]}
    (MODELOS / "clasificador_residuos.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    resumen = {
        "particion_identica_avance2": bool(misma), "experimento": "A_efficientnet_b0 (congelada + cabeza lineal)",
        **info, "umbral_confianza": umbral,
        "validacion": metricas(y_va, p_va_pt.argmax(1)),
        "prueba_onnx": metricas(y_te, pred),
        "prueba_onnx_sobre_umbral": {"cobertura": round(float(m_te.mean()), 4),
                                     "accuracy": round(accuracy_score(y_te[m_te], pred[m_te]), 4)},
        "dif_max_prob_onnx_vs_pytorch": dif,
        "tamano_mb": {"efficientnet_b0_onnx": round(ruta_onnx.stat().st_size / 1e6, 1),
                      "efficientnet_b0_fp32": tam(red), "resnet50_fp32": tam(r50)},
        "parametros": {"efficientnet_b0": int(sum(p.numel() for p in red.parameters())),
                       "resnet50": int(sum(p.numel() for p in r50.parameters()))},
        "latencia_cpu_ms_mediana_p95": {"efficientnet_b0_pytorch": lat_b0_pt, "efficientnet_b0_onnx": lat_b0_onnx,
                                        "resnet50_pytorch": lat_r50_pt},
        "hilos_cpu": 2,
    }
    (SALIDA / "vision_resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    log(json.dumps(resumen, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
