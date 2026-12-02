"""
Calibración de la política visual del agente (Proyecto final).

1. Verifica que el preprocesamiento en NumPy/PIL de vision.py reproduce el de torchvision
   (mismas predicciones del modelo ONNX en las 380 fotos de prueba).
2. Elige en VALIDACIÓN el umbral de confianza por CATEGORÍA: el mínimo con el que el contenedor
   indicado es correcto en al menos 98 % de las fotos que se responden sin preguntar.
3. Evalúa en PRUEBA la política de tres niveles del agente:
   material seguro -> responde material y contenedor; solo el contenedor es seguro -> responde
   el contenedor y explica la duda; ninguno -> pide confirmación.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from materiales import A_CATEGORIA, CLASES
from vision import ClasificadorONNX

RAIZ = Path(__file__).resolve().parent
EV = RAIZ / "evidencias" / "final"
DATOS = RAIZ / "datos_imagenes" / "dataset-resized"
SEMILLA = 2602


def main():
    clf = ClasificadorONNX(RAIZ / "modelos" / "clasificador_residuos.onnx")
    rutas, y = [], []
    for i, c in enumerate(CLASES):
        for f in sorted((DATOS / c).glob("*.jpg")):
            rutas.append(str(f)); y.append(i)
    rutas, y = np.array(rutas), np.array(y)
    _, r_tmp, _, y_tmp = train_test_split(rutas, y, test_size=0.30, stratify=y, random_state=SEMILLA)
    r_va, r_te, y_va, y_te = train_test_split(r_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEMILLA)
    P_va = np.stack([clf.probabilidades(r) for r in r_va])
    P_te = np.stack([clf.probabilidades(r) for r in r_te])

    # 1. Paridad con el preprocesamiento de torchvision (predicciones guardadas por exportar_modelo_despliegue.py)
    ref = pd.read_csv(EV / "vision_predicciones_prueba.csv")
    paridad = float((np.array(CLASES)[P_te.argmax(1)] == ref["prediccion"].values).mean())
    dif_conf = float(np.abs(P_te.max(1) - ref["confianza"].values).max())

    cat_idx = {c: [i for i, m in enumerate(CLASES) if A_CATEGORIA[m] == c] for c in set(A_CATEGORIA.values())}
    def cat_probs(P):
        cats = sorted(cat_idx)
        M = np.stack([P[:, cat_idx[c]].sum(1) for c in cats], 1)
        return cats, M
    cats, Cva = cat_probs(P_va)
    _, Cte = cat_probs(P_te)
    real_va = np.array([cats.index(A_CATEGORIA[CLASES[i]]) for i in y_va])
    real_te = np.array([cats.index(A_CATEGORIA[CLASES[i]]) for i in y_te])

    filas = []
    for u in np.round(np.arange(0.5, 0.991, 0.025), 3):
        m = Cva.max(1) >= u
        filas.append({"umbral_categoria": float(u), "cobertura": round(m.mean(), 4),
                      "accuracy_categoria_cubierta": round((Cva[m].argmax(1) == real_va[m]).mean(), 4)})
    tu = pd.DataFrame(filas); tu.to_csv(EV / "vision_umbral_categoria.csv", index=False)
    u_cat = float(tu[tu["accuracy_categoria_cubierta"] >= 0.98]["umbral_categoria"].min())

    meta_p = RAIZ / "modelos" / "clasificador_residuos.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["umbral_categoria"] = u_cat
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    u_mat = meta["umbral"]

    # 3. Política de tres niveles en PRUEBA
    nivel, correcto = [], []
    for p, c, yt, ct in zip(P_te, Cte, y_te, real_te):
        if p.max() >= u_mat:
            nivel.append("material"); correcto.append(c.argmax() == ct)
        elif c.max() >= u_cat:
            nivel.append("categoria"); correcto.append(c.argmax() == ct)
        else:
            nivel.append("pregunta"); correcto.append(None)
    df = pd.DataFrame({"archivo": [Path(r).name for r in r_te], "real": [CLASES[i] for i in y_te],
                       "material_predicho": np.array(CLASES)[P_te.argmax(1)], "conf_material": P_te.max(1).round(4),
                       "categoria_real": [cats[i] for i in real_te], "categoria_predicha": [cats[i] for i in Cte.argmax(1)],
                       "conf_categoria": Cte.max(1).round(4), "nivel": nivel, "contenedor_correcto": correcto})
    df.to_csv(EV / "vision_politica_prueba.csv", index=False)
    resp = df[df.nivel != "pregunta"]
    resumen = {
        "paridad_predicciones_vs_torchvision": paridad, "dif_max_confianza": round(dif_conf, 6),
        "umbral_material": u_mat, "umbral_categoria": u_cat,
        "prueba": {
            "fotos": len(df),
            "responde_material": int((df.nivel == "material").sum()),
            "responde_solo_contenedor": int((df.nivel == "categoria").sum()),
            "pide_confirmacion": int((df.nivel == "pregunta").sum()),
            "cobertura_sin_preguntar": round(len(resp) / len(df), 4),
            "contenedor_correcto_en_respondidas": round(float(resp.contenedor_correcto.astype(bool).mean()), 4),
            "contenedor_correcto_si_responde_todo": round(float((Cte.argmax(1) == real_te).mean()), 4),
            "cobertura_politica_avance2_solo_material": round(float((P_te.max(1) >= u_mat).mean()), 4),
        },
    }
    (EV / "vision_politica_resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resumen, ensure_ascii=False, indent=1))
    print(tu.to_string(index=False))


if __name__ == "__main__":
    main()
