# EcoBot CDMX

Aplicación web inteligente que orienta a residentes de la Ciudad de México sobre la separación de residuos conforme a la Norma Ambiental **NADF-024-AMBT-2013**: en qué contenedor va cada residuo, qué días se recoge, cómo prepararlo y a dónde llevar los de manejo especial. Entiende **texto libre** (chatbot NLP), reconoce el material de una **foto** (CNN) y coordina ambos con un **agente inteligente híbrido**, servido por una **API REST en Flask** y una **interfaz en Streamlit**.

Proyecto por fases de *Desarrollo de Aplicaciones con Inteligencia Artificial* (MBIA2602) · Maestría en Inteligencia Artificial, Universidad Tecmilenio.
Autor: Nazir Enoch Rosas Salgado · Profesor: Mackenson Polche.

**Aplicación desplegada:** `https://<tu-app>.streamlit.app` ← *(reemplazar por la URL pública de Streamlit Community Cloud)*

![Arquitectura](docs/diagrama_arquitectura.png)

## Componentes

| Componente | Archivo | Qué hace |
|---|---|---|
| Interfaz web | `app.py` | Chat con texto y fotos, cámara, traza del agente, monitoreo. Solo consume la API. |
| API REST | `api.py` | Flask: `/api/chat`, `/api/nlp/intencion`, `/api/vision/clasificar`, `/api/salud`, `/api/metricas`, `/api/sesion/reiniciar`. Errores JSON con `request_id`, límite de 8 MB, sesiones con TTL. |
| Agente híbrido | `agente.py` | Percepción → creencias → capa reactiva (R1–R5) / capa deliberativa (D1–D12) → acción + traza. |
| Chatbot NLP | `ecobot.py`, `clasificador_texto.py` | NLTK (normalización, tokenización, stopwords, Snowball) + Bag of Words + SVM lineal (13 intenciones) + entidades por n-gramas. |
| Clasificador visual | `vision.py`, `modelos/clasificador_residuos.onnx` | EfficientNet-B0 con transferencia de aprendizaje (TrashNet, 6 materiales), servida con ONNX Runtime. |
| Base de conocimiento | `base_conocimiento.json` | NADF-024, 33 residuos con alias, programas de SEDEMA (v1.2, diciembre de 2026). |

![Flujo del agente](docs/flujo_coordinacion_agente.png)

## Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py          # levanta la interfaz y, dentro, la API de Flask en 127.0.0.1:5000
# o por separado:
python api.py                 # API en :5000
ECOBOT_API_URL=http://localhost:5000 streamlit run app.py
python agente.py              # agente en consola («foto:ruta.jpg ¿dónde va?»)
python pruebas_finales.py     # pruebas funcionales, escenarios, métricas y desempeño
```

## Despliegue

**Streamlit Community Cloud (URL permanente).** En share.streamlit.io → *Create app* → repositorio `Barto12/ecobot-cdmx`, rama `main`, archivo `app.py`; en *Advanced settings* elegir Python 3.12. La app arranca la API de Flask dentro del mismo contenedor.

**Google Colab + Cloudflare Tunnel.** `EcoBot_CDMX_Final.ipynb` corre las pruebas, levanta la API y la interfaz y publica ambas con `cloudflared` (URLs `*.trycloudflare.com`, válidas mientras dure la sesión). Para que la app de Streamlit Cloud use esa API, define el secreto `ECOBOT_API_URL`.

## Resultados principales (`evidencias/final/`)

| Métrica | Valor |
|---|---|
| Pruebas funcionales de la API | 27/27 |
| Escenarios conversacionales | 12/12 |
| Intención final del chatbot (prueba externa / nueva / final) | 96.5 % / 92.3 % / 87.5 % |
| CNN desplegada, prueba (accuracy · F1 macro) | 87.1 % · 0.865 |
| Fotos resueltas sin pedir confirmación | 96.8 % (Avance 2: 74.0 %) |
| Contenedor correcto en fotos respondidas | 98.6 % |
| Latencia `/api/chat` (1 usuario, p50) | 8.9 ms texto · 15.9 ms foto |

## Estructura

| Ruta | Contenido |
|---|---|
| `EcoBot_CDMX.ipynb`, `EcoBot_CDMX_Avance2.ipynb`, `EcoBot_CDMX_Final.ipynb` | Cuadernos de cada fase |
| `entrenar_texto.py`, `entrenar_imagen.py`, `evaluar_integracion.py` | Entrenamiento y evaluación del Avance 2 |
| `exportar_modelo_despliegue.py`, `calibrar_vision.py` | Modelo visual de despliegue (ONNX) y umbrales |
| `pruebas_finales.py`, `datos/prueba_final.csv` | Pruebas del sistema integrado |
| `materiales.py` | Clases de material y su traducción a la NADF-024 |
| `nltk_data/` | Stopwords y punkt_tab en español (el despliegue no descarga nada) |
| `docs/` | Diagramas, capturas y guion del video |
| `evidencias/` | Avance 1, `avance2/` y `final/` |
| `requirements.txt` / `requirements-entrenamiento.txt` | Despliegue (sin PyTorch) / entrenamiento |

## Datos y modelos de terceros

- **TrashNet** (Yang y Thung, 2016): 2,527 fotos en 6 materiales, [garythung/trashnet](https://github.com/garythung/trashnet).
- Pesos ImageNet de **EfficientNet-B0** y **ResNet50** de [timm](https://github.com/huggingface/pytorch-image-models).

## Aviso

Las respuestas son orientativas. Los días de recolección pueden variar por alcaldía y ruta; las fechas de programas corresponden al calendario 2026 de SEDEMA y deben confirmarse antes de acudir. Las fotos se procesan en memoria y no se almacenan.
