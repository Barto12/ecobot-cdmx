# Guion del video de demostración (≈ 7–8 min)

Graba la pantalla con OBS, Xbox Game Bar (Win + Alt + R) o la grabación de Teams/Zoom. Usa la **URL pública de Streamlit Cloud**, no la local. Ten a la mano 3–4 fotos reales de residuos de tu casa (una botella PET, una lata, una caja de cartón y, si puedes, una pila) y, como respaldo, 2 fotos de TrashNet de `datos_imagenes/`.

| Tiempo | Qué mostrar | Qué decir (idea, no lo leas) |
|---|---|---|
| 0:00–0:40 | Portada del PDF o README | Quién eres, materia, problema: separar residuos según la NADF-024 es obligatorio desde 2026 y las dudas son concretas. |
| 0:40–1:40 | `docs/diagrama_arquitectura.png` | Streamlit → API Flask → agente híbrido → NLP + visión + base de conocimiento. Desplegado en Streamlit Cloud; alternativa en Colab con Cloudflare Tunnel. |
| 1:40–3:00 | App en línea, pestaña **Chat** | «hola» (capa reactiva) → «¿Dónde tiro las pilas?» → «¿y qué día pasan?» (contexto). Abre «¿Cómo lo decidió el agente?» y explica la traza. |
| 3:00–4:30 | Chat con **fotos** | Foto de botella sin texto (D3 o D4: si duda entre plástico y vidrio, igual responde el contenedor). Foto dudosa → pide confirmación → «sí». Señala la advertencia de pilas y electrónicos. |
| 4:30–5:15 | **Conflicto texto-foto** | Escribe «voy a tirar un pañal» y adjunta la foto de una botella: prevalece el texto y advierte la discrepancia (D7). |
| 5:15–6:00 | Pestaña **Analizar foto** y **Monitoreo** | Top-3 de la CNN; métricas de la API (peticiones, latencia p95, errores). |
| 6:00–6:40 | API directa (opcional) | En Colab, la celda de prueba de la URL `trycloudflare.com`: `/api/salud`, `/api/chat` y el error 400 controlado. |
| 6:40–7:40 | Resultados (PDF sec. 10) | 27/27 pruebas, 12/12 escenarios, 96.8 % de fotos sin preguntar contra 74 % del Avance 2, 98.6 % de contenedor correcto, latencias. Limitaciones y plan de mejoras. |
| 7:40–8:00 | Cierre | Ética: las fotos no se guardan, la traza es transparente y el usuario puede corregir. |

Consejos: si una foto real sale con confianza baja, **déjalo así**; muestra que el agente pregunta en vez de inventar, que es justo el punto. No pases de 10 minutos.
