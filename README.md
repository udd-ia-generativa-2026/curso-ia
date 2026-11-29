# curso-ia · Código común de Aplicaciones de IA Generativa

Paquete del curso: configuración de modelos por rol, casos de prueba, medición de tokens, latencia y costo, y evidencia con revisión humana. Cada laboratorio agrega lo que necesita; antes de cada clase se marca con una etiqueta (`lab01`, `lab02`, …) y los enlaces de cada laboratorio apuntan a la suya, así lo que cambie después en `main` no altera lo que usan los estudiantes.

## Usarlo en Colab

Laboratorio 1: [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/udd-ia-generativa-2026/curso-ia/blob/lab01/notebooks/lab01.ipynb)

Laboratorio 2: [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/udd-ia-generativa-2026/curso-ia/blob/lab02/notebooks/lab02.ipynb)

Laboratorio 3: [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/udd-ia-generativa-2026/curso-ia/blob/lab03/notebooks/lab03.ipynb)

Laboratorio 4: [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/udd-ia-generativa-2026/curso-ia/blob/lab04/notebooks/lab04.ipynb)

Laboratorio 5: [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/udd-ia-generativa-2026/curso-ia/blob/lab05/notebooks/lab05.ipynb)

Laboratorio 6 y Hito 2: [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/udd-ia-generativa-2026/curso-ia/blob/lab06/notebooks/lab06.ipynb)

Laboratorio 7 y Sistema integrador: [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/udd-ia-generativa-2026/curso-ia/blob/lab07/notebooks/lab07.ipynb)

Hito 1, línea base (apoyo opcional): [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/udd-ia-generativa-2026/curso-ia/blob/hito1/notebooks/hito1.ipynb)

La primera celda de cada notebook instala el paquete:

```
%pip install -q --upgrade "curso-ia @ git+https://github.com/udd-ia-generativa-2026/curso-ia@lab01"
```

Las claves van en **Secretos** de Colab con los nombres `CURSO_API_KEY` y `GOOGLE_API_KEY`; nunca en una celda. Instalarlo no requiere cuenta de GitHub.

## Modelos

Cada rol usa un modelo con la forma `proveedor:modelo`: `curso:` es el servidor del curso y `google:` es Gemini. El rol `decision` usa d1-2B: `d1:curso` en el servidor del curso y `d1:colab` en la propia sesión de Colab. Los valores por defecto están en `src/curso_ia/data/config.toml`; un repositorio puede traer su propio `config.toml`, y cada rol se cambia con `GENERATION_MODEL`, `COMPARISON_MODEL`, `EMBEDDING_MODEL` o `DECISION_MODEL`. Una clave propia de otro proveedor nunca es obligatoria.

## Desarrollo

Cada cambio publicado sube `version` en `pyproject.toml`: pip no reinstala desde git si la versión no cambia. `uv sync` y `uv run pytest` ejecutan las pruebas sin red ni claves. Con `CURSO_MODE=simulated` los notebooks usan respuestas simuladas: sirven para revisar el circuito, no acreditan acceso a ningún modelo.

Convención: los identificadores (funciones, clases, variables, campos de TOML y JSON, nombres de archivo) van en inglés; comentarios, mensajes y textos de los notebooks, en español.

## Laboratorio 2 · Incidencias de pasajeros en Colab

Acuerdo del 22/10/2026: todos los laboratorios se trabajan en Colab. El notebook `notebooks/lab02.ipynb` incluye instalación, secretos, extracción y descarga; abrirlo no requiere cuenta de GitHub. Deja visibles el esquema, las instrucciones, `Agent` y las métricas. El paquete aporta configuración, lectura, medición y guardado. Publicado en la etiqueta `lab02` el 22/10/2026.

La muestra sintética de una aerolínea ficticia contiene 16 documentos distintos: 12 textos (correos, chats, formularios, notas de llamadas y registros del sistema) y cuatro imágenes realistas. El recorrido inicial usa ocho documentos, seis textos y dos imágenes, y dos versiones de la instrucción: 16 consultas; la muestra completa, 32. Extrae `booking_code`, `requested_action`, `amount_clp`, `flight_date` y `delay_minutes`, cada uno con valor, confianza declarada y evidencia. Las anotaciones siguen la política de la sección 2 del notebook y requieren revisión humana; las salidas preparadas son solo simulación. No es una muestra representativa ni un conjunto retenido del Hito 1.

Abre en modo simulado. Para evidencia real, elige `MODE = "real"` y usa los secretos de Colab. El notebook conserva las dos versiones, los originales y las métricas en `labs/lab02/`, y descarga un ZIP con nombre distinto por iteración. Descarga también el notebook con sus salidas desde el menú de Colab. El ZIP se incorpora después al repositorio del equipo sin necesitar Git en Colab; la reflexión y el historial siguen siendo individuales.

Comprobaciones sin proveedores externos: `uv run pytest` y `uv run python scripts/check_lab02.py`. La segunda ejecuta simulación y HTTP local falso, incluida la imagen, un error deliberado, el recálculo sin API y el ZIP con fuentes. No acredita disponibilidad de Gemini ni sustituye el ensayo en Colab. Jupyter y el servidor local necesitan permiso para abrir puertos locales.

Regeneración docente: `python scripts/generate_lab02.py` escribe los textos y el manifiesto sin consultar modelos. Las cuatro imágenes se generaron una vez con Seedream 5 Pro en 2K desde el repositorio docente; su prompt está en `scripts/lab02-images/` y su referencia se anotó mirando la imagen. La instrucción base es corta a propósito: no repite toda la política de anotación, para que los errores y la iteración tengan algo que corregir.

Antes de publicar, `python scripts/build_lab02_review.py` prepara en `dist/lab02-review/` el notebook y un ZIP de las fuentes para probar en Colab. Se sube ese ZIP al panel Archivos antes de la instalación; la celda lo detecta y evita depender de una etiqueta aún inexistente. No incluye credenciales ni conversaciones.

## Laboratorio 3 · Respuestas con fuentes en Colab

El notebook `notebooks/lab03.ipynb` construye un índice de Qdrant en memoria con LlamaIndex sobre siete políticas sintéticas de Pacífico Sur (una derogada) y mide el recuperador con recall@k, tasa de aciertos y MRR sobre frases literales esperadas en 26 preguntas, más tres preguntas propias de cada equipo. Responde 12 de ellas en tres modos (sin documentos, con todo el corpus y con recuperación) con salida tipada y citas, corrige el generador con un solo cambio (instrucción, validador de citas o filtro de vigencia) y mide si un *reranker* mejora el recuperador antes de agregarlo. Deja visibles el fraccionamiento, el índice, el filtro de vigencia, las métricas, el esquema, la instrucción, `Agent`, el validador y el rerank; `curso_ia.rag` aporta la carga del corpus, las oraciones con identificador para las preguntas propias y los embeddings con espera y caché. Necesita el extra `lab03`. Publicado en la etiqueta `lab03` el 30/10/2026.

Los embeddings usan `gemini-embedding-2` (rol `embedding`, variable `EMBEDDING_MODEL`). El paquete trae en `data/lab03/embeddings.npz` los vectores de las 26 preguntas y de los fragmentos de 200, 400 y 800 tokens, para no gastar en clase la cuota gratuita de 100 textos por minuto; solo los textos nuevos consultan al proveedor. `uv run --extra lab03 python scripts/build_lab03_embeddings.py` los regenera; `openrouter:google/gemini-embedding-2` sirve como el mismo modelo.

El rerank usa `gte-multilingual-reranker-base`, cuyo código propio no funciona con transformers 5: el extra fija `transformers<5` (prueba del 28/10/2026).

Comprobaciones: `uv sync --extra lab03` y `uv run pytest`; el notebook corre completo en modo simulado sin claves. `python scripts/build_lab03_review.py` prepara en `dist/lab03-review/` el notebook y un ZIP del paquete para el ensayo en Colab, como en el laboratorio 2. Con uv, NLTK rechaza los archivos instalados con enlaces duros: usar `UV_LINK_MODE=copy`.

## Laboratorio 4 · Ruta del mensaje con un modelo de decisión y un umbral

El notebook `notebooks/lab04.ipynb` decide a cuál de cinco equipos va el mensaje de un pasajero de Pacífico Sur (`rebooking`, `refund`, `baggage`, `special_assistance` u `other`), según cinco reglas que se aplican en orden, con un modelo de decisión (d1-2B de LiquidAI) y con un modelo de lenguaje, y compara aciertos, latencia y costo sobre 80 mensajes sintéticos etiquetados. Después barre un umbral de confianza en los 41 casos `tune`, deriva a una persona los casos bajo el umbral y comprueba el rango elegido en los 39 casos `test`. Deja visibles el esquema, la instrucción, los dos `Agent`, el barrido y la comprobación; `curso_ia.decision` aporta los casos, el arranque de d1-2B en Colab, la conexión con el servidor del curso y la ejecución medida. Guarda `decisions.csv`, `sweep.csv` y `experiment.json` en `labs/lab04-decision/`. Solo necesita las dependencias base del paquete.

d1-2B se usa en clase con `d1:curso`, en `/d1` del servidor del curso con la clave del día. Fuera de clase, `d1:colab` y `start_d1()` descargan `llama-server` de llama.cpp (versión fija b12110; d1-2B necesita b11960 o posterior) y el GGUF `Q8_0` o `Q4_K_M`, y los levantan en la sesión, en el puerto 8181 o en otro libre. Con una GPU T4, los 80 casos tardan unos segundos; en la CPU de Colab, unos 40 s por caso. El modelo de lenguaje es `curso:course-chat` en clase y `google:gemini-3.5-flash-lite` fuera de ella. d1 usa la licencia LFM Open License v1.0, que restringe el uso comercial según los ingresos de la entidad.

El esquema usa un `Literal` con las rutas y las reglas en `instructions`, y no un `Enum` con una descripción por opción: con estos 80 casos, d1-2B acertó 75 así y entre 62 y 72 con descripciones (prueba del 06/11/2026). En un notebook, `UseEnumMemberDocstrings` pierde las descripciones sin avisar; `Choices` las conserva. Con `llama-server`, PydanticAI 2.55 rechaza las rúbricas, porque `llama-server` redondea `score` al entero.

Comprobaciones: `uv run pytest`; el notebook corre completo en modo simulado sin claves ni modelo de decisión.

## Laboratorio 5 · Flujo definido frente a agente, con aprobación humana y trazas

El notebook `notebooks/lab05.ipynb` resuelve 13 solicitudes sintéticas de cambio de vuelo de Pacífico Sur de dos maneras: como flujo definido, donde el modelo solo lee el mensaje con salida tipada y el código hace los pasos, y como agente de PydanticAI, que elige entre cuatro herramientas (`get_booking`, `search_flights`, `quote_change` y `rebook`). `rebook` es la herramienta con efecto: se declara con `requires_approval=True` y la ejecución se detiene en `DeferredToolRequests` hasta que una persona apruebe o rechace; `get_booking` solo devuelve reservas del pasajero que escribe (el ámbito); `UsageLimits` corta el agente a las 10 solicitudes o 10 llamadas. Compara aciertos, solicitudes, tokens, latencia, costo y aprobaciones, y guarda `results.csv`, `trace.jsonl` (una línea por ejecución con sus pasos, el formato acordado para las trazas del proyecto) y `experiment.json` en `labs/lab05-agent/`. Deja visibles las herramientas, las instrucciones, el flujo, el agente, la aprobación y la comparación; `curso_ia.airline` aporta los datos, las reglas de cambio en código, la ejecución medida, las trazas y un guion simulado. Las extensiones agregan una herramienta de recuperación con citas sobre las políticas del laboratorio 3 y las mismas herramientas por MCP (extra `lab05`).

El modelo es `curso:course-chat` en clase (Gemma 4 26B-A4B en el servidor del curso; la salida tipada va como herramienta, porque el agente llama herramientas en la misma respuesta) y `google:gemini-3.5-flash-lite` fuera de ella. Los datos se regeneran con `scripts/generate_lab05.py` y el notebook con `scripts/build_lab05_notebook.py`.

Comprobaciones: `uv run pytest`; `uv run python scripts/check_lab05.py` ejecuta el notebook completo en modo simulado, y con `--model curso:course-chat --copies 6` (con `CURSO_BASE_URL` y `CURSO_API_KEY` en el entorno) lo ejecuta contra el servidor como seis equipos a la vez.

## Laboratorio 6 · Del agente al servicio (Hito 2)

`curso_ia.service` es el esqueleto del servicio del proyecto: el equipo declara un `Project` (instrucciones, ámbitos, herramientas de consulta, de recuperación con citas y con efecto, salida tipada y `deps(scope)`) y `create_app` arma un agente de PydanticAI con los cuatro endpoints del contrato del curso: `POST /agent/run`, `GET /trace/{run_id}`, `GET /schema` y `GET /health`. Las herramientas con efecto siempre esperan aprobación (`pending_approval`, que se continúa con `run_id` y `decisions`), cada ejecución deja una traza con el formato del laboratorio 5 y `run_adversarial` corre casos adversariales y registra qué control actuó. `service_client(app)` llama al servicio desde Colab sin levantar un servidor; en local corre con `uvicorn` (extra `api`). `service_example.pacifico_sur()` es el agente del laboratorio 5 como servicio.

El notebook `notebooks/lab06.ipynb` recorre el contrato con el ejemplo de Pacífico Sur, escribe `src/app.py` desde una plantilla que ya cumple el contrato, corre `tests/test_contract.py` en modo simulado, corre un caso adversarial por integrante y guarda `trace.jsonl`, `adversarial.csv` y `experiment.json` en `labs/lab06-service/`, con un ZIP para la entrega del Hito 2. Las plantillas `app.py` y `test_contract.py` también están en `src/curso_ia/data/lab06/`. El modelo es `curso:course-chat` en clase y `google:gemini-3.5-flash-lite` fuera de ella. El notebook se regenera con `scripts/build_lab06_notebook.py`.

Comprobaciones: `uv run pytest`; `uv run python scripts/check_lab06.py` ejecuta el notebook completo en modo simulado.

## Laboratorio 7 · Evaluar el sistema (Sistema integrador)

El notebook `notebooks/lab07.ipynb` mide el servicio de cada equipo con su conjunto del Hito 1 y sus casos adversariales del Hito 2, todos por `POST /agent/run`, y lo compara con su línea base. Arma un `Dataset` de Pydantic Evals con evaluadores deterministas (abstención, fuente citada, campos y control adversarial esperado), contrasta un `LLMJudge` con esas métricas sin que entre a la nota, aplica una puerta con los umbrales del Hito 1, agrupa los errores por categoría con sus trazas y mide un cambio antes y después en calidad, costo y latencia. Con `USE_EXAMPLE = True` recorre el gimnasio de la plantilla; con `False`, el ZIP del repositorio del equipo. Guarda en `labs/lab07-eval/` las salidas de las dos versiones (`outputs-v1.jsonl` y `outputs-v2.jsonl`), sus informes por caso, las métricas, `app-v2.py` y `experiment.json`, y recalcula las cifras desde esos archivos sin llamar a ningún modelo. `curso_ia.evaluation` aporta la lectura del repositorio y de los casos, las métricas del Hito 1 y el guardado. Necesita el extra `lab07`. Publicado en la etiqueta `lab07`. El notebook se regenera con `scripts/build_lab07_notebook.py`.

Comprobaciones: `uv run pytest`; `uv run python scripts/check_lab07.py` ejecuta el notebook completo en modo simulado, y con `--model`, `--judge` y `--repo` lo ejecuta con modelos reales sobre el repositorio de un equipo.

## Hito 1 · Línea base, apoyo opcional

`notebooks/hito1.ipynb` lee el `cases.jsonl` y el corpus de un equipo, ejecuta una línea base simple (instrucción sin ejemplos para la extracción y todo el corpus en la instrucción para las respuestas con fuentes), la compara con dos líneas base triviales sin modelo y guarda en `eval/baseline/` las salidas y las métricas, que vuelve a calcular desde los archivos sin llamar al modelo. Sin archivos propios usa un ejemplo con los datos de los laboratorios 2 y 3. Solo necesita las dependencias base del paquete. No es obligatorio: cada equipo puede adaptarlo o usar otro código.
