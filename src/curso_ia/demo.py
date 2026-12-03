"""Demostración del 04/12: una interfaz web común sobre el servicio de cada equipo.

La interfaz es una sola página (`/ui`) que usa solo el contrato del curso: lee `/schema` y `/health`, envía pedidos y
decisiones a `POST /agent/run` y muestra lo que hizo el servicio con `GET /trace/{id}`. No cambia el contrato ni el
`app.py` del equipo: `add_ui` agrega la página a la aplicación ya creada.

`serve` levanta la aplicación con uvicorn en un hilo aparte, para que el notebook siga disponible. En Colab muestra la
interfaz dentro de la salida de la celda, por el proxy de Colab: un enlace a otra pestaña no abrió en la prueba
docente del 27/11/2026. Fuera de Colab imprime la dirección local. Volver a llamar a
`serve` (por ejemplo, después de cambiar `src/app.py`) detiene el servidor anterior. Si el puerto está ocupado
por otro programa, se usa el siguiente libre.

Las fichas del corpus que aparecen en la salida (por ejemplo, en las citas) se pueden abrir en la página: `add_ui`
agrega `GET /ui/sources`, con los identificadores que encuentra en `corpus/` (archivos `.md` y `.txt` por su nombre,
y fragmentos de archivos `.jsonl` por `chunk_id`, `source`, `doc_id` o `id`), y `GET /ui/sources/{id}` con su texto.
Pedido docente del 03/12/2026. Ninguna de las dos rutas es parte del contrato.

Mientras el servidor corre, el servicio vive en su hilo: no lo llamen al mismo tiempo desde el notebook con
`service_client` sobre la misma aplicación.
"""

from __future__ import annotations

import json
import threading
import time
from importlib.resources import files
from pathlib import Path

UI_PATH = "/ui"
SOURCES_PATH = "/ui/sources"
SOURCE_TEXT_LIMIT = 20_000  # caracteres por ficha que muestra la página
_ID_FIELDS = ("chunk_id", "source", "doc_id", "id")
DEFAULT_PORT = 8000
_servers: dict[int, tuple] = {}  # puerto → (servidor de uvicorn, hilo)


def ui_page() -> str:
    """El HTML de la interfaz, incluido en el paquete."""
    return files("curso_ia").joinpath("data", "ui", "index.html").read_text(encoding="utf-8")


def corpus_sources(corpus: str | Path = "corpus") -> dict[str, str]:
    """Identificador → texto de cada ficha de `corpus` (relativo a la carpeta actual), para mostrar las citas.

    Los `.md` y `.txt` se identifican por su nombre sin extensión (`corpus/LEY-ART20.md` → `LEY-ART20`); en los
    `.jsonl`, cada registro con `text` se identifica por sus campos `chunk_id`, `source`, `doc_id` o `id`, y los
    fragmentos de una misma fuente se juntan. Si no hay carpeta `corpus`, devuelve un diccionario vacío.
    """
    folder = Path(corpus)
    if not folder.is_dir():
        return {}
    texts: dict[str, list[str]] = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in (".md", ".txt") and path.stem.lower() != "readme":
            texts.setdefault(path.stem, []).append(path.read_text(encoding="utf-8", errors="replace"))
        elif suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                    continue
                for key in {str(record[field]) for field in _ID_FIELDS if record.get(field) not in (None, "")}:
                    texts.setdefault(key, []).append(record["text"])
    return {key: "\n\n".join(parts)[:SOURCE_TEXT_LIMIT] for key, parts in texts.items()}


def add_ui(app, corpus: str | Path = "corpus"):
    """Agregar `GET /ui` (y `GET /` hacia `/ui`, si no existe) a la aplicación del equipo. Devuelve la aplicación.

    También agrega `GET /ui/sources` y `GET /ui/sources/{id}`, que leen `corpus` en cada consulta.
    """
    from fastapi import HTTPException
    from fastapi.responses import HTMLResponse, RedirectResponse

    paths = {getattr(route, "path", None) for route in app.routes}
    if UI_PATH not in paths:
        page = ui_page()
        app.add_api_route(UI_PATH, lambda: HTMLResponse(page), methods=["GET"], include_in_schema=False)
    if SOURCES_PATH not in paths:
        def list_sources() -> list[str]:
            return sorted(corpus_sources(corpus))

        def read_source(source_id: str) -> dict:
            text = corpus_sources(corpus).get(source_id)  # solo identificadores encontrados: nunca se arma una ruta
            if text is None:
                raise HTTPException(404, f"No hay una ficha {source_id} en {corpus}/.")
            return {"id": source_id, "text": text}

        app.add_api_route(SOURCES_PATH, list_sources, methods=["GET"], include_in_schema=False)
        app.add_api_route(SOURCES_PATH + "/{source_id:path}", read_source, methods=["GET"], include_in_schema=False)
    if "/" not in paths:
        app.add_api_route("/", lambda: RedirectResponse(UI_PATH), methods=["GET"], include_in_schema=False)
    return app


def serve(app, port: int = DEFAULT_PORT, *, height: int = 820, timeout_s: float = 30.0) -> str:
    """Levantar el servicio con la interfaz en `port` y mostrarla. Devuelve la dirección local de la interfaz.

    En Colab la interfaz aparece dentro de la salida de la celda, con `height` píxeles de alto.
    """
    import uvicorn

    stop()  # volver a ejecutar la celda reemplaza el servidor anterior
    port = _free_port(port)
    add_ui(app)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False))
    thread = threading.Thread(target=server.run, name=f"curso-ia-ui-{port}", daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout_s
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError(f"El servidor no pudo partir en el puerto {port}: ¿hay otro programa usándolo?")
        if time.monotonic() > deadline:
            server.should_exit = True
            raise RuntimeError(f"El servidor no respondió en {timeout_s:.0f} s.")
        time.sleep(0.05)
    _servers[port] = (server, thread)
    return _show(port, height)


def _free_port(port: int, tries: int = 20) -> int:
    """El mismo puerto si está libre; si otro programa lo usa, el siguiente libre."""
    import socket

    for candidate in range(port, port + tries):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # como uvicorn: tras reiniciar, el mismo puerto
            try:
                sock.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            if candidate != port:
                print(f"El puerto {port} está ocupado: se usa el {candidate}.")
            return candidate
    raise RuntimeError(f"No hay un puerto libre entre {port} y {port + tries - 1}.")


def stop(port: int | None = None) -> bool:
    """Detener el servidor de `serve` en ese puerto, o todos si no se indica. Devuelve si había alguno."""
    ports = [port] if port is not None else list(_servers)
    stopped = False
    for number in ports:
        entry = _servers.pop(number, None)
        if entry is None:
            continue
        server, thread = entry
        server.should_exit = True
        thread.join(timeout=10)
        stopped = True
    return stopped


def _show(port: int, height: int) -> str:
    local = f"http://127.0.0.1:{port}{UI_PATH}"
    try:
        from google.colab import output  # type: ignore[import-not-found]
    except ImportError:
        print(f"Interfaz: {local}")
        return local
    output.serve_kernel_port_as_iframe(port, path=UI_PATH, height=height)
    return local
