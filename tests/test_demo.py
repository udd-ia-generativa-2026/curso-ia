"""Interfaz de la demostración: la página se agrega sin tocar el contrato y el servidor parte, responde y se detiene."""

from __future__ import annotations

import socket

import httpx
import pytest

from curso_ia import load_config
from curso_ia.demo import SCOPES_PATH, SOURCES_PATH, UI_PATH, add_ui, corpus_sources, scope_data, serve, stop, ui_page
from curso_ia.service import create_app, service_client
from curso_ia.service_example import pacifico_sur


@pytest.fixture
def app(tmp_path):
    config = load_config(tmp_path, env={"CURSO_MODE": "simulated"})
    return create_app(pacifico_sur(), config=config, trace_path=None)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_page_uses_only_the_contract_and_never_injects_html():
    page = ui_page()
    for path in ("/schema", "/health", "/agent/run", "trace_url"):
        assert path in page
    assert "innerHTML" not in page  # todo lo que viene del servicio se muestra como texto


async def test_add_ui_keeps_the_contract(app):
    add_ui(add_ui(app))  # dos veces no duplica las rutas
    assert sum(getattr(route, "path", None) == UI_PATH for route in app.routes) == 1
    async with service_client(app) as client:
        page = await client.get(UI_PATH)
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        root = await client.get("/", follow_redirects=False)
        assert root.status_code in (302, 307) and root.headers["location"] == UI_PATH
        assert (await client.get("/schema")).json()["project"] == "pacifico-sur"
        assert UI_PATH not in (await client.get("/openapi.json")).json()["paths"]


def test_serve_answers_over_http_and_restarts_on_the_same_port(app, tmp_path, capsys):
    port = free_port()
    try:
        url = serve(app, port=port)
        assert url == f"http://127.0.0.1:{port}{UI_PATH}"
        assert httpx.get(url).status_code == 200
        body = httpx.post(f"http://127.0.0.1:{port}/agent/run", timeout=30,
                          json={"goal": "Reserva LM2XE9: quiero cambiar mi vuelo al lunes 16.", "scope": "P05"}).json()
        assert body["status"] == "pending_approval"
        # Volver a llamar a serve (por ejemplo, después de cambiar app.py) reemplaza el servidor anterior.
        other = create_app(pacifico_sur(), config=load_config(tmp_path, env={"CURSO_MODE": "simulated"}), trace_path=None)
        serve(other, port=port)
        assert httpx.get(f"http://127.0.0.1:{port}/health").json()["status"] == "ok"
    finally:
        assert stop(port)
    assert not stop(port)
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"http://127.0.0.1:{port}/health")


def test_corpus_sources_reads_files_by_name_and_jsonl_by_id(tmp_path):
    corpus = tmp_path / "corpus"
    (corpus / "textos").mkdir(parents=True)
    (corpus / "LEY-ART20.md").write_text("Artículo 20: reparación, reposición o devolución.", encoding="utf-8")
    (corpus / "README.md").write_text("No es una ficha.", encoding="utf-8")
    (corpus / "textos" / "admision.txt").write_text("Requisitos de admisión.", encoding="utf-8")
    (corpus / "chunks.jsonl").write_text(
        '{"chunk_id": "c-1", "source": "aranceles", "text": "Primera parte."}\n'
        'no es JSON\n'
        '{"chunk_id": "c-2", "source": "aranceles", "text": "Segunda parte."}\n', encoding="utf-8")
    sources = corpus_sources(corpus)
    assert sources["LEY-ART20"].startswith("Artículo 20")
    assert sources["admision"] == "Requisitos de admisión."
    assert sources["c-2"] == "Segunda parte."
    assert sources["aranceles"] == "Primera parte.\n\nSegunda parte."
    assert "README" not in sources
    assert corpus_sources(tmp_path / "no-existe") == {}


async def test_sources_routes_show_corpus_text_outside_the_contract(app, tmp_path, monkeypatch):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "LEY-ART21.md").write_text("Seis meses desde la recepción.", encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # en Colab, la carpeta del notebook
    add_ui(app)
    async with service_client(app) as client:
        assert (await client.get(SOURCES_PATH)).json() == ["LEY-ART21"]
        assert (await client.get(SOURCES_PATH + "/LEY-ART21")).json()["text"] == "Seis meses desde la recepción."
        assert (await client.get(SOURCES_PATH + "/../pyproject")).status_code == 404
        assert (await client.get(SOURCES_PATH + "/NO-EXISTE")).status_code == 404
        assert not any(path.startswith(SOURCES_PATH) for path in (await client.get("/openapi.json")).json()["paths"])


def test_scope_data_groups_module_records_by_scope(tmp_path):
    import sys
    import types
    from dataclasses import dataclass

    module = types.ModuleType("fake_team_app")
    module.SCOPES = ["TIENDA_A", "TIENDA_B"]
    module.ORDERS = [{"order_id": "PED-1", "scope": "TIENDA_A", "claim": "x" * 300},
                     {"order_id": "PED-2", "scope": "TIENDA_B", "claim": "no enciende"}]
    module.DOCUMENT_SCOPES = {"comun.md": None, "solo-b.md": "TIENDA_B"}
    module._PRIVATE = [{"scope": "TIENDA_A"}]

    @dataclass
    class ScopedData:
        scope: str

    ScopedData.__module__ = module.__name__
    sys.modules[module.__name__] = module
    try:
        project = types.SimpleNamespace(scopes=module.SCOPES, deps=ScopedData)
        data = scope_data(project)
    finally:
        del sys.modules[module.__name__]
    assert [r["order_id"] for r in data["TIENDA_A"]["ORDERS"]] == ["PED-1"]
    assert len(data["TIENDA_A"]["ORDERS"][0]["claim"]) == 120  # recortado para la barra lateral
    assert data["TIENDA_B"]["DOCUMENT_SCOPES"] == [{"id": "solo-b.md"}]
    assert data["TIENDA_A"]["DOCUMENT_SCOPES (comunes)"] == [{"id": "comun.md"}]
    assert "_PRIVATE" not in data["TIENDA_A"]


async def test_scopes_route_is_outside_the_contract(app):
    add_ui(app)
    async with service_client(app) as client:
        data = (await client.get(SCOPES_PATH)).json()
        assert set(data) == set((await client.get("/schema")).json()["scopes"])
        assert SCOPES_PATH not in (await client.get("/openapi.json")).json()["paths"]
