import pytest
from fastapi.testclient import TestClient

from rag_chatbot.api.app import create_app
from tests.conftest import SAMPLE_DIR


@pytest.fixture
def client(service, settings):
    return TestClient(create_app(service, settings))


def _upload(client, name="acme_employee_handbook.pdf", **kw):
    data = (SAMPLE_DIR / name).read_bytes()
    return client.post("/documents", files={"file": (name, data, "application/pdf")}, **kw)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_upload_list_chat_delete_flow(client):
    r = _upload(client)
    assert r.status_code == 201
    doc_id = r.json()["doc_id"]
    assert client.get("/documents").json()[0]["filename"] == "acme_employee_handbook.pdf"

    chat = client.post(
        "/chat", json={"question": "How many days of sick leave?", "session_id": "a"}
    )
    assert chat.status_code == 200
    body = chat.json()
    assert body["citations"][0]["page"] == 2

    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_rejects_bad_upload_and_bad_input(client):
    r = client.post("/documents", files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 422
    assert client.post("/chat", json={"question": "x"}).status_code == 422
    assert client.post("/compare", json={"doc_ids": ["a"], "aspect": "zz"}).status_code == 422


def test_api_key_enforced(service, settings):
    secured = settings.model_validate({**settings.model_dump(), "api_key": "s3cret"})
    c = TestClient(create_app(service, secured))
    assert c.get("/documents").status_code == 401
    assert c.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/documents", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert c.get("/health").status_code == 200  # health stays open for probes
