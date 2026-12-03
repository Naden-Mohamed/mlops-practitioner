import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from prodml.api.middleware import CorrelationIDMiddleware
from prodml.config.logging_conf import get_correlation_id


@pytest.fixture
def client():
    app = FastAPI()
    app.add_middleware(CorrelationIDMiddleware)

    @app.get("/ok")
    def ok():
        return {"cid": get_correlation_id()}

    @app.get("/boom")
    def boom():
        raise RuntimeError("x")

    return TestClient(
        app, raise_server_exceptions=False
    )  # lets us see the 500 instead of re-raising


def test_generates_id_when_missing(client):
    r = client.get("/ok")
    assert r.headers["x-request-id"] == r.json()["cid"]


def test_propagates_valid_client_id(client):
    r = client.get("/ok", headers={"X-Request-ID": "client-abc-12345"})
    assert r.headers["x-request-id"] == "client-abc-12345"


def test_replaces_invalid_client_id(client):
    r = client.get("/ok", headers={"X-Request-ID": "bad id with spaces"})
    assert r.headers["x-request-id"] != "bad id with spaces"


def test_500_keeps_header_and_body_id(client):
    r = client.get("/boom", headers={"X-Request-ID": "client-abc-12345"})
    assert r.status_code == 500
    assert r.headers["x-request-id"] == "client-abc-12345"
    assert r.json()["correlation_id"] == "client-abc-12345"


def test_context_is_reset_after_request(client):
    client.get("/ok")
    assert get_correlation_id() is None
