"""The API and the dashboard, combined the way they are deployed."""

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import main
from auth import PasswordMiddleware


@pytest.fixture(scope="module")
def client():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("APP_PASSWORD", "пароль")
        app = main.build_app()
        with TestClient(app) as client:
            yield client


@pytest.fixture(autouse=True)
def logged_out(client):
    client.cookies.clear()


OUTSIDE = {"X-Forwarded-For": "203.0.113.9", "X-Forwarded-Proto": "https"}
LOGIN = ("me", "пароль".encode())


def test_the_api_is_not_hidden_by_the_dashboard(client):
    assert client.get("/api/freq", params={"words": "дом"}).json()[0]["lemma"] == "дом"
    assert client.get("/api/top", params={"limit": 1}).json()
    found = client.post("/api/lookup", json={"words": ["счастья"]}).json()
    assert found[0]["lemma"] == "счастье"


def test_the_dashboard_is_at_the_root(client):
    page = client.get("/", auth=LOGIN)
    assert page.status_code == 200 and "<title>Streamlit" in page.text


def test_everything_from_outside_needs_the_password(client):
    for path in ("/", "/api/top", "/_stcore/health", "/_stcore/host-config"):
        assert client.get(path, headers=OUTSIDE).status_code == 401
        assert client.get(path, headers=OUTSIDE, auth=("me", "wrong")).status_code == 401
    assert client.post("/api/lookup", json={"words": ["дом"]}, headers=OUTSIDE).status_code == 401
    for bad in ("Basic", "Basic %%%", "Bearer x", "Basic bWU="):
        assert client.get("/", headers=OUTSIDE | {"Authorization": bad}).status_code == 401
    assert client.get("/").status_code == 401  # only the API is open inside the server


def test_the_password_sets_a_cookie_that_is_enough(client):
    first = client.get("/api/top", headers=OUTSIDE, auth=LOGIN)
    cookie = first.headers["set-cookie"]
    assert first.status_code == 200
    assert all(part in cookie for part in ("HttpOnly", "SameSite=Lax", "Secure"))
    value = cookie.split(";")[0]
    assert client.get("/", headers=OUTSIDE | {"Cookie": value}).status_code == 200
    assert client.get("/", headers=OUTSIDE | {"Cookie": value + "0"}).status_code == 401


def test_the_websocket_needs_the_cookie(client):
    path = "/_stcore/stream"
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(path):
        pass
    value = client.get("/", auth=LOGIN).headers["set-cookie"].split(";")[0]
    with client.websocket_connect(path, headers={"Cookie": value}):
        pass


def test_without_a_password_only_the_inside_api_works():
    client = TestClient(PasswordMiddleware(main.api_app, ""))
    assert client.get("/", auth=("me", "")).status_code == 503
    assert client.get("/api/top", headers=OUTSIDE).status_code == 503
    assert client.get("/api/top", params={"limit": 1}).status_code == 200
