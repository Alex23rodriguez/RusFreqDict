"""The API and the dashboard, combined the way they are deployed."""

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture(scope="module")
def client():
    with TestClient(main.build_app()) as client:
        yield client


def test_the_api_is_not_hidden_by_the_dashboard(client):
    assert client.get("/api/freq", params={"words": "дом"}).json()[0]["lemma"] == "дом"
    assert client.get("/api/top", params={"limit": 1}).json()
    found = client.post("/api/lookup", json={"words": ["счастья"]}).json()
    assert found[0]["lemma"] == "счастье"


def test_the_dashboard_is_at_the_root(client):
    page = client.get("/")
    assert page.status_code == 200 and "<title>Streamlit" in page.text
