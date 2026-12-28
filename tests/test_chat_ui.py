from fastapi.testclient import TestClient

from src.api.main import app


def test_root_serves_chat_page_that_calls_query_api():
    r = TestClient(app).get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/api/v1/query" in r.text
