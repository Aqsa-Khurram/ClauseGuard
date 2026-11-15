from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def _upload():
    with open("data/samples/rental_sample.txt", "rb") as f:
        return client.post("/analyze", files={"file": ("rental.txt", f)}, data={"simplify": "false"}).json()


def test_health():
    assert client.get("/health").json()["ok"]


def test_analyze_ask_report():
    d = _upload()
    assert len(d["clauses"]) >= 7 and d["summary"]["high"] >= 1
    a = client.post("/ask", json={"doc_id": d["doc_id"], "question": "Can I be evicted without warning?"}).json()
    assert a["sources"] and "evict" in a["sources"][0]["text"].lower()
    r = client.get(f"/report/{d['doc_id']}")
    assert r.status_code == 200 and r.content[:4] == b"%PDF"


def test_bad_file_type():
    r = client.post("/analyze", files={"file": ("x.exe", b"abc")})
    assert r.status_code == 400
