from fastapi.testclient import TestClient
from app.ingest import build_chunks, clean
from app.rag import numbers

C = build_chunks()

def test_all_documents_indexed(): assert len({c["doc"] for c in C}) == 6
def test_rupee_fixed(): assert not any("■" in c["text"] for c in C)
def test_bad_faq_refs_removed(): assert not any("[Ref" in c["text"] for c in C if c["section"].startswith("FAQ"))
def test_faqs_deduplicated(): assert sum(c["section"].startswith("FAQ") for c in C) < 100
def test_numbers(): assert numbers("₹1,00,000 at 3.49%.") == {"100000", "3.49"}
def test_pdf_cid_artifact_is_cleaned():
    assert clean("(cid:127) 1,000") == "₹ 1,000"


def test_health_endpoint():
    from app.main import app
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["chunks"] == len(C)


def test_chat_fallback_contract():
    from app.main import app
    response = TestClient(app).post("/api/chat", json={"question": "What is the minimum FD deposit?", "history": []})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"search_only", "grounded", "verify", "not_found"}
    assert "answer" in body and "sources" in body
