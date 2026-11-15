"""FastAPI backend.   Run:  uvicorn backend.main:app --port 8000"""
import os
import tempfile
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from clauseguard.engine import get_engine
from clauseguard.extract import extract_text
from clauseguard.rag import Answerer, DocIndex
from clauseguard.report import build_pdf

app = FastAPI(title="ClauseGuard API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DOCS = {}                 # doc_id -> {filename, clauses, index}
ANSWERER = Answerer()
ALLOWED = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg"}


class AskRequest(BaseModel):
    doc_id: str
    question: str
    k: int = 3


@app.get("/health")
def health():
    return {"ok": True, "models": get_engine().status()}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), simplify: bool = Form(True)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Unsupported file type {ext or '(none)'}")
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(await file.read())
    try:
        text = extract_text(tmp.name)
    except Exception as e:
        raise HTTPException(422, str(e))
    finally:
        os.unlink(tmp.name)

    clauses = get_engine().analyse(text, simplify=simplify)
    if not clauses:
        raise HTTPException(422, "No clauses could be found in this document.")
    doc_id = uuid.uuid4().hex[:10]
    DOCS[doc_id] = {"filename": file.filename, "clauses": clauses, "index": None}
    counts = {l: sum(c["risk"] == l for c in clauses) for l in ("high", "medium", "low")}
    return {"doc_id": doc_id, "filename": file.filename, "summary": counts, "clauses": clauses}


@app.post("/ask")
def ask(req: AskRequest):
    doc = DOCS.get(req.doc_id)
    if not doc:
        raise HTTPException(404, "Unknown document. Upload it again.")
    if doc["index"] is None:
        doc["index"] = DocIndex(doc["clauses"])
    hits = doc["index"].search(req.question, k=req.k)
    return {"answer": ANSWERER.answer(req.question, hits),
            "retrieval": doc["index"].mode,
            "sources": [{"id": h["id"], "text": h["text"], "score": h["score"]} for h in hits]}


@app.get("/report/{doc_id}")
def report(doc_id: str):
    doc = DOCS.get(doc_id)
    if not doc:
        raise HTTPException(404, "Unknown document.")
    pdf = build_pdf(doc["filename"], doc["clauses"])
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="clauseguard_report.pdf"'})
