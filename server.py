"""
TutorBot AI — FastAPI backend
"""
import logging
import os
import sys
import shutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rag.pipeline import RAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="TutorBot AI")

pipeline: RAGPipeline | None = None
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.on_event("startup")
async def startup():
    global pipeline
    try:
        pipeline = RAGPipeline()
        logger.info("Pipeline RAG initialisé.")
    except Exception as e:
        logger.error(f"Erreur d'initialisation du pipeline : {e}")


# ── Models ────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/api/status")
async def status():
    if pipeline is None:
        return {"ready": False, "message": "Pipeline non initialisé."}
    files = pipeline.get_indexed_files()
    return {
        "ready": True,
        "message": f"Prêt — {len(files)} fichier(s) indexé(s)" if files else "Prêt — aucun document indexé",
        "file_count": len(files),
    }


@app.get("/api/files")
async def get_files():
    if pipeline is None:
        return {"files": []}
    return {"files": pipeline.get_indexed_files()}


@app.post("/api/index")
async def index_documents(files: list[UploadFile] = File(...)):
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Pipeline non initialisé.")
    if not files:
        raise HTTPException(status_code=400, detail="Aucun fichier fourni.")

    saved_paths = []
    try:
        for upload in files:
            dest = os.path.join(UPLOAD_DIR, upload.filename)
            with open(dest, "wb") as f:
                shutil.copyfileobj(upload.file, f)
            saved_paths.append(dest)

        msg = pipeline.index_documents(saved_paths)
        return {
            "success": True,
            "message": msg,
            "files": pipeline.get_indexed_files(),
        }
    except Exception as e:
        logger.error(f"Erreur indexation : {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Pipeline non initialisé.")
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question vide.")
    if not pipeline.get_indexed_files():
        return {
            "answer": "Aucun document indexé. Uploadez et indexez d'abord vos documents de cours.",
            "sources": [],
        }
    try:
        result = pipeline.ask(req.question)
        return {"answer": result["answer"], "sources": result.get("sources", [])}
    except Exception as e:
        logger.error(f"Erreur chat : {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/quiz")
async def quiz(count: int = 10):
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Pipeline non initialisé.")
    if not pipeline.get_indexed_files():
        raise HTTPException(status_code=400, detail="Aucun document indexé.")
    try:
        questions = pipeline.generate_quiz(count=count)
        return {"questions": questions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/flashcards")
async def flashcards(count: int = 15):
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Pipeline non initialisé.")
    if not pipeline.get_indexed_files():
        raise HTTPException(status_code=400, detail="Aucun document indexé.")
    try:
        cards = pipeline.generate_flashcards(count=count)
        return {"cards": cards}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/reset")
async def reset():
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Pipeline non initialisé.")
    try:
        pipeline.reset()
        for f in os.listdir(UPLOAD_DIR):
            fp = os.path.join(UPLOAD_DIR, f)
            if os.path.isfile(fp):
                os.remove(fp)
        return {"success": True, "message": "Base et mémoire réinitialisées."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Static files ──────────────────────────────────────────────────────────────
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))
