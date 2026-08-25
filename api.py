"""
api.py
-------
FastAPI backend for the Personal AI Learning Assistant.

Exposes the same RAG + quiz functionality as the Streamlit app, but as REST
endpoints — useful for programmatic access, integration with other frontends,
or just to demonstrate backend API design skills separately from the UI.

Run:
    uvicorn api:app --reload --port 8000

Then visit http://localhost:8000/docs for interactive Swagger UI.
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from rag_engine import RAGEngine
from quiz_generator import QuizGenerator

load_dotenv()

# ---------- App state ----------
# Simple module-level state instead of a DB/session store — fine for a
# single-user personal tool. For multi-user, you'd key this by user/session id.

state = {"engine": None, "quiz_gen": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialize the RAG engine once (loading the embedding model is
    # slow, so we do it once at process start, not per-request).
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set. Add it to your .env file.")
    engine = RAGEngine(groq_api_key=api_key)
    state["engine"] = engine
    state["quiz_gen"] = QuizGenerator(engine)
    yield
    # Shutdown: nothing to clean up explicitly; Chroma persists to disk already.


app = FastAPI(
    title="AI Learning Assistant API",
    description="RAG-based Q&A and quiz generation over your own study material.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: open for local development. Lock this down to specific origins before
# exposing this publicly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_engine() -> RAGEngine:
    if state["engine"] is None:
        raise HTTPException(status_code=503, detail="Engine not initialized yet.")
    return state["engine"]


def get_quiz_gen() -> QuizGenerator:
    if state["quiz_gen"] is None:
        raise HTTPException(status_code=503, detail="Quiz generator not initialized yet.")
    return state["quiz_gen"]


# ---------- Request/response schemas ----------

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask about ingested material")
    k: int = Field(4, ge=1, le=10, description="Number of chunks to retrieve")


class SourceSnippet(BaseModel):
    source: str
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceSnippet]


class IngestResponse(BaseModel):
    filename: str
    chunks_added: int


class StatsResponse(BaseModel):
    total_chunks: int


class QuizRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    num_questions: int = Field(5, ge=2, le=10)


class QuizQuestion(BaseModel):
    question: str
    options: List[str]
    correct_index: int
    explanation: str


class QuizResponse(BaseModel):
    questions: List[QuizQuestion]


class GradeRequest(BaseModel):
    quiz: List[QuizQuestion]
    answers: List[Optional[int]] = Field(
        ..., description="User's selected option index per question, in order"
    )


class GradeResponse(BaseModel):
    score: int
    total: int
    percentage: float
    breakdown: List[dict]


# ---------- Endpoints ----------

@app.get("/health", tags=["meta"])
def health_check():
    """Simple liveness check — used by Docker HEALTHCHECK / load balancers."""
    return {"status": "ok"}


@app.get("/stats", response_model=StatsResponse, tags=["meta"])
def get_stats():
    engine = get_engine()
    return StatsResponse(total_chunks=engine.doc_count())


@app.post("/ingest", response_model=IngestResponse, tags=["documents"])
async def ingest_document(file: UploadFile = File(...)):
    """Upload and ingest a PDF or TXT file into the vector store."""
    engine = get_engine()

    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".pdf", ".txt"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{suffix}'. Only .pdf and .txt are supported.",
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        num_chunks = engine.ingest_file(tmp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")
    finally:
        os.unlink(tmp_path)

    return IngestResponse(filename=file.filename, chunks_added=num_chunks)


@app.delete("/documents", tags=["documents"])
def clear_documents():
    """Wipe all ingested documents from the vector store."""
    engine = get_engine()
    engine.clear_collection()
    return {"status": "cleared"}


@app.post("/ask", response_model=AskResponse, tags=["qa"])
def ask_question(req: AskRequest):
    """Ask a question grounded in the ingested study material."""
    engine = get_engine()

    if engine.doc_count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested yet. POST a file to /ingest first.",
        )

    result = engine.answer_question(req.question, k=req.k)
    sources = [SourceSnippet(**s) for s in result["sources"]]
    return AskResponse(answer=result["answer"], sources=sources)


@app.post("/quiz/generate", response_model=QuizResponse, tags=["quiz"])
def generate_quiz(req: QuizRequest):
    """Generate a multiple-choice quiz on a topic, grounded in ingested material."""
    engine = get_engine()
    quiz_gen = get_quiz_gen()

    if engine.doc_count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested yet. POST a file to /ingest first.",
        )

    try:
        quiz = quiz_gen.generate_quiz(req.topic, num_questions=req.num_questions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Quiz generation failed: {e}")

    if not quiz:
        raise HTTPException(
            status_code=422,
            detail="Could not generate a quiz for this topic from the ingested material.",
        )

    return QuizResponse(questions=[QuizQuestion(**q) for q in quiz])


@app.post("/quiz/grade", response_model=GradeResponse, tags=["quiz"])
def grade_quiz(req: GradeRequest):
    """Auto-grade a submitted quiz given the user's selected answers."""
    quiz_dicts = [q.model_dump() for q in req.quiz]
    result = QuizGenerator.grade(quiz_dicts, req.answers)
    return GradeResponse(**result)
