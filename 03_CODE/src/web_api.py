import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from pydantic import BaseModel, Field, field_validator
from dataset_tools.quran_metadata import load_quran_corpus
from rag.rag_pipeline import answer_question_structured

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parents[1]
INDEX_HTML = SRC_DIR / "static" / "index.html"
BENCHMARK_RESULTS_PATH = ROOT_DIR / "05_DATASETS" / "rag_evaluation_results.json"

app = FastAPI(
    title="Multilingual Quran QA API",
    description="Respectful citation-grounded Quran Question Answering (Arabic, English, French).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    lang: str = "en"
    source: str = Field(default="quran", pattern="^quran$")
    top_k: int = Field(default=5, ge=1, le=10)
    @field_validator("lang")
    @classmethod
    def validate_language(cls, value: str) -> str:
        if value not in {"en", "ar", "fr"}:
            raise ValueError("Language must be en, ar, or fr.")
        return value
    
    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question cannot be empty or whitespace.")
        return value

@app.get("/")
def serve_ui():
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="UI index.html not found.")
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health():
    try:
        dataset, _ = load_quran_corpus()
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Quran corpus is unavailable.",
        )

    return {
        "status": "ok",
        "corpus": "quran_multilingual",
        "verses_count": len(dataset),
        "languages": ["arabic", "english", "french"],
    }

@app.post("/ask")
def ask(req: AskRequest):
    try:
        result = answer_question_structured(
            question=req.question,
            language=req.lang,
            top_k=req.top_k,
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your question.",
        )

    return result

@app.get("/api/benchmark")
def get_benchmark_results():
    if not BENCHMARK_RESULTS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Saved benchmark results not found. Run evaluate_rag_e2e.py first.",
        )

    try:
        with open(BENCHMARK_RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Benchmark results file contains invalid JSON.",
        )
    except OSError:
        raise HTTPException(
            status_code=500,
            detail="Unable to read benchmark results file.",
        )
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_api:app", host="127.0.0.1", port=8000, reload=False)
