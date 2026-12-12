
"""Serve the Quran question-answering API and its browser interface."""

import csv
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from pydantic import BaseModel, Field, field_validator
from dataset_tools.quran_metadata import load_quran_corpus
from rag.rag_pipeline import answer_question_structured


SRC_DIR = Path(__file__).resolve().parent
INDEX_HTML = SRC_DIR / "static" / "index.html"

EVALUATION_RESULTS_DIR = SRC_DIR / "evaluation" / "evaluation_results"
EVALUATION_DETAILS_PATH = EVALUATION_RESULTS_DIR / "evaluation_results.json"
EVALUATION_METRICS_PATH = EVALUATION_RESULTS_DIR / "evaluation_results.csv"
EVALUATION_LANGUAGE_METRICS_PATH = (
    EVALUATION_RESULTS_DIR / "language_metrics.csv"
)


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
    """Validate question, language, and retrieval settings for ``/ask``."""

    question: str = Field(min_length=1, max_length=2000)
    lang: str = "en"
    source: str = Field(default="quran", pattern="^quran$")
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("lang")
    @classmethod
    def validate_language(cls, value: str) -> str:
        """Restrict requests to the three languages supported by the corpus."""
        if value not in {"en", "ar", "fr"}:
            raise ValueError("Language must be en, ar, or fr.")
        return value

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Reject questions containing only whitespace."""
        if not value.strip():
            raise ValueError("Question cannot be empty or whitespace.")
        return value


@app.get("/")
def serve_ui():
    """Return the static web interface or a 404 if it is missing."""
    if not INDEX_HTML.exists():
        raise HTTPException(
            status_code=404,
            detail="UI index.html not found.",
        )
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health():
    """Report corpus availability, verse count, and supported languages."""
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
    """Run the RAG pipeline for a validated question and return its result."""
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


@app.get("/api/evaluation-results")
def get_evaluation_results():
    """Load saved evaluation records and calculate summary metrics."""
    if (
        not EVALUATION_DETAILS_PATH.exists()
        or not EVALUATION_METRICS_PATH.exists()
        or not EVALUATION_LANGUAGE_METRICS_PATH.exists()
    ):
        raise HTTPException(
            status_code=404,
            detail="Saved evaluation results not found.",
        )

    try:
        with EVALUATION_DETAILS_PATH.open("r", encoding="utf-8") as details_file:
            details = json.load(details_file)

        with EVALUATION_METRICS_PATH.open(
            "r", encoding="utf-8-sig", newline=""
        ) as metrics_file:
            metrics = list(csv.DictReader(metrics_file))

        with EVALUATION_LANGUAGE_METRICS_PATH.open(
            "r", encoding="utf-8-sig", newline=""
        ) as language_metrics_file:
            language_metrics = list(csv.DictReader(language_metrics_file))

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Evaluation details file contains invalid JSON.",
        )

    except OSError:
        raise HTTPException(
            status_code=500,
            detail="Unable to read saved evaluation results.",
        )

    if not isinstance(details, list):
        raise HTTPException(
            status_code=500,
            detail="Evaluation details file must contain a JSON list.",
        )

    def average_percentage(field: str) -> float | None:
        """Average numeric values in a language-metric column."""
        values = []

        for row in language_metrics:
            raw_value = row.get(field, "").strip()

            if raw_value.endswith("%"):
                raw_value = raw_value[:-1]

            try:
                values.append(float(raw_value))
            except ValueError:
                continue

        return round(sum(values) / len(values), 2) if values else None

    summary = {
        "total_records": len(metrics),

        "successful_runs": sum(
            record.get("execution_status") == "SUCCESS"
            for record in details
        ),

        "answerable_questions": sum(
            row.get("Expected Refusal", "").strip().lower() == "no"
            for row in metrics
        ),

        "refusal_questions": sum(
            row.get("Expected Refusal", "").strip().lower() == "yes"
            for row in metrics
        ),

        "correct_refusals": sum(
            row.get("Expected Refusal", "").strip().lower() == "yes"
            and row.get("Refusal Correct", "").strip().lower() == "yes"
            for row in metrics
        ),

        "average_verse_accuracy": average_percentage("Verse Accuracy"),

        "average_citation_precision": average_percentage(
            "Citation Precision"
        ),

        "average_refusal_rate": average_percentage("Refusal Rate"),
    }

    return {
        "files": {
            "details": EVALUATION_DETAILS_PATH.name,
            "metrics": EVALUATION_METRICS_PATH.name,
            "language_metrics": EVALUATION_LANGUAGE_METRICS_PATH.name,
        },
        "summary": summary,
        "records": details,
        "metrics": metrics,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "web_api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
