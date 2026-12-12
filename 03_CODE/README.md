# Multilingual Quran Question-Answering System (RAG)

A respectful, citation-grounded Question-Answering (QA) system over the **Holy Quran** (6,236 verses across **Arabic**, **English**, and **French**) built with **BGE-M3**, **ChromaDB**, **LangChain**, **Ollama (`qwen2.5:3b`)**, and **FastAPI**.

The system retrieves the top-5 most relevant verses, answers **only** from the retrieved text with exact `[surah:ayah]` citations, displays verbatim text from the verified Tanzil database, and refuses out-of-corpus questions, religious rulings (*fatwa*), or theological interpretations (*tafsir*).

---

## Group Members

| Name | Role |
| :--- | :--- |
| *Boudjatit Hichem* | *Dataset, Embeddings & Retrieval* |
| *Chiheb Abiza* | *RAG Pipeline, Guardrails & Evaluation* |
| *Zerari Aissa Yakoub* | *Web Interface (FastAPI) & Documentation* |

> *Update the table above with your actual group member names.*

---

## Project Structure (`03_CODE`)

```text
03_CODE/
├── README.md
├── requirements.txt
└── src/
    ├── web_api.py                          # FastAPI backend serving the custom web UI
    ├── static/
    │   └── index.html                      # Trilingual (EN/AR/FR) RTL/LTR web interface
    ├── dataset_tools/
    │   ├── build_multilingual_dataset.py   # Merges Tanzil XMLs into quran_multilingual.json
    │   └── quran_metadata.py               # Loads 6,236 verses + 114 Surah names
    ├── embeddings/
    │   ├── bge_embeddings.py               # Shared BGE-M3 singleton (with offline fallback)
    │   ├── generate_bge_embeddings.py      # Generates dense embeddings (.npy)
    │   └── build_normalized_sparse_embeddings.py  # Generates normalized Arabic sparse (.npz)
    ├── database/
    │   └── build_chroma_db.py              # Builds ChromaDB collections (AR, EN, FR)
    ├── retrieval/
    │   ├── arabic_hybrid.py                # 3-way Arabic RRF (Dense + Sparse + Light-Stemmed BM25)
    │   ├── latin_bm25.py                   # Boilerplate-cleaned BM25 for English & French
    │   └── langchain_retrieval.py          # Unified trilingual retrieve_verses()
    ├── rag/
    │   └── rag_pipeline.py                 # Refusal guardrails, citation selection & DB hydration
    └── evaluation/
        ├── qa_benchmark_51.json            # 51-question benchmark (AR/EN/FR + refusals)
        ├── evaluate_arabic_methods.py      # Arabic retrieval ablation (Dense vs Sparse vs BM25 vs 3-Way)
        └── evaluate_rag_e2e.py             # End-to-end RAG evaluation (Hit@5, Accuracy, Refusal Rate)
```

## Code Documentation

The production Python modules under `src/` include a docstring for each
function, method, and class. These docstrings describe the component's purpose,
inputs, outputs, and important behavior where relevant. This coverage includes
the API, dataset tools, embeddings, database builder, RAG pipeline, and
retrieval modules. Test files, diagnostics, and one-off evaluation scripts are
outside this documentation pass.

---

## Dependencies

All Python dependencies are listed in [requirements.txt](requirements.txt):

- **Embeddings & Retrieval:** `FlagEmbedding`, `numpy`, `scipy`, `chromadb`
- **LLM & Orchestration:** `ollama`, `langchain`, `langchain-community`, `langchain-huggingface`, `langchain-chroma`, `langchain-ollama`
- **Web & API:** `fastapi`, `uvicorn`, `pydantic`

---

## Installation Instructions

### 1. Prerequisites
- **Python 3.12+**
- **Ollama** installed and running locally:
  ```bash
  ollama pull qwen2.5:3b
  ```

### 2. Create Virtual Environment & Install Dependencies
From the repository root (`PROJECT_10_Question_Answering_on_the_Quran_or_Hadith`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r 03_CODE/requirements.txt
```

### 3. (Optional) Rebuild Dataset, Embeddings, and ChromaDB
The prebuilt `05_DATASETS/quran_multilingual.json`, `05_DATASETS/bge_m3/`, and `05_DATASETS/chroma_db/` are already included. If you need to regenerate them from the Tanzil XML files:

```powershell
python 03_CODE/src/dataset_tools/build_multilingual_dataset.py
python 03_CODE/src/embeddings/generate_bge_embeddings.py
python 03_CODE/src/embeddings/build_normalized_sparse_embeddings.py
python 03_CODE/src/database/build_chroma_db.py
```

---

## Commands to Run

Run all commands from the repository root (`PROJECT_10_Question_Answering_on_the_Quran_or_Hadith`) with `PYTHONPATH=03_CODE/src`:

### 1. Web Interface (FastAPI + Custom Trilingual UI)
```powershell
$env:PYTHONPATH = "03_CODE/src"
.\.venv\Scripts\uvicorn.exe web_api:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

### 2. Interactive CLI Mode
```powershell
$env:PYTHONPATH = "03_CODE/src"
.\.venv\Scripts\python.exe 03_CODE/src/rag/rag_pipeline.py
```

### 3. Run Evaluations
```powershell
# Arabic retrieval ablation (Dense vs Normalized Sparse vs BM25 vs 3-Way Hybrid)
.\.venv\Scripts\python.exe 03_CODE/src/evaluation/evaluate_arabic_methods.py

# Full 51-question end-to-end RAG evaluation (requires Ollama running)
.\.venv\Scripts\python.exe 03_CODE/src/evaluation/evaluate_rag_e2e.py
```
