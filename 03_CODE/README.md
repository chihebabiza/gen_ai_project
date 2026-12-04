# Quran QA Web Application

The browser interface is served by FastAPI from `src/static/index.html`. There is no separate CLI or Gradio app.

## Run locally

1. Install the packages from this directory:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Ensure the Quran dataset, Chroma database, and BGE-M3 embedding files are present under `05_DATASETS`. Start Ollama and make sure the `qwen2.5:3b` model is available.

3. From `03_CODE\src`, start the web server:

   ```powershell
   uvicorn web_api:app --host 127.0.0.1 --port 8000
   ```

4. Open <http://127.0.0.1:8000> in a browser. The API health check is at `/api/health`.
