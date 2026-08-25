# 📚 Personal AI Learning Assistant

A RAG (Retrieval-Augmented Generation) chatbot that answers questions from your own
notes, PDFs, and textbooks — with a bonus quiz-generation + auto-grading mode.

## Architecture

```
 Upload PDF/TXT  →  Chunk (LangChain splitter)  →  Embed (local, sentence-transformers)
        │                                                        │
        │                                                        ▼
        │                                              ChromaDB (persisted locally)
        │                                                        │
 User Question  ─────────────────────►  Similarity Search  ◄─────┘
        │                                        │
        │                                        ▼
        │                          Retrieved chunks + question
        │                                        │
        │                                        ▼
        └───────────────────────►  Groq LLM (llama-3.1-8b-instant)  →  Grounded answer
```

`app.py` (Streamlit) drives everything directly through `rag_engine.py` — there's no
separate backend service; it's a single process for simplicity at this scale.

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` — runs locally, no API
  key or cost, fast enough for a personal-scale knowledge base.
- **Vector store**: ChromaDB, persisted to disk (`chroma_db/`), so your ingested
  notes survive between runs.
- **LLM**: Groq's `llama-3.1-8b-instant` — free tier, very fast inference. Swap the
  model name in `rag_engine.py` if you want a different Groq-hosted model.

## FastAPI backend (REST API)

Alongside the Streamlit UI, the same RAG + quiz functionality is exposed as a
REST API — useful for programmatic access, testing, or plugging in a different
frontend later.

```bash
uvicorn api:app --reload --port 8000
```

Then open `http://localhost:8000/docs` for interactive Swagger UI (try every
endpoint directly from the browser).

**Endpoints:**

| Method | Path             | Description                                  |
|--------|------------------|-----------------------------------------------|
| GET    | `/health`        | Liveness check                                |
| GET    | `/stats`         | Number of chunks currently in the vector store|
| POST   | `/ingest`        | Upload a PDF/TXT file, chunk + embed + store  |
| DELETE | `/documents`     | Clear all ingested documents                  |
| POST   | `/ask`           | Ask a question grounded in ingested material  |
| POST   | `/quiz/generate` | Generate an MCQ quiz on a topic               |
| POST   | `/quiz/grade`    | Auto-grade submitted quiz answers             |

Example with `curl`:
```bash
# Ingest a document
curl -X POST http://localhost:8000/ingest -F "file=@data/sample_notes.txt"

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a 2-FF synchronizer?"}'
```

## Running with Docker (recommended)

The simplest way to run this without worrying about Python versions or compiled
package issues (see the numpy/build-tools headaches on Windows below):

```bash
cp .env.example .env
# edit .env and add your GROQ_API_KEY

docker compose up --build
```

Then visit `http://localhost:8501`. ChromaDB data persists in `./chroma_db` on
your host machine via a volume mount, so it survives container restarts.

To stop: `docker compose down`. To run in the background: `docker compose up -d`.

Without Docker Compose, plain Docker also works:
```bash
docker build -t ai-learning-assistant .
docker run -p 8501:8501 --env-file .env -v $(pwd)/chroma_db:/app/chroma_db ai-learning-assistant
```

## Running locally (without Docker)

1. Create a virtual environment and install dependencies (Python 3.11 or 3.12
   recommended — very new Python versions may lack pre-built wheels for numpy/chromadb):
   ```bash
   python -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Get a free Groq API key: https://console.groq.com/keys

3. Copy `.env.example` to `.env` and add your key:
   ```bash
   cp .env.example .env
   # edit .env and paste your GROQ_API_KEY
   ```

4. Run the backend (in one terminal):
   ```bash
   uvicorn main:app --reload --port 8000
   ```

5. Run the frontend (in a second terminal, same venv activated):
   ```bash
   streamlit run app.py
   ```

6. In the sidebar, upload PDF/TXT files (or test with `data/sample_notes.txt`),
   click **Ingest Documents**, then ask questions in the **Ask Your Notes** tab or
   generate a quiz in the **Quiz Mode** tab.

## Project Structure

```
ai_learning_assistant/
├── main.py               # FastAPI backend — REST API (ingest, ask, quiz endpoints)
├── app.py                # Streamlit UI — pure HTTP client calling the API
├── rag_engine.py          # Ingestion, chunking, embedding, retrieval, answer generation
├── quiz_generator.py       # LLM-driven MCQ generation + auto-grading
├── data/sample_notes.txt   # Sample material to test with immediately
├── requirements.txt
└── .env.example
```

## Evaluating RAG quality with RAGAS

Beyond "does it seem to work," you can quantitatively evaluate the pipeline using
[RAGAS](https://docs.ragas.io/) metrics — faithfulness (no hallucination),
answer relevancy, context precision, and context recall.

1. Ingest your documents first (via the Streamlit app's sidebar).
2. Edit `eval/test_questions.json` — write questions relevant to YOUR ingested
   material, with a `ground_truth` answer for each (used for context recall).
   A sample set matching `data/sample_notes.txt` is included to try it out first.
3. Run:
   ```bash
   python evaluate.py
   ```
   This runs each question through the actual RAG pipeline, scores it with RAGAS
   (using the same Groq LLM + local embeddings as the app — no extra API key
   needed), prints average scores, and saves a per-question breakdown to
   `eval/results.csv`.

**Why this matters for interviews**: most RAG demos stop at "it answers questions."
Being able to say *"I evaluated faithfulness and context precision using RAGAS and
iterated on chunk size/overlap based on the scores"* is a meaningfully stronger
signal — it shows you think about RAG as a system to be measured and improved,
not just wired together.

## Design notes / talking points (for interviews)

- **Chunking strategy**: `RecursiveCharacterTextSplitter` with 1000-char chunks and
  150-char overlap — overlap prevents context from being cut mid-concept at chunk
  boundaries.
- **Why local embeddings instead of an embedding API**: avoids per-request cost and
  latency for what's a personal-scale tool; trade-off is you're bound to whatever
  quality all-MiniLM-L6-v2 offers (smaller, faster, slightly less accurate than
  larger models like OpenAI's text-embedding-3).
- **Grounding / hallucination control**: the prompt explicitly instructs the model
  to answer only from retrieved context and to say so if the answer isn't present,
  rather than guessing.
- **Quiz generation reliability**: the LLM is asked for strict JSON output; the code
  defensively strips markdown fences and regex-extracts the JSON array in case the
  model doesn't follow instructions perfectly, then validates each question's shape
  before using it.
- **Extending this**: could swap ChromaDB for Pinecone/Weaviate for a hosted/scaled
  vector store, add conversation memory (multi-turn RAG), or add a re-ranking step
  (e.g. cross-encoder) after retrieval for better precision on larger corpora.
