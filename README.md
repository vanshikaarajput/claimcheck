# ClaimCheck

Evidence-based claim verification using Wikipedia retrieval, Google News article retrieval, deterministic evidence checks, and Ollama for semantic evaluation.

## Requirements

- Python 3.12
- Node.js (compatible with the versions in `frontend/package.json`)
- Ollama with the `llama3.2:3b` model

## Backend setup (Windows)

Open Command Prompt:

```bat
cd backend
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
ollama pull llama3.2:3b
uvicorn main:app --reload
```

The API runs at `http://127.0.0.1:8000`. API documentation is available at `http://127.0.0.1:8000/docs`.

Keep Ollama running locally. The evaluator defaults to:
- URL: `http://localhost:11434/api/generate`
- Model: `llama3.2:3b`

These can be overridden with `OLLAMA_URL` and `OLLAMA_MODEL` environment variables.

## Frontend setup

Open a second Command Prompt:

```bat
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal (normally `http://localhost:5173`).

## Run backend tests

From the `backend` directory with its virtual environment activated:

```bat
python -m pytest -q
```

## Important security note

Do not commit or share `.env` files, API keys, tokens, or passwords. The application currently uses local Ollama for semantic evaluation; an `OPENAI_API_KEY` is not required by the current backend code.
