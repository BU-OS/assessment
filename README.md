# Text Safety Analyzer

This project provides a small FastAPI service that analyzes user-provided text for:

- Toxicity
- Psychological manipulation (heuristic)
- Hate speech (heuristic / model-backed when available)

Files added:

- `main.py` — FastAPI app with POST `/analyze` endpoint.
- `models.py` — `Analyzer` implementing analysis logic and fallbacks.
- `requirements.txt` — dependencies.
- `tests/test_api.py` — pytest tests run in a lightweight test mode.

Quick start (recommended in a virtualenv):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Run the server
uvicorn main:app --reload
```

Notes:

- By default `models.py` will try to load Hugging Face transformer pipelines (may download models). To run tests and to avoid large downloads set environment variable `FASTAPI_TEST_MODE=1` which forces a small heuristic-only behavior.
- The analyzer is intentionally conservative and includes heuristics for psychological manipulation. Extend the heuristics or wire a proper classifier for production.

API example:

POST /analyze

Body: `{ "text": "You must do this now or else." }`

Response: `{ "text": ..., "results": { "toxicity": {...}, "psychological_manipulation": {...}, "hate_speech": {...} } }`
