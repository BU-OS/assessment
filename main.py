import sys

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    from typing import Dict, Any
    from models import Analyzer
except ModuleNotFoundError as e:
    print(f"Missing required package: {e.name}")
    print("Install dependencies with: pip install -r requirements.txt")
    # Exit cleanly when run as a script. Importers (like tests) should run in an env
    # with dependencies installed; fail fast otherwise.
    sys.exit(1)
except Exception as e:
    print("Error importing modules:", e)
    sys.exit(1)


# Initialize the FastAPI app
app = FastAPI(title="Text Safety Analyzer")


class AnalyzeRequest(BaseModel):
    text: str


class AnalyzeResponse(BaseModel):
    text: str
    results: Dict[str, Any]


analyzer = Analyzer()


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="text is required")
    results = analyzer.analyze(req.text)
    return AnalyzeResponse(text=req.text, results=results)


@app.get("/", include_in_schema=False)
async def root():
    """Simple root to help debug 404s when the server is running."""
    return {
        "status": "ok",
        "message": "Text Safety Analyzer running. POST /analyze with JSON {text: string}.",
    }


@app.get("/health", include_in_schema=False)
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    # Allow running this file directly for development. Prefer `uvicorn main:app`.
    try:
        import uvicorn

        uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
    except ModuleNotFoundError:
        print("uvicorn is not installed. To run the server, install requirements and run:")
        print("  uvicorn main:app --reload")
        sys.exit(0)
