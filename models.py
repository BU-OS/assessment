import os
import re
from typing import Dict, Any


class Analyzer:
    """Analyzer that provides toxicity, hate speech, and psychological manipulation analyses.

    Behavior:
    - If FASTAPI_TEST_MODE is set to '1', uses a lightweight deterministic analyzer (no heavy model downloads).
    - Otherwise, tries to load Hugging Face pipelines for toxicity if available and falls back to heuristics.
    """

    def __init__(self):
        self.test_mode = os.environ.get("FASTAPI_TEST_MODE", "0") == "1"
        self._init_models()

    def _init_models(self):
        if self.test_mode:
            # lightweight deterministic mode for tests / CI
            self.toxicity_model = None
            self.hate_model = None
            return

        try:
            # delayed imports so tests can set test-mode quickly
            # import transformers dynamically to avoid static linter errors when the package
            # is not installed in the editing environment
            import importlib

            transformers = importlib.import_module("transformers")
            pipeline = getattr(transformers, "pipeline")

            # toxicity model (may be large) - this is optional and best-effort
            try:
                self.toxicity_model = pipeline("text-classification", model="unitary/toxic-bert")
            except Exception:
                # fallback to generic sentiment if toxic model not available
                self.toxicity_model = None

            # for hate-speech we reuse the toxicity pipeline if present
            self.hate_model = self.toxicity_model
        except Exception:
            # If transformers not installed or loading fails, fallback to heuristics
            self.toxicity_model = None
            self.hate_model = None

    def analyze(self, text: str) -> Dict[str, Any]:
        """Return a structured analysis for the input text."""
        out = {}
        out["toxicity"] = self._analyze_toxicity(text)
        out["psychological_manipulation"] = self._analyze_manipulation(text)
        out["hate_speech"] = self._analyze_hate(text)
        return out

    def _analyze_toxicity(self, text: str) -> Dict[str, Any]:
        # If model is available, run it and map labels to a score
        if self.toxicity_model and not self.test_mode:
            try:
                preds = self.toxicity_model(text)
                # preds may be a list of dicts
                # normalize output
                if isinstance(preds, list) and preds:
                    label = preds[0].get("label")
                    score = preds[0].get("score")
                else:
                    label = None
                    score = None
                return {"label": label, "score": score, "explain": "model"}
            except Exception:
                pass

        # Test/deterministic or fallback heuristic
        lowered = text.lower()
        insults = ["idiot", "stupid", "shut up", "die", "ugly"]
        hits = [w for w in insults if w in lowered]
        score = min(1.0, 0.1 * len(hits))
        label = "toxic" if score >= 0.1 else "non-toxic"
        return {"label": label, "score": round(score, 3), "explain": "heuristic"}

    def _analyze_manipulation(self, text: str) -> Dict[str, Any]:
        # Psychological manipulation heuristics: gaslighting, coercion, blackmail, urgency, emotional coercion
        lowered = text.lower()
        patterns = {
            "gaslighting": [r"you're (crazy|overreacting|imagining)", r"you (always|never)"],
            "coercion": [r"if you don't", r"you must", r"you have to", r"or else"],
            "guilt_tripping": [r"after all i've done", r"you owe me", r"how could you"],
            "urgent_pressure": [r"immediately", r"right now", r"this is urgent", r"can't wait"]
        }

        scores = {}
        total = 0.0
        for k, pats in patterns.items():
            count = 0
            for p in pats:
                if re.search(p, lowered):
                    count += 1
            score = min(1.0, 0.5 * count)
            scores[k] = round(score, 3)
            total += score

        # overall manipulation score normalized
        overall = min(1.0, total / max(1, len(patterns)))
        return {"subscores": scores, "score": round(overall, 3), "explain": "heuristic"}

    def _analyze_hate(self, text: str) -> Dict[str, Any]:
        # If model available, prefer model
        if self.hate_model and not self.test_mode:
            try:
                preds = self.hate_model(text)
                if isinstance(preds, list) and preds:
                    label = preds[0].get("label")
                    score = preds[0].get("score")
                else:
                    label = None
                    score = None
                return {"label": label, "score": score, "explain": "model"}
            except Exception:
                pass

        lowered = text.lower()
        protected_terms = ["race", "religion", "sexual orientation", "gay", "muslim", "jew", "black", "white"]
        slurs = ["slur_placeholder"]
        hits = 0
        for t in protected_terms:
            if t in lowered:
                hits += 1
        for s in slurs:
            if s in lowered:
                hits += 2

        score = min(1.0, 0.3 * hits)
        label = "hate" if score >= 0.3 else "not-hate"
        return {"label": label, "score": round(score, 3), "explain": "heuristic"}
