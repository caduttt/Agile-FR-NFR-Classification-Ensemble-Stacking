"""REST service for backlog-tool integration (Sec. 5, future work: Jira / Azure DevOps / GitLab).

Run:
    REQSTACK_RUN_DIR=outputs/run_default uvicorn reqstack.api.app:app --port 8000

Endpoints
    GET  /health                 liveness + loaded models
    POST /classify               {"text": "..."}                       -> one prediction
    POST /classify/batch         {"texts": ["...", "..."]}             -> list of predictions
    POST /webhooks/jira          Jira issue webhook payload            -> prediction for summary + description
                                 (returns a suggested label; it does not write back to Jira)
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from reqstack import __version__

app = FastAPI(title="ReqStack requirement classifier", version=__version__)


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=3, examples=["As a user, I want my password stored encrypted so that my account is safe."])


class BatchRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=512)


@lru_cache(maxsize=1)
def get_predictor():
    from reqstack.inference.predictor import ReqStackPredictor

    run_dir = os.environ.get("REQSTACK_RUN_DIR", "outputs/run_default")
    threshold = float(os.environ.get("REQSTACK_REVIEW_THRESHOLD", "0.6"))
    return ReqStackPredictor.from_run_dir(run_dir, review_threshold=threshold)


@app.get("/health")
def health():
    try:
        p = get_predictor()
        return {"status": "ok", "models": p.order, "review_threshold": p.threshold}
    except Exception as exc:  # pragma: no cover
        return {"status": "degraded", "error": str(exc)}


@app.post("/classify")
def classify(req: ClassifyRequest):
    return get_predictor().predict_one(req.text).to_dict()


@app.post("/classify/batch")
def classify_batch(req: BatchRequest):
    return [p.to_dict() for p in get_predictor().predict(req.texts)]


@app.post("/webhooks/jira")
def jira_webhook(payload: dict):
    issue = payload.get("issue") or {}
    fields = issue.get("fields") or {}
    summary: Optional[str] = fields.get("summary")
    description = fields.get("description") or ""
    if isinstance(description, dict):  # Atlassian Document Format -> plain text
        description = " ".join(_adf_text(description))
    if not summary:
        raise HTTPException(status_code=422, detail="issue.fields.summary missing")
    pred = get_predictor().predict_one(f"{summary}. {description}".strip())
    return {"issue_key": issue.get("key"), "suggested_label": pred.label, "category": pred.category,
            "confidence": pred.confidence, "needs_review": pred.needs_review, "probabilities": pred.probabilities}


def _adf_text(node) -> List[str]:
    out: List[str] = []
    if isinstance(node, dict):
        if node.get("type") == "text":
            out.append(node.get("text", ""))
        for child in node.get("content", []) or []:
            out.extend(_adf_text(child))
    return out
