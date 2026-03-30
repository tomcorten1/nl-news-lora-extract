from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from nl_news_lora.inference import extract_from_text, load_model_for_inference, try_parse
from nl_news_lora.settings import settings

app = FastAPI(title="NL news JSON extraction", version="0.1.0")

_model = None
_tokenizer = None
_load_error: str | None = None


def _ensure_model():
    global _model, _tokenizer, _load_error
    if _model is not None:
        return
    try:
        _model, _tokenizer = load_model_for_inference()
        _load_error = None
    except Exception as e:
        _load_error = str(e)


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=16000)


class ExtractResponse(BaseModel):
    extracted: dict[str, Any]
    raw: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest) -> ExtractResponse:
    _ensure_model()
    if _model is None or _tokenizer is None:
        detail = _load_error or "Model not loaded"
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {detail}. Train and save adapter to {settings.adapter_path} or set ADAPTER_PATH.",
        )
    raw = extract_from_text(_model, _tokenizer, req.text)
    try:
        data = try_parse(raw)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid JSON from model: {e}; raw={raw[:500]}") from e
    return ExtractResponse(extracted=data, raw=raw)


def run() -> None:
    import uvicorn

    uvicorn.run(
        "nl_news_lora.api:app",
        host="127.0.0.1",
        port=8010,
        reload=False,
    )


if __name__ == "__main__":
    run()
