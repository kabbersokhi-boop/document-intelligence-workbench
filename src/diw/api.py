"""Local HTTP API for the same workbench the Streamlit app uses.

Run from the repository root:

    PYTHONPATH=src uvicorn diw.api:create_app --factory --host 127.0.0.1 --port 8000

Indexing and retrieval stay on this machine. /query and /workflow call the
configured LLM. There is no tenant boundary here.
"""

from __future__ import annotations

import tempfile
import shutil
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from diw.config import load_settings
from diw.generation import GenerationError
from diw.parsing import DocumentParseError
from diw.pipeline import CloudAccessError, Workbench
from diw.secrets import redact
from diw.presentation import presentation_router, public_receipt


class FollowupIn(BaseModel):
    role: str = Field(pattern=r"^user$")
    content: str = Field(min_length=1, max_length=4000)


class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    doc_id: str | None = None
    doc_ids: list[str] | None = None
    use_rerank: bool = False
    history: list[FollowupIn] = Field(default_factory=list, max_length=3)
    history_token: str = Field(default="", max_length=128)


class CloudApprovalIn(BaseModel):
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    approved: bool
    authorized_to_share: bool = False


def create_app(workbench: Workbench | None = None) -> FastAPI:
    app = FastAPI(title="Document Intelligence Workbench", version="0.2.0")
    app.state.workbench = workbench if workbench is not None else Workbench(replace(load_settings(), cursor_ai_always_on=False))
    app.include_router(presentation_router(app.state.workbench))

    @app.get("/health")
    def health() -> dict:
        bench: Workbench = app.state.workbench
        return {"status": "ok", "documents": len(bench.indexes)}

    @app.get("/documents")
    def documents() -> list[dict]:
        bench: Workbench = app.state.workbench
        rows = []
        for record in bench.list_documents():
            rows.append(
                {
                    "doc_id": record.doc_id,
                    "filename": record.filename,
                    "classification": record.classification,
                    "page_count": record.page_count,
                    "chunks": len(record.chunks),
                    "sha256": record.sha256,
                    "ai_analysis_enabled": bench.cloud_eligible(record),
                    "truncated": record.truncated,
                    "page_outcomes": dict(Counter(record.page_status.values())),
                }
            )
        return rows

    @app.post("/documents")
    def upload(file: UploadFile = File(...), ocr: bool = False) -> dict:
        bench: Workbench = app.state.workbench
        name = Path(file.filename or "upload.pdf").name
        if Path(name).suffix.lower() != ".pdf":
            raise HTTPException(status_code=400, detail="Upload a PDF.")
        if file.size is not None and file.size > bench.settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"Upload a file of at most {bench.settings.max_upload_mb} MB.")
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
            temporary = Path(handle.name)
            shutil.copyfileobj(file.file, handle)
        try:
            record = bench.ingest(temporary, name, ocr=ocr)
        except DocumentParseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            temporary.unlink(missing_ok=True)
        return {
            "doc_id": record.doc_id,
            "filename": record.filename,
            "classification": record.classification,
            "chunks": len(record.chunks),
            "page_count": record.page_count,
            "truncated": record.truncated,
            "page_outcomes": dict(Counter(record.page_status.values())),
        }

    @app.put("/documents/{doc_id}/cloud-approval")
    def cloud_approval(doc_id: str, body: CloudApprovalIn) -> dict:
        bench: Workbench = app.state.workbench
        if body.approved and not body.authorized_to_share:
            raise HTTPException(status_code=400, detail="Confirm the document is authorized for external AI analysis.")
        try:
            bench.set_cloud_approval(doc_id, body.sha256, approved=body.approved)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Unknown document.") from exc
        except CloudAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {"ai_analysis_enabled": body.approved}

    @app.post("/query")
    def query(body: QueryIn) -> dict:
        bench: Workbench = app.state.workbench
        if body.doc_id and body.doc_ids is not None:
            raise HTTPException(status_code=400, detail="Specify doc_id or doc_ids.")
        history = [turn.model_dump() for turn in body.history]
        kwargs = dict(history=history, history_token=body.history_token, use_rerank=body.use_rerank)
        try:
            if body.doc_id:
                result = bench.ask(body.doc_id, body.question, **kwargs)
            else:
                result = bench.ask_library(body.question, doc_ids=body.doc_ids, **kwargs)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Unknown document.") from exc
        except CloudAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except GenerationError as exc:
            secrets = [bench.settings.groq_api_key, bench.settings.xai_api_key, bench.settings.cursor_api_key]
            raise HTTPException(status_code=502, detail=redact(str(exc), secrets)) from exc
        return {
            "text": result.text,
            "model": result.model,
            "warnings": result.warnings,
            "citations": [asdict(citation) for citation in result.citations],
            "history_token": result.history_token,
            "receipt": public_receipt(result.inference),
        }

    @app.post("/documents/{doc_id}/workflow")
    def workflow(doc_id: str) -> dict:
        bench: Workbench = app.state.workbench
        try:
            result = bench.run_workflow(doc_id, use_rerank=False)
            result["receipt"] = public_receipt(result.pop("inference", None) or {})
            return result
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Unknown document.") from exc
        except CloudAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except GenerationError as exc:
            secrets = [bench.settings.groq_api_key, bench.settings.xai_api_key, bench.settings.cursor_api_key]
            raise HTTPException(status_code=502, detail=redact(str(exc), secrets)) from exc

    return app
