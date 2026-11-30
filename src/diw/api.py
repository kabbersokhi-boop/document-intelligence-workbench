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
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from diw.generation import GenerationError
from diw.parsing import DocumentParseError
from diw.pipeline import CloudAccessError, Workbench
from diw.secrets import redact


class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    doc_id: str | None = None
    doc_ids: list[str] | None = None
    use_rerank: bool = False


class CloudApprovalIn(BaseModel):
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    approved: bool
    authorized_to_share: bool = False


def create_app(workbench: Workbench | None = None) -> FastAPI:
    app = FastAPI(title="Document Intelligence Workbench", version="0.2.0")
    app.state.workbench = workbench if workbench is not None else Workbench()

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
        try:
            if body.doc_id:
                result = bench.ask(body.doc_id, body.question, use_rerank=body.use_rerank)
            else:
                result = bench.ask_library(body.question, use_rerank=body.use_rerank, doc_ids=body.doc_ids)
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
            "citations": [
                {
                    "cite_id": citation.cite_id,
                    "chunk_id": citation.chunk_id,
                    "doc_id": citation.doc_id,
                    "filename": citation.filename,
                    "page_start": citation.page_start,
                    "page_end": citation.page_end,
                    "section": citation.section,
                    "kind": citation.kind,
                    "excerpt": citation.excerpt,
                }
                for citation in result.citations
            ],
        }

    @app.post("/documents/{doc_id}/workflow")
    def workflow(doc_id: str) -> dict:
        bench: Workbench = app.state.workbench
        try:
            return bench.run_workflow(doc_id, use_rerank=False)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Unknown document.") from exc
        except CloudAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except GenerationError as exc:
            secrets = [bench.settings.groq_api_key, bench.settings.xai_api_key, bench.settings.cursor_api_key]
            raise HTTPException(status_code=502, detail=redact(str(exc), secrets)) from exc

    return app
