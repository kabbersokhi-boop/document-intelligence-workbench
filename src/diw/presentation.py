"""Read models and controls for the local document workspace UI."""

from __future__ import annotations

import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from io import BytesIO
from pathlib import Path
from threading import Event, Lock
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from diw.classify import DOCUMENT_TYPES
from diw.cursor_composer import _read_ledger
from diw.generation import GenerationError, tables_from_chunks
from diw.parsing import DocumentParseError, IngestionCancelled
from diw.pipeline import CloudAccessError, Workbench
from diw.preview import PDFIUM_LOCK, render_page
from diw.reconciliation import reconcile
from diw.rfq import analyse_rfq, save_report
from diw.rfq_intake import extract_email_requirements, reviewed_requirements
from diw.rfq_lines import FIELDS, MAX_ENQUIRY_CHARS, MAX_ITEMS, RFQInputError, analyse_lines, is_multi_enquiry
from diw.secrets import redact
from diw.types import Citation
from diw.workflows import instruction_for


def public_receipt(receipt: dict) -> dict:
    return {key: receipt[key] for key in ("run_id", "configured_model", "reported_model", "latency_ms", "duration_ms")
            if key in receipt}


class SearchIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class ExtractIn(BaseModel):
    instruction: str = Field(max_length=4000)
    mode: str = Field(default="fields", pattern=r"^(fields|summary)$")


class ClassificationIn(BaseModel):
    classification: str | None


class ReconcileIn(BaseModel):
    invoice: str = Field(pattern=r"^[a-f0-9]{8,32}$")
    purchase_order: str = Field(pattern=r"^[a-f0-9]{8,32}$")
    contract: str = Field(pattern=r"^[a-f0-9]{8,32}$")


RFQDocumentId = Annotated[str, Field(pattern=r"^[a-f0-9]{8,32}$")]


class RFQEmailIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enquiry_text: str = Field(min_length=1, max_length=MAX_ENQUIRY_CHARS)
    authorized_to_share: bool = False


class ReviewedRFQItem(BaseModel):
    values: dict[str, Annotated[str, Field(max_length=600)]] = Field(max_length=len(FIELDS))
    quotes: list[Annotated[str, Field(max_length=2000)]] = Field(max_length=4)


class RFQIn(BaseModel):
    enquiry_text: str = Field(default="", max_length=MAX_ENQUIRY_CHARS)
    review_mode: str = Field(default="single", pattern="^(single|multi)$")
    use_composer: bool = False
    reviewed_items: list[ReviewedRFQItem] | None = Field(default=None, min_length=1, max_length=MAX_ITEMS)
    requirements_confirmed: bool = False
    enquiry_id: RFQDocumentId | None = None
    catalogue_ids: list[RFQDocumentId] = Field(min_length=1, max_length=4)
    approved_documents: dict[RFQDocumentId, Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]] = Field(default_factory=dict, max_length=5)
    authorized_to_share: bool = False


class Box(BaseModel):
    page: int = Field(ge=1)
    x0: float = Field(ge=0, le=1)
    y0: float = Field(ge=0, le=1)
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)


class PageIn(BaseModel):
    boxes: list[Box] = Field(default_factory=list, max_length=300)


@dataclass
class UploadJob:
    filename: str
    id: str = field(default_factory=lambda: uuid4().hex)
    cancel: Event = field(default_factory=Event)
    state: str = "processing"
    message: str = "Waiting to read the PDF"
    doc_id: str | None = None

    def update(self, message: str) -> None:
        self.message = message

    def payload(self) -> dict:
        return dict(id=self.id, filename=self.filename, state=self.state, message=self.message, doc_id=self.doc_id)


def presentation_router(bench: Workbench) -> APIRouter:
    router = APIRouter()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workspace-upload")
    jobs: dict[str, UploadJob] = {}
    jobs_lock = Lock()
    secrets = [bench.settings.cursor_api_key, bench.settings.groq_api_key, bench.settings.xai_api_key]

    def record_for(doc_id):
        try:
            return bench.get(doc_id).record
        except KeyError as exc:
            raise HTTPException(404, "Unknown document.") from exc

    def fail(exc):
        raise HTTPException(403 if isinstance(exc, CloudAccessError) else 502, redact(str(exc), secrets)) from exc

    def ledger():
        try:
            return [row for row in _read_ledger(bench.settings.data_dir / "cursor_composer_ledger.json")
                    if row.get("agent_id", bench.settings.cursor_agent_id) == bench.settings.cursor_agent_id]
        except GenerationError as exc:
            fail(exc)

    def process(job, path):
        try:
            record = bench.ingest(path, job.filename, on_status=job.update, cancelled=job.cancel.is_set)
        except IngestionCancelled as exc:
            job.message, job.state = str(exc), "cancelled" if job.cancel.is_set() else "failed"
        except (DocumentParseError, OSError) as exc:
            job.message, job.state = redact(str(exc), secrets), "failed"
        except Exception:
            job.message, job.state = "The PDF could not be indexed.", "failed"
        else:
            job.doc_id, job.message, job.state = record.doc_id, "Document ready", "complete"
        finally:
            path.unlink(missing_ok=True)

    @router.get("/workspace/options")
    def options():
        settings = bench.settings
        return dict(provider=settings.llm_provider, max_pages=settings.max_pages,
                    max_upload_mb=settings.max_upload_mb, allowance=settings.cursor_max_runs,
                    used=len(ledger()), authorization_required=(
                        settings.llm_provider == "cursor_composer" and not settings.cursor_ai_always_on
                    ))

    @router.post("/workspace/reconcile")
    def reconcile_documents(body: ReconcileIn):
        roles = body.model_dump()
        if len(set(roles.values())) != len(roles):
            raise HTTPException(400, "Select a different PDF for each document role.")
        return reconcile({role: record_for(doc_id) for role, doc_id in roles.items()})

    rfq_reports = bench.settings.data_dir / "rfq-reports"

    @router.get("/workspace/rfq")
    def list_rfq():
        reports = [json.loads(path.read_text(encoding="utf-8")) for path in rfq_reports.glob("*.json")]
        reports.sort(key=lambda report: report["created_at"], reverse=True)
        return [{key: report[key] for key in ("id", "created_at", "catalogues", "overall")} |
                {"review_mode": report.get("review_mode", "single"), "summary": report.get("summary"),
                 "enquiry_filename": report.get("enquiry_filename")}
                for report in reports]

    @router.post("/workspace/rfq/extract-email")
    def extract_rfq_email(body: RFQEmailIn):
        if not body.authorized_to_share:
            raise HTTPException(403, "Confirm permission to send the pasted customer email to Composer.")
        try:
            draft = extract_email_requirements(bench, body.enquiry_text)
        except RFQInputError as exc:
            raise HTTPException(422, str(exc)) from exc
        except GenerationError as exc:
            fail(exc)
        draft["receipt"] = public_receipt(draft["receipt"])
        return draft

    @router.get("/workspace/rfq/{report_id}")
    def get_rfq(report_id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]):
        path = rfq_reports / f"{report_id}.json"
        if not path.is_file():
            raise HTTPException(404, "Unknown RFQ report.")
        return json.loads(path.read_text(encoding="utf-8"))

    @router.post("/workspace/rfq")
    def run_rfq(body: RFQIn):
        enquiry = body.enquiry_text.strip()
        ids = body.catalogue_ids
        if bool(enquiry) == bool(body.enquiry_id) or len(set(ids)) != len(ids) or body.enquiry_id in ids:
            raise HTTPException(400, "Select one enquiry and distinct catalogue PDFs.")
        if body.requirements_confirmed and body.reviewed_items is None:
            raise HTTPException(422, "Add reviewed items before confirming the requirements.")
        if body.reviewed_items is not None and (
                body.review_mode != "multi" or not enquiry or body.use_composer or not body.requirements_confirmed):
            raise HTTPException(422, "Confirm the reviewed email requirements and use local multi-item assessment.")
        if (body.review_mode == "single" or body.use_composer) and not body.authorized_to_share:
            raise HTTPException(403, "Confirm permission to share the enquiry and selected catalogue excerpts.")
        if body.review_mode == "single" and len(enquiry) > 8000:
            raise HTTPException(422, "Single-item enquiries support up to 8,000 text characters.")
        for doc_id in [*ids, *([body.enquiry_id] if body.enquiry_id else [])]:
            record_for(doc_id)
        try:
            if body.review_mode == "multi":
                reviewed = (reviewed_requirements(enquiry, [item.model_dump() for item in body.reviewed_items])
                            if body.reviewed_items is not None else None)
                report = analyse_lines(bench, enquiry, body.enquiry_id, ids, body.approved_documents,
                                       use_composer=body.use_composer, reviewed=reviewed)
            else:
                if is_multi_enquiry(enquiry, record_for(body.enquiry_id) if body.enquiry_id else None):
                    raise RFQInputError("This enquiry has multiple requested items. Choose Multi-item RFQ / BOQ.")
                report = analyse_rfq(bench, enquiry, body.enquiry_id, ids, body.approved_documents)
        except RFQInputError as exc:
            raise HTTPException(422, str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(404, "A selected document is unavailable.") from exc
        except GenerationError as exc:
            fail(exc)
        report["receipt"] = public_receipt(report["receipt"])
        return save_report(rfq_reports, report)

    @router.get("/workspace/saved")
    def saved():
        return [
            {
                "id": row["run_id"], "question": row["question"], "text": row["display_answer"],
                "document": row.get("document", ""), "created_at": row.get("started_at", ""),
                "citations": row.get("citations") or [], "fields": row.get("fields") or [],
                "warnings": row.get("warnings") or [], "receipt": public_receipt(row),
            }
            for row in reversed(ledger())
            if row.get("status") == "finished" and row.get("run_id") and row.get("question")
            and row.get("display_answer")
        ]

    @router.post("/workspace/uploads", status_code=202)
    def submit(file: UploadFile = File(...)):
        name = Path(file.filename or "upload.pdf").name
        if Path(name).suffix.lower() != ".pdf":
            raise HTTPException(400, "Upload a PDF.")
        if file.size is not None and file.size > bench.settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"Upload a file of at most {bench.settings.max_upload_mb} MB.")
        with jobs_lock:
            if any(job.state == "processing" for job in jobs.values()):
                raise HTTPException(409, "A PDF is already being indexed.")
            while len(jobs) >= 20:
                jobs.pop(next(iter(jobs)))
            path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
                    path = Path(handle.name)
                    shutil.copyfileobj(file.file, handle, length=1024 * 1024)
                job = UploadJob(name)
                jobs[job.id] = job
                executor.submit(process, job, path)
            except Exception:
                if path is not None:
                    path.unlink(missing_ok=True)
                raise
        return job.payload()

    def upload_state(job_id: str, response: Response, cancel: bool):
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(404, "Unknown upload.")
            if cancel and job.state == "processing":
                job.cancel.set()
            payload = job.payload()
            if job.cancel.is_set() and job.state == "processing":
                payload["message"] = "Stopping after the current batch"
        response.headers["Cache-Control"] = "no-store"
        return payload

    @router.get("/workspace/uploads/{job_id}")
    def upload_status(job_id: str, response: Response):
        return upload_state(job_id, response, False)

    @router.delete("/workspace/uploads/{job_id}")
    def cancel_upload(job_id: str, response: Response):
        return upload_state(job_id, response, True)

    @router.get("/documents/{doc_id}/details")
    def details(doc_id: str):
        record = record_for(doc_id)
        tables = tables_from_chunks(record.chunks)
        chunks = {chunk.chunk_id: chunk for chunk in record.chunks if chunk.kind == "table"}
        for table in tables:
            table["citation"] = asdict(Citation.from_chunk(chunks[table["citation_id"]],
                                                           doc_id=doc_id, filename=record.filename))
        classification = bench.classification(doc_id)
        return dict(**classification, doc_id=doc_id, document_types=DOCUMENT_TYPES, created_at=record.created_at,
                    warnings=record.warnings, page_status=record.page_status, page_methods=record.page_methods,
                    instruction=instruction_for(classification["classification"]), tables=tables)

    @router.put("/documents/{doc_id}/classification")
    def classify(doc_id: str, body: ClassificationIn):
        try:
            return bench.set_classification(doc_id, body.classification)
        except KeyError as exc:
            raise HTTPException(404, "Unknown document.") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.delete("/documents/{doc_id}", status_code=204)
    def remove(doc_id: str):
        record_for(doc_id)
        with jobs_lock:
            if any(job.state == "processing" for job in jobs.values()):
                raise HTTPException(409, "Wait for the current upload to finish.")
        bench.delete(doc_id)
        return Response(status_code=204)

    @router.post("/documents/{doc_id}/search")
    def search(doc_id: str, body: SearchIn):
        record = record_for(doc_id)
        try:
            hits = bench.search(doc_id, body.question, use_rerank=False)
        except GenerationError as exc:
            fail(exc)
        return [asdict(Citation.from_chunk(hit.chunk, doc_id=doc_id, filename=record.filename))
                for hit in hits[:6]]

    @router.get("/documents/{doc_id}/pdf")
    def pdf(doc_id: str):
        record = record_for(doc_id)
        source = bench.source_pdf(doc_id)
        if not source.is_file():
            raise HTTPException(404, "The source PDF is unavailable.")
        return FileResponse(source, media_type="application/pdf", filename=record.filename,
                            content_disposition_type="inline")

    @router.post("/documents/{doc_id}/pages/{page}")
    def page_image(doc_id: str, page: int, body: PageIn):
        record = record_for(doc_id)
        source = bench.source_pdf(doc_id)
        if not source.is_file() or not 1 <= page <= record.page_count:
            raise HTTPException(404, "The requested source page is unavailable.")
        if not PDFIUM_LOCK.acquire(timeout=1.0):
            raise HTTPException(409, "The PDF renderer is busy. Try the preview again shortly.")
        try:
            boxes = [box.model_dump() for box in body.boxes if box.x0 <= box.x1 and box.y0 <= box.y1]
            image = render_page(source, page, boxes, scale=1.35)
        except (OSError, ValueError) as exc:
            raise HTTPException(422, "The page could not be rendered.") from exc
        finally:
            PDFIUM_LOCK.release()
        output = BytesIO()
        image.save(output, format="PNG")
        return Response(output.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})

    @router.post("/documents/{doc_id}/extract")
    def extract(doc_id: str, body: ExtractIn):
        record = record_for(doc_id)
        try:
            result = (bench.summarise(doc_id, body.instruction) if body.mode == "summary"
                      else bench.extract(doc_id, body.instruction, use_rerank=False))
        except GenerationError as exc:
            fail(exc)
        payload = asdict(result)
        payload["receipt"] = public_receipt(payload.pop("inference", None) or {})
        for citation in payload["citations"]:
            citation.update(doc_id=doc_id, filename=record.filename)
        return payload

    @router.get("/documents/{doc_id}/workflow")
    def saved_workflow(doc_id: str):
        record_for(doc_id)
        path = bench.workspace.path_for(doc_id) / "workflow.json"
        if not path.is_file():
            return None
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(422, "The saved workflow could not be opened.") from exc
        receipt = result.pop("inference", None) or {}
        result["receipt"] = public_receipt(receipt)
        result["citations"] = next((row.get("citations") or [] for row in ledger()
                                    if row.get("run_id") == receipt.get("run_id")), [])
        return result

    return router
