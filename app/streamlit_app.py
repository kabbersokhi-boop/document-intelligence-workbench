"""Document Intelligence Workbench.

Run from the repository root:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import hmac
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st

from diw.config import load_settings
from diw.generation import GenerationError, tables_from_chunks
from diw.parsing import DocumentParseError
from diw.pipeline import Workbench
from diw.preview import render_page
from diw.workflows import instruction_for

st.set_page_config(page_title="Document Intelligence Workbench", page_icon="▣", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
      .block-container {padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1500px;}
      [data-testid="stSidebar"] {background: #10263f; color: #e6f0fa;}
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
      [data-testid="stSidebar"] button {color: #e6f0fa;}
      [data-testid="stSidebar"] [role="radiogroup"] {gap: .35rem; align-items: stretch;}
      [data-testid="stSidebar"] [role="radiogroup"] label {padding: .55rem .65rem; border-radius: .55rem; width: 100%;}
      [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background: #23536b;}
      .brand {font-size: 1rem; letter-spacing: -.015em; font-weight: 700; margin: .8rem 0 1.2rem;}
      .brand span {color: #67d5d4; margin-right: .35rem;}
      .brand small {display: block; color: #9fb9cc; font-size: .68rem; letter-spacing: .16em; margin: .45rem 0;}
      h1, h2, h3 {letter-spacing: -.035em;}
      h1 {font-weight: 750; padding-bottom: .2rem;}
      [data-testid="stCaptionContainer"] {color: #52677d;}
      [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlockBorderWrapper"] {background: #fff; border-color: #d9e5ef;}
      [data-testid="stMetric"] {background: #fff; min-height: 108px;}
      [data-testid="stMetricValue"] {font-weight: 650; letter-spacing: -.04em;}
      [data-testid="stImage"] img {border: 1px solid #dce6ef; border-radius: 5px;}
      @media(max-width: 850px) {
        [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {min-width: min(100%, 320px);}
      }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESETS = {
    "Commercial summary": "Summarise the parties, term, fees, payment terms, and termination rights.",
    "Key fields": "Extract the parties, start date, term, each fee, payment terms, late fee, and termination notice.",
    "Tables only": "List the facts that are supported by tables. Do not invent rows.",
}


@st.cache_resource
def get_workbench() -> Workbench:
    return Workbench()


def _gate(password: str) -> bool:
    if not password:
        return True
    if st.session_state.get("authed") is True:
        return True
    st.subheader("Sign in")
    entered = st.text_input("Password", type="password")
    if st.button("Unlock"):
        if hmac.compare_digest(entered.encode(), password.encode()):
            st.session_state["authed"] = True
            st.rerun()
        st.error("Wrong password.")
    return False


PAGES = ("Overview", "Library", "Document Analyst", "Extraction", "Workflows", "Evaluation")
DESCRIPTIONS = {
    "Overview": "Track your indexed collection and revisit completed analyses.",
    "Library": "Index PDFs and inspect classification, OCR coverage, and parser evidence.",
    "Document Analyst": "Ask across one PDF or the library and open the pages behind each answer.",
    "Extraction": "Review structured fields, supporting quotes, summaries, and parser tables.",
    "Workflows": "Run a document-specific checklist and review the evidence behind its decision.",
    "Evaluation": "Compare retrieval methods using the recorded Helios benchmark.",
}


def main() -> None:
    settings = load_settings()
    if not _gate(settings.app_password):
        return
    workbench = get_workbench()
    records = sorted(workbench.list_documents(), key=lambda item: item.created_at, reverse=True)
    runs = _saved_runs(settings)
    composer = settings.llm_provider == "cursor_composer"
    with st.sidebar:
        st.markdown('<div class="brand"><span>▣</span> Document Intelligence<small>WORKBENCH</small></div>', unsafe_allow_html=True)
        page = st.radio("Workspace", PAGES, key="workspace", label_visibility="collapsed")
        st.divider()
        st.caption("ANALYSIS PROVIDER")
        st.markdown(f"**{'Composer 2.5' if composer else settings.llm_provider}**")
        if composer:
            ready = all((settings.cursor_api_key, settings.cursor_agent_id, settings.cursor_environment_id,
                         settings.cursor_mcp_reviewed, settings.cursor_inheritance_reviewed))
            st.caption("Preflight runs before submission" if ready else "Awaiting environment review")
            st.caption("Use synthetic samples and questions only")
        if page in {"Document Analyst", "Extraction", "Workflows"}:
            use_rerank = st.toggle("Rerank evidence", value=settings.rerank)
        else:
            use_rerank = settings.rerank
    st.title(page)
    st.caption(DESCRIPTIONS[page])
    if page == "Overview":
        _overview(records, runs, settings)
    elif page == "Library":
        _library(workbench, records)
    elif page == "Evaluation":
        _evaluation()
    elif not records:
        with st.container(border=True):
            st.subheader("Your library is empty")
            st.write("Upload a PDF or index the supplied synthetic fixtures from Library.")
            st.button("Open Library", on_click=_navigate, args=("Library",), type="primary")
    else:
        _document_workspace(page, workbench, records, use_rerank, composer, runs)


def _navigate(page: str) -> None:
    st.session_state["workspace"] = page


def _saved_runs(settings) -> list[dict]:
    path = settings.data_dir / "cursor_composer_ledger.json"
    if not path.is_file():
        return []
    try:
        runs = json.loads(path.read_text(encoding="utf-8"))
        return [row for row in runs if isinstance(row, dict) and row.get("agent_id") == settings.cursor_agent_id]
    except (OSError, ValueError, TypeError):
        st.warning("The Composer run ledger could not be read.")
        return []


def _overview(records, runs, settings) -> None:
    finished = [row for row in runs if row.get("status") == "finished"]
    metrics = st.columns(4)
    indexed_pages = sum(len(_indexed_pages(record)) for record in records)
    total_pages = sum(record.page_count for record in records)
    for column, (name, value) in zip(metrics, [
        ("Indexed PDFs", len(records)),
        ("Pages represented", f"{indexed_pages} / {total_pages}"),
        ("Searchable chunks", sum(len(record.chunks) for record in records)),
        ("Completed Composer runs", len(finished)),
    ], strict=True):
        column.metric(name, value, border=True)

    library, activity = st.columns([1, 1.12], gap="large")
    with library:
        st.subheader("Collection coverage")
        st.caption("Page coverage counts pages represented in the searchable index.")
        if not records:
            st.info("Index a PDF to populate the collection.")
        for record in records[:5]:
            with st.container(border=True):
                st.markdown(f"**{record.filename}**")
                coverage = len(_indexed_pages(record))
                st.progress(coverage / max(1, record.page_count), text=f"{coverage} of {record.page_count} pages represented")
                st.caption(f"{record.classification.replace('_', ' ').title()} · {_ocr_label(record)}")
        st.button("Open Library", on_click=_navigate, args=("Library",))
    with activity:
        st.subheader("Recent Composer analyses")
        if settings.llm_provider == "cursor_composer":
            st.caption(f"{len(runs)} of {settings.cursor_max_runs} submission slots recorded")
        if any(row.get("status") in {"pending", "submitted"} for row in runs):
            st.warning("A run is awaiting reconciliation. Check the original request or the Cursor run history.")
        if not finished:
            st.info("Completed Cloud Agent analyses will appear here with their saved evidence.")
        for run in reversed(finished[-8:]):
            if "display_answer" not in run:
                continue
            with st.expander(run.get("question") or run["run_id"]):
                st.caption(f"Saved analysis · {run.get('document', '')}")
                st.write(run["display_answer"])
                _inference_caption(run)
                if run.get("citations"):
                    st.button("Open saved analysis", key=f"saved:{run['run_id']}", on_click=_open_saved_analysis,
                              args=(run,))
                if run.get("fields"):
                    st.dataframe(pd.DataFrame(run["fields"]), hide_index=True)
                for warning in run.get("warnings", []):
                    st.warning(warning)
                for source in run.get("citations", []):
                    st.caption(f"{source.get('filename')} · page {source['page_start']} · {source['cite_id']}")
                    st.write(source["excerpt"])


def _indexed_pages(record) -> set[int]:
    return {page for chunk in record.chunks for page in range(chunk.page_start, chunk.page_end + 1)}


def _ocr_label(record) -> str:
    if record.pages_ocr is None:
        return next((warning.rstrip(".") for warning in record.warnings if warning.startswith(("OCR-required pages:", "OCR is off"))), "OCR coverage unrecorded")
    if any(warning.startswith("OCR is off") for warning in record.warnings):
        return "OCR disabled for image-backed pages"
    count = len(record.pages_ocr)
    return f"OCR requested on {count} page{'s' if count != 1 else ''}" if count else "No OCR required"


def _library(workbench, records) -> None:
    upload_col, library_col = st.columns([0.78, 1.4], gap="large")
    with upload_col:
        with st.container(border=True):
            st.subheader("Index a PDF")
            ocr = st.toggle("OCR scanned pages", value=workbench.settings.ocr)
            upload = st.file_uploader(f"PDF · up to {workbench.settings.max_upload_mb} MB", type="pdf")
            if st.button("Index document", type="primary", disabled=upload is None, width="stretch"):
                if _index_upload(workbench, upload, ocr):
                    st.rerun()
        with st.container(border=True):
            st.subheader("Helios sample library")
            st.caption("Synthetic technical specification, operational records, and a scanned invoice.")
            if st.button("Index the Helios library", width="stretch"):
                try:
                    _index_corpus(workbench)
                    st.rerun()
                except (DocumentParseError, OSError) as exc:
                    st.error(str(exc))
            for label, relative_path in (
                ("Index sample agreement", "services_agreement.pdf"),
                ("Index Docling report for local inspection", "corpus/docling_technical_report.pdf"),
            ):
                if st.button(label, width="stretch"):
                    sample = ROOT / "samples" / relative_path
                    try:
                        _index_path(workbench, sample, sample.name, ocr=False)
                        st.rerun()
                    except (DocumentParseError, OSError) as exc:
                        st.error(str(exc))
    with library_col:
        query = st.text_input("Search library", placeholder="Filename or document class")
        matching = [record for record in records if query.casefold() in f"{record.filename} {record.classification}".casefold()]
        st.caption(f"{len(matching)} of {len(records)} documents")
        if not matching:
            st.info("No documents match this search." if records else "Your indexed documents will appear here.")
        for record in matching:
            with st.container(border=True):
                st.markdown(f"#### {record.filename}")
                st.caption(f"{record.classification.replace('_', ' ').title()} · {record.page_count} PDF pages · {len(record.chunks)} chunks")
                st.write(record.classification_reason)
                processed = f"{record.pages_processed} of {record.page_count} pages processed · " if record.pages_processed is not None else ""
                st.caption(processed + _ocr_label(record))
                if workbench.cloud_eligible(record):
                    st.caption("Synthetic sample eligible for Composer")
                st.button("Open in Document Analyst", key=f"open:{record.doc_id}",
                          on_click=_open_document, args=(record.doc_id,))
                with st.expander("Indexed evidence and processing notes"):
                    for warning in record.warnings:
                        st.warning(warning)
                    _chunks(record)
                    if st.checkbox("Remove this index and its local PDF", key=f"confirm:{record.doc_id}"):
                        if st.button("Remove document", key=f"remove:{record.doc_id}"):
                            workbench.delete(record.doc_id)
                            st.rerun()


def _open_document(doc_id: str) -> None:
    st.session_state["doc_id"] = doc_id
    st.session_state["active_document"] = doc_id
    _navigate("Document Analyst")


def _open_saved_analysis(run: dict) -> None:
    st.session_state["saved_run"] = run["run_id"]
    source = run["citations"][0]
    if source.get("doc_id"):
        _focus_doc(source["doc_id"], source["chunk_id"], source["page_start"])
    _navigate("Document Analyst")


def _document_workspace(page, workbench, records, use_rerank, composer, runs) -> None:
    if page == "Document Analyst" and st.session_state.get("saved_run"):
        saved = next((run for run in runs if run["run_id"] == st.session_state["saved_run"]), None)
        if saved:
            _saved_analysis_workspace(workbench, records, saved)
            return
    controls, options = st.columns([1.1, 1], gap="large")
    with controls:
        by_id = {record.doc_id: record for record in records}
        if st.session_state.get("active_document") not in by_id:
            preferred = st.session_state.get("doc_id")
            st.session_state["active_document"] = preferred if preferred in by_id else records[0].doc_id
        selected = st.selectbox("Active document", list(by_id), key="active_document", format_func=lambda doc: by_id[doc].filename)
    with options:
        scope = st.radio("Evidence scope", ["Active document", "Library"], horizontal=True) if page == "Document Analyst" else "Active document"
    st.session_state["doc_id"] = selected
    active = by_id[selected]
    if scope == "Library" and composer:
        st.caption("Library analysis sends evidence from eligible synthetic samples only.")
    viewer = by_id.get(st.session_state.get("viewer_id"), active) if scope == "Library" else active
    source, analysis = st.columns([1.02, 1], gap="large")
    with source:
        _viewer(workbench, viewer)
    with analysis:
        if page == "Document Analyst":
            st.subheader("Conversation")
            _conversation(workbench, active, use_rerank, scope == "Library")
        elif page == "Extraction":
            _extract(workbench, active, use_rerank)
        else:
            _workflow(workbench, active, use_rerank)


def _saved_analysis_workspace(workbench, records, run: dict) -> None:
    st.button("Back to live conversation", on_click=st.session_state.pop, args=("saved_run", None))
    by_id = {record.doc_id: record for record in records}
    viewer = by_id.get(st.session_state.get("viewer_id"))
    source, analysis = st.columns([1.02, 1], gap="large")
    with source:
        if viewer:
            _viewer(workbench, viewer)
        else:
            st.info("This source PDF is no longer in the library. The saved evidence is still available.")
    with analysis:
        st.subheader("Saved analysis")
        st.write(run.get("question", ""))
        st.markdown(run["display_answer"])
        if run.get("fields"):
            st.dataframe(pd.DataFrame(run["fields"]), hide_index=True)
        _render_answer_meta({"inference": run, "citations": run.get("citations", []),
                             "warnings": run.get("warnings", [])}, None, "saved-analysis")


def _viewer(workbench, record) -> None:
    with st.container(border=True):
        st.subheader("Source document")
        st.caption(record.filename)
        key = f"page:{record.doc_id}"
        chosen = st.number_input("Page", min_value=1, max_value=max(1, record.page_count), step=1, key=key)
        focus = st.session_state.get(f"focus:{record.doc_id}")
        chunk = next((chunk for chunk in record.chunks if chunk.chunk_id == focus), None)
        boxes = [box for box in (chunk.boxes or []) if box["page"] == chosen] if chunk else []
        note = f"Highlighted evidence · {focus}" if boxes else "Choose a citation to open its source page."
        if chunk and chunk.page_start <= chosen <= chunk.page_end and not boxes:
            note = f"Source page · {focus} · highlight geometry unavailable"
        _show_page(workbench.source_pdf(record.doc_id), chosen, boxes, caption=note)


def _evaluation() -> None:
    cols = st.columns(3)
    cols[0].metric("Held-out questions", 8, border=True)
    cols[1].metric("Source-text chunks", 108, border=True)
    cols[2].metric("Retrieval depth", 5, border=True)
    modes = pd.DataFrame([
        ("BM25", 1.000, 0.938, 1.000, 0.0002),
        ("Dense", 1.000, 1.000, 1.000, 0.0177),
        ("Hybrid", 1.000, 1.000, 1.000, 0.0177),
        ("Hybrid + rerank", 1.000, 1.000, 1.000, 0.4765),
    ], columns=["Mode", "Recall@5", "MRR", "Page accuracy", "Mean latency (s)"])
    st.subheader("Recorded BGE comparison")
    st.dataframe(modes, hide_index=True, column_config={
        name: st.column_config.NumberColumn(format="%.4f" if name == "Mean latency (s)" else "%.3f")
        for name in modes.columns[1:]
    })
    st.bar_chart(modes, x="Mode", y="Mean latency (s)", horizontal=True, color="#147b83")
    st.info("Dense and hybrid tied on all measured accuracy metrics. Reranking increased mean latency without an accuracy gain on this set.")
    st.caption("The eight questions use a small, easy corpus built from source text. OCR, parsed-PDF quality, and answer correctness were outside this benchmark. Source: scripts/eval_retrieval_bge.py.")


def _show_page(pdf_path: Path, page_number: int, boxes: list[dict], *, caption: str) -> None:
    if not pdf_path.is_file():
        st.info("The PDF file is not on disk yet.")
        return
    try:
        image = render_page(pdf_path, page_number, boxes)
    except Exception as exc:
        st.error(f"Could not render page {page_number} ({type(exc).__name__}).")
        return
    st.image(image, caption=caption, width="stretch")


def _index_path(workbench: Workbench, path: Path, filename: str, *, ocr: bool) -> None:
    with st.status(f"Indexing {filename}", expanded=True) as status:
        record = workbench.ingest(path, filename, on_status=status.write, ocr=ocr)
        status.update(label=f"Indexed {record.filename}", state="complete")
    st.session_state["doc_id"] = record.doc_id


def _index_corpus(workbench: Workbench) -> None:
    folder = ROOT / "samples" / "corpus"
    files = [
        ("helios_parts_spec.pdf", False),
        ("helios_ops_runbook.pdf", False),
        ("helios_q3_report.pdf", False),
        ("helios_invoice_scan.pdf", True),
    ]
    for name, scan in files:
        path = folder / name
        if path.is_file():
            _index_path(workbench, path, name, ocr=scan)


def _index_upload(workbench: Workbench, upload, ocr: bool) -> bool:
    suffix = Path(upload.name).suffix.lower() or ".pdf"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(upload.getvalue())
        temporary = Path(handle.name)
    try:
        _index_path(workbench, temporary, upload.name, ocr=ocr)
        return True
    except (DocumentParseError, GenerationError, OSError) as exc:
        st.error(str(exc))
        return False
    finally:
        temporary.unlink(missing_ok=True)


def _conversation(workbench, record, use_rerank: bool, library: bool) -> None:
    identity = "__library__" if library else record.doc_id
    history = st.session_state.setdefault("chats", {}).setdefault(identity, [])
    if not history:
        st.info("Ask a question grounded in the indexed evidence. Follow-ups use this conversation for context.")
    else:
        st.button("Clear conversation", key=f"clear:{identity}", on_click=history.clear)
    for index, message in enumerate(history):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_answer_meta(message, record if not library else None, f"{identity}-{index}")
    question = st.chat_input("Ask across the library" if library else "Ask about this PDF", key=f"ask:{identity}")
    if not question:
        return
    prior = [{"role": item["role"], "content": item["content"]} for item in history]
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving evidence and generating an answer…"):
                result = (workbench.ask_library(question, prior, use_rerank=use_rerank) if library
                          else workbench.ask(record.doc_id, question, prior, use_rerank=use_rerank))
        except (GenerationError, KeyError) as exc:
            st.error(str(exc))
            return
        st.markdown(result.text)
        payload = _result_payload(result)
        _render_answer_meta(payload, record if not library else None, f"{identity}-{len(history)+1}")
    history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": result.text, **payload}])


def _extract(workbench, record, use_rerank: bool) -> None:
    st.subheader("Field extraction & summaries")
    mode = st.radio("Mode", ["Structured fields", "Summarise"], horizontal=True)
    preset = st.selectbox("Preset", ["Custom"] + list(PRESETS))
    default = "" if preset == "Custom" else PRESETS[preset]
    instruction = st.text_area("Instruction", value=default, height=100, key=f"instruction:{record.doc_id}:{preset}")
    token = (record.doc_id, mode, instruction)
    if mode == "Summarise":
        st.caption("Long-document summaries use chunk digests that can omit middle text and table rows.")
    if st.button("Run analysis", type="primary", width="stretch"):
        try:
            with st.spinner("Reading the indexed evidence…"):
                result = (workbench.summarise(record.doc_id, focus=instruction) if mode == "Summarise"
                          else workbench.extract(record.doc_id, instruction, use_rerank=use_rerank))
            st.session_state["extract_token"] = token
            st.session_state["extract_result"] = result
        except GenerationError as exc:
            st.error(str(exc))
    result = st.session_state.get("extract_result") if st.session_state.get("extract_token") == token else None
    if result is not None:
        _inference_caption(result.inference)
        st.caption(f"{result.chunks_used} of {result.chunks_total} chunks in context")
        for warning in result.warnings:
            st.warning(warning)
        if result.summary:
            st.markdown(result.summary)
        if result.fields:
            st.subheader("Fields and evidence")
            st.dataframe(pd.DataFrame(result.fields), hide_index=True)
        _exports(asdict(result), result.fields, "extraction")
        if result.citations:
            st.subheader("Citations")
            _citation_cards(result.citations, record, "extract")
    _parser_tables(record)


def _exports(payload: dict, fields: list[dict], name: str) -> None:
    columns = st.columns(2)
    columns[0].download_button("Download JSON", json.dumps(payload, indent=2), f"{name}.json",
                               mime="application/json", width="stretch")
    if fields:
        frame = pd.DataFrame(fields)
        # Prefix spreadsheet control characters before exporting untrusted values.
        for column in frame.columns:
            frame[column] = frame[column].map(
                lambda value: "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value
            )
        columns[1].download_button("Download CSV", frame.to_csv(index=False), f"{name}.csv", mime="text/csv", width="stretch")


def _parser_tables(record) -> None:
    st.subheader("Parser tables")
    st.caption("Text-position grids are recovered and unverified. Merged-cell span geometry may be incomplete.")
    tables = tables_from_chunks(record.chunks)
    if not tables:
        st.info("The parser did not detect a table in this document.")
    for table in tables:
        part = f" · part {table['part']}/{table['parts']}" if table.get("part") else ""
        st.markdown(f"**{table['section']}** · page {table['page']} · `{table['citation_id']}`{part}")
        st.dataframe(pd.DataFrame(table["rows"], columns=table["columns"]), hide_index=True)
        st.button("Show table on page", key=f"table:{table['citation_id']}", on_click=_focus_doc,
                  args=(record.doc_id, table["citation_id"], table["page"]))


def _workflow(workbench, record, use_rerank: bool) -> None:
    st.subheader(f"{record.classification.replace('_', ' ').title()} checklist")
    st.write(instruction_for(record.classification))
    path = workbench.workspace.path_for(record.doc_id) / "workflow.json"
    payload = None
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st.warning("The saved workflow could not be opened.")
    if st.button("Run class workflow", type="primary", width="stretch"):
        try:
            with st.spinner("Checking extracted fields against their sources…"):
                payload = workbench.run_workflow(record.doc_id, use_rerank=use_rerank)
        except GenerationError as exc:
            st.error(str(exc))
    if payload is None:
        return
    decision = payload.get("decision", "review")
    render = {"pass": st.success, "fail": st.error}.get(decision, st.warning)
    render(f"{decision.title()} · {record.filename}")
    _inference_caption(payload.get("inference"))
    st.caption(f"Saved workflow · {payload.get('created_at', '')}")
    if payload.get("summary"):
        st.markdown(payload["summary"])
    for label, key in (("Accepted fields", "accepted_fields"), ("Fields requiring review", "rejected_fields")):
        if payload.get(key):
            st.subheader(label)
            st.dataframe(pd.DataFrame(payload[key]), hide_index=True)
    for warning in payload.get("warnings", []):
        st.warning(warning)
    _exports(payload, payload.get("fields", []), "workflow")


def _inference_caption(receipt) -> None:
    if not receipt or not receipt.get("run_id"):
        return
    reported = receipt.get("reported_model")
    configured = receipt.get("configured_model") or "composer-2.5"
    model = f"Cursor reported {reported}" if reported else f"{configured} configured via dashboard · REST model identity unavailable"
    elapsed = receipt.get("duration_ms") or receipt.get("latency_ms")
    latency = f" · {elapsed / 1000:.1f} s" if isinstance(elapsed, (int, float)) else ""
    st.caption(f"Cursor Cloud Agent · {model}{latency} · Run {receipt['run_id']}")


def _chunks(record) -> None:
    rows = []
    for chunk in record.chunks:
        rows.append(
            {
                "id": chunk.chunk_id,
                "type": chunk.kind,
                "pages": str(chunk.page_start) if chunk.page_start == chunk.page_end else f"{chunk.page_start}–{chunk.page_end}",
                "section": chunk.section_label,
                "chars": len(chunk.text),
                "preview": chunk.text[:180].replace("\n", " "),
            }
        )
    if not rows:
        st.info("No chunks were produced.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    choice = st.selectbox("Open a chunk", [row["id"] for row in rows], key=f"chunk:{record.doc_id}")
    chunk = next(item for item in record.chunks if item.chunk_id == choice)
    st.code(chunk.prompt_block(), language="markdown")
    if chunk.table_rows and chunk.table_columns:
        st.dataframe(pd.DataFrame(chunk.table_rows, columns=chunk.table_columns), hide_index=True)


def _result_payload(result) -> dict:
    return {
        "citations": [_citation_dict(item) for item in result.citations],
        "uncited": result.uncited,
        "unknown": result.unknown_citations,
        "model": result.model,
        "inference": result.inference,
        "warnings": list(getattr(result, "warnings", []) or []),
        "hits": [
            {
                "id": hit.cite_id or hit.chunk.chunk_id,
                "chunk_id": hit.chunk.chunk_id,
                "doc_id": hit.doc_id,
                "filename": hit.filename,
                "page": hit.chunk.page_start,
                "section": hit.chunk.section_label,
                "kind": hit.chunk.kind,
                "score": round(hit.score, 4),
                "dense_rank": hit.dense_rank,
                "bm25_rank": hit.bm25_rank,
                "rerank_score": None if hit.rerank_score is None else round(hit.rerank_score, 3),
                "excerpt": hit.chunk.text[:500],
            }
            for hit in result.hits
        ],
    }


def _citation_dict(citation) -> dict:
    return {
        "chunk_id": citation.chunk_id,
        "cite_id": citation.cite_id,
        "doc_id": citation.doc_id,
        "filename": citation.filename,
        "page_start": citation.page_start,
        "page_end": citation.page_end,
        "section": citation.section,
        "kind": citation.kind,
        "excerpt": citation.excerpt,
        "table_columns": citation.table_columns,
        "table_rows": citation.table_rows,
    }


def _focus_doc(doc_id: str, chunk_id: str, page: int) -> None:
    st.session_state["viewer_id"] = doc_id
    st.session_state[f"focus:{doc_id}"] = chunk_id
    st.session_state[f"page:{doc_id}"] = int(page)


def _render_answer_meta(message: dict, record, key_prefix: str) -> None:
    if message.get("inference"):
        _inference_caption(message["inference"])
    elif message.get("model") and message["model"] != "composer-2.5":
        st.caption(f"Model {message['model']}")
    for warning in message.get("warnings") or []:
        st.warning(warning)
    if message.get("unknown"):
        st.warning("Removed citations the model invented: " + ", ".join(message["unknown"]))
    if message.get("uncited"):
        st.warning("These sentences have no citation: " + " ".join(message["uncited"][:3]))
    citations = message.get("citations") or []
    if citations:
        st.markdown("**Cited**")
        _citation_cards(citations, record, key_prefix)
    hits = message.get("hits") or []
    if hits:
        with st.expander("Retrieved sources"):
            for hit in hits:
                ranks = []
                if hit.get("bm25_rank"):
                    ranks.append(f"BM25 #{hit['bm25_rank']}")
                if hit.get("dense_rank"):
                    ranks.append(f"dense #{hit['dense_rank']}")
                if hit.get("rerank_score") is not None:
                    ranks.append(f"rerank {hit['rerank_score']}")
                file_bit = f"{hit['filename']} · " if hit.get("filename") else ""
                st.markdown(
                    f"`{hit['id']}` · {file_bit}p.{hit['page']} · {hit['kind']} · {hit['section']} · "
                    + ", ".join(ranks)
                )
                st.write(hit["excerpt"])


def _citation_cards(citations, record, key_prefix: str) -> None:
    for index, citation in enumerate(citations):
        pages = citation["page_start"] if isinstance(citation, dict) else citation.page_start
        page_end = citation["page_end"] if isinstance(citation, dict) else citation.page_end
        page_label = f"p.{pages}" if pages == page_end else f"p.{pages}–{page_end}"
        chunk_id = citation["chunk_id"] if isinstance(citation, dict) else citation.chunk_id
        cite_id = (citation.get("cite_id") if isinstance(citation, dict) else citation.cite_id) or chunk_id
        doc_id = (citation.get("doc_id") if isinstance(citation, dict) else citation.doc_id) or (
            record.doc_id if record is not None else ""
        )
        filename = (citation.get("filename") if isinstance(citation, dict) else citation.filename) or ""
        section = citation["section"] if isinstance(citation, dict) else citation.section
        kind = citation["kind"] if isinstance(citation, dict) else citation.kind
        excerpt = citation["excerpt"] if isinstance(citation, dict) else citation.excerpt
        columns = citation["table_columns"] if isinstance(citation, dict) else citation.table_columns
        rows = citation["table_rows"] if isinstance(citation, dict) else citation.table_rows
        file_bit = f"{filename} · " if filename else ""
        with st.container(border=True):
            st.markdown(f"`{cite_id}` · {file_bit}{page_label} · {kind} · {section}")
            if columns and rows:
                st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True)
            else:
                st.write(excerpt)
            if doc_id:
                for page in range(pages, page_end + 1):
                    label = "Show on page" if pages == page_end else f"Show on page {page}"
                    st.button(label, key=f"{key_prefix}-{doc_id}-{chunk_id}-{index}-{page}",
                              on_click=_focus_doc, args=(doc_id, chunk_id, page))


if __name__ == "__main__":
    main()
