"""Document Intelligence Workbench.

Run from the repository root:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import hmac
import json
import re
import shutil
from collections import Counter
from uuid import uuid4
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
from diw.parsing import DocumentParseError, IngestionCancelled
from diw.pipeline import CloudAccessError, Workbench
from diw.preview import PDFIUM_LOCK, render_page
from diw.types import Citation
from diw.classify import DOCUMENT_TYPES
from diw.workflows import instruction_for
from ingestion_jobs import IngestionJob, IngestionJobs

st.set_page_config(page_title="Document Intelligence Workbench", layout="wide", initial_sidebar_state="auto")
st.markdown(
    """
    <style>
      .block-container {padding: 3.75rem 2.65rem 2rem; max-width: 1280px;}
      [data-testid="stSidebar"] {background: #f4f6f8; border-right: 1px solid #e4e8ee;}
      [data-testid="stSidebarContent"] > div {padding-top: 1.25rem;}
      [data-testid="stSidebar"] button {text-align: left; justify-content: flex-start !important; border-color: transparent;}
      [data-testid="stSidebar"] button p {overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
      .brand {font-size: 1rem; font-weight: 700; letter-spacing: -.025em; margin: .75rem 0 1rem;}
      h1 {letter-spacing: -.055em; font-weight: 690; font-size: 2.55rem;}
      h2, h3 {letter-spacing: -.035em;}
      [data-testid="stCaptionContainer"] {color: #546274;}
      [data-testid="stVerticalBlockBorderWrapper"] {border-color: #e1e6ec;}
      [data-testid="stImage"] img {border: 1px solid #dfe5ed;}
      [data-testid="stChatMessage"] {background: transparent; padding: .65rem 0; gap: .55rem;}
      [data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] {display: none;}
      [data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {max-width: 100%;}
      [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {justify-content: flex-end;}
      [data-testid="stChatMessageContent"][aria-label="Chat message from user"] {
        width: fit-content; max-width: min(88%, 44rem); background: #eef1f5;
        padding: .7rem 1rem; border-radius: 1rem;
      }
      [data-testid="stChatMessageContent"][aria-label="Chat message from user"] p {margin: 0;}
      [data-testid="stChatInput"] {max-width: 790px; margin-inline: auto;}
      [data-testid="stChatInput"] textarea {min-height: 52px;}
      [data-testid="stText"] {white-space: pre-wrap; overflow-wrap: anywhere;}
      [data-testid="stAppDeployButton"] {display: none;}
      [class*="st-key-citation_"] button {min-height: 2rem; padding: .2rem .6rem; border-radius: 999px;}
      .st-key-chat_body {max-width: 790px; margin-inline: auto;}
      .st-key-chat_intro {margin-top: clamp(2rem, 10vh, 7rem);}
      .st-key-scope, .st-key-scope_title {max-width: 790px; margin-inline: auto;}
      @media(max-width: 900px) {
        .block-container {padding-inline: 1.25rem;}
        [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
        .st-key-split [data-testid="stColumn"] {min-width: min(100%, 340px);}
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


@st.cache_resource
def get_ingestion_jobs() -> IngestionJobs:
    return IngestionJobs()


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


CLOUD_NOTICE = (
    "Relevant excerpts and your questions will be sent to an external AI service. "
    "Enable this only for public, synthetic, or otherwise authorized non-confidential documents."
)


def main() -> None:
    settings = load_settings()
    if not _gate(settings.app_password):
        return
    workbench = get_workbench()
    records = sorted(workbench.list_documents(), key=lambda item: item.created_at, reverse=True)
    by_id = {record.doc_id: record for record in records}
    runs = _saved_runs(settings)
    _sidebar(runs)
    page = st.session_state.get("workspace", "Conversation")
    if page == "Documents":
        _documents(workbench, records)
    elif page == "Advanced tools":
        _advanced(workbench, by_id, runs)
    elif page == "Saved answer":
        run = next((run for run in runs if run.get("run_id") == st.session_state.get("saved_run")), None)
        if run and run.get("display_answer"):
            _saved_answer(workbench, by_id, run)
        else:
            st.info("This saved answer is unavailable.")
    else:
        _conversation(workbench, by_id)


def _sidebar(runs) -> None:
    with st.sidebar:
        st.markdown('<div class="brand">Document Intelligence Workbench</div>', unsafe_allow_html=True)
        st.button("New conversation", icon=":material/add:", width="stretch", on_click=_new_conversation)
        st.button("Documents", icon=":material/folder_open:", width="stretch", on_click=_navigate, args=("Documents",))
        st.button("Upload PDF", icon=":material/upload:", width="stretch", on_click=_navigate, args=("Documents",))
        chats = st.session_state.setdefault("conversations", {})
        recent = [(key, entry["turns"][0]["content"]) for key, entry in chats.items() if entry["turns"]]
        saved = [run for run in reversed(runs) if run.get("display_answer") and run.get("question") and run.get("run_id")]
        if recent:
            st.caption("Recent conversations")
            for key, question in reversed(recent[-6:]):
                st.button(_short_title(question), key=f"recent:{key}", width="stretch", help=question,
                          on_click=_resume_chat, args=(key,))
        if saved:
            st.caption("Saved answers")
            for run in saved[:6]:
                _saved_button(run)
            if len(saved) > 6:
                with st.expander("Earlier saved answers"):
                    for run in saved[6:]:
                        _saved_button(run)
        st.divider()
        st.button("Advanced tools", icon=":material/tune:", width="stretch", on_click=_navigate, args=("Advanced tools",))


def _saved_button(run: dict) -> None:
    question = run["question"]
    st.button(_short_title(question), key=f"saved:{run['run_id']}", width="stretch", help=question,
              on_click=_open_saved_answer, args=(run["run_id"],))


def _short_title(question: str) -> str:
    return question if len(question) <= 48 else question[:45].rstrip() + "…"


def _navigate(page: str) -> None:
    st.session_state["workspace"] = page
    st.session_state.pop("viewer_id", None)


def _new_conversation(scope=None) -> None:
    key = uuid4().hex
    if scope is None:
        conversations = st.session_state.get("conversations", {})
        scope = conversations.get(st.session_state.get("active_chat"), {}).get("scope", [])
    st.session_state.setdefault("conversations", {})[key] = {"scope": scope, "turns": []}
    _resume_chat(key)


def _resume_chat(key: str) -> None:
    st.session_state["active_chat"] = key
    _navigate("Conversation")


def _open_saved_answer(run_id: str) -> None:
    st.session_state["saved_run"] = run_id
    _navigate("Saved answer")


def _saved_runs(settings) -> list[dict]:
    path = settings.data_dir / "cursor_composer_ledger.json"
    if not path.is_file():
        return []
    try:
        runs = json.loads(path.read_text(encoding="utf-8"))
        return [
            row for row in runs
            if isinstance(row, dict) and row.get("agent_id", settings.cursor_agent_id) == settings.cursor_agent_id
        ]
    except (OSError, ValueError, TypeError):
        st.warning("The Composer run ledger could not be read.")
        return []


def _documents(workbench, records) -> None:
    st.title("Documents")
    with st.container(border=True):
        upload = st.file_uploader("Upload a PDF", type="pdf", key="pdf_upload",
                                  help=f"Up to {workbench.settings.max_pages} pages and "
                                       f"{workbench.settings.max_upload_mb} MB. Files are read locally.")
        if workbench.settings.llm_provider == "cursor_composer" and workbench.settings.cursor_ai_always_on:
            st.caption("AI analysis is enabled for this workspace. Add PDFs you’re authorized to share with Cursor.")
        jobs = get_ingestion_jobs()
        with st.container(horizontal=True):
            if st.button("Add to workspace", type="primary", disabled=upload is None or jobs.active):
                _index_upload(workbench, upload, jobs)
            if st.button("Load Helios samples", disabled=jobs.active):
                if jobs.start("Helios samples", lambda job: _index_corpus(workbench, job)):
                    st.rerun()
        _ingestion_progress(jobs)
        if notice := st.session_state.pop("ingestion_notice", None):
            kind, message = notice
            if kind == "success":
                st.success(message)
            elif kind == "warning":
                st.warning(message)
            else:
                st.error(message)
    if not records:
        return
    names = {record.doc_id: record for record in records}
    if ingested := st.session_state.pop("select_ingested_document", None):
        st.session_state["library_id"] = ingested
    selected = st.session_state.get("library_id")
    if selected not in names:
        st.session_state["library_id"] = records[0].doc_id
    record = names[st.selectbox("Document", list(names), key="library_id", format_func=lambda key: names[key].filename)]
    with st.container(key="split"):
        if st.session_state.get("viewer_id") in names:
            detail, source = st.columns([1.05, 1], gap="large")
        else:
            detail, source = st.container(), None
        with detail:
            st.subheader(record.filename)
            _document_coverage(record)
            if record.truncated and record.page_count <= workbench.settings.max_pages:
                if st.button("Rebuild full index", key=f"rebuild:{record.doc_id}", disabled=jobs.active):
                    def rebuild(job):
                        return workbench.ingest(workbench.source_pdf(record.doc_id), record.filename,
                                                on_status=job.update, cancelled=job.cancelled.is_set)
                    if jobs.start(record.filename, rebuild):
                        st.rerun()
            _authorization(workbench, record)
            with st.container(horizontal=True):
                st.button("Chat with this document", on_click=_new_conversation, args=([record.doc_id],))
                st.button("Open PDF", on_click=_focus_doc, args=(record.doc_id, "", 1))
            _local_search(workbench, record)
            with st.expander("Technical details"):
                st.write(workbench.classification(record.doc_id)["classification_reason"])
                for warning in record.warnings:
                    st.write(warning)
                if record.page_status:
                    st.dataframe(
                        [{"Page": page, "Status": status, "Method": record.page_methods.get(page, "—")}
                         for page, status in record.page_status.items()],
                        hide_index=True,
                    )
                _chunks(record)
                if st.checkbox("Remove this local document and its index", key=f"confirm:{record.doc_id}"):
                    if st.button("Remove document", key=f"remove:{record.doc_id}"):
                        workbench.delete(record.doc_id)
                        st.session_state.pop("viewer_id", None)
                        st.rerun()
        if source:
            with source:
                _viewer(workbench, names[st.session_state["viewer_id"]])


def _document_coverage(record) -> None:
    if record.truncated:
        st.warning("This is an earlier partial index. Rebuild it or re-upload the PDF for full coverage.")
    if record.page_status:
        counts = Counter(record.page_status.values())
        st.caption(f"{record.page_count} pages · {counts['readable']} readable · {counts['blank']} blank · "
                   f"{counts['failed']} failed · {counts['unprocessed']} unprocessed")
        if counts["failed"] or counts["unprocessed"]:
            st.warning("Some pages could not be read or were outside the processing limit. Check the PDF before relying on an answer.")
    else:
        st.caption(f"{record.page_count} pages · Full page-by-page status is unavailable for this older index.")
        if record.pages_failed or record.truncated:
            st.warning("Some pages were not fully read. Check the PDF before relying on an answer.")
    if any(note.startswith("OCR is off") for note in record.warnings):
        st.warning("Text inside scanned images may be missing because text recognition was turned off.")
    if any("incomplete extraction" in note.lower() or "text-position grid" in note for note in record.warnings):
        st.warning("Some text or table cells were recovered from the PDF text layer. Verify the affected values on the original pages.")


def _authorization(workbench, record) -> None:
    if workbench.settings.llm_provider != "cursor_composer":
        return
    if workbench.settings.cursor_ai_always_on:
        return
    if workbench.cloud_eligible(record):
        st.caption("AI analysis enabled for this PDF. Revoking approval stops future submissions. Earlier remote history is retained.")
        if st.button("Revoke AI access", key=f"revoke:{record.doc_id}"):
            workbench.set_cloud_approval(record.doc_id, record.sha256, approved=False)
            st.rerun()
        return
    st.markdown("**Local only**")
    st.caption(CLOUD_NOTICE)
    with st.form(f"authorize:{record.doc_id}"):
        confirmed = st.checkbox("I confirm I’m authorized to share this document for AI analysis.")
        if st.form_submit_button("Enable AI analysis"):
            if not confirmed:
                st.warning("Confirm that you can share this document first.")
            else:
                try:
                    workbench.set_cloud_approval(record.doc_id, record.sha256, approved=True)
                    st.rerun()
                except CloudAccessError as exc:
                    st.warning(str(exc))


def _local_search(workbench, record) -> None:
    with st.expander("Search this document locally", expanded=st.session_state.get("local_results", ("", []))[0] == record.doc_id):
        with st.form(f"local:{record.doc_id}"):
            question = st.text_input("Search terms or question")
            if st.form_submit_button("Search") and question.strip():
                try:
                    hits = workbench.search(record.doc_id, question, use_rerank=workbench.settings.rerank)
                except GenerationError as exc:
                    st.info(str(exc))
                else:
                    st.session_state["local_results"] = (record.doc_id, [_citation_dict(_hit_citation(hit)) for hit in hits])
        key, cites = st.session_state.get("local_results", ("", []))
        if key == record.doc_id:
            if cites:
                _source_cards(cites[:5], record, "local")
            else:
                st.info("No matching text was found.")


def _hit_citation(hit):
    return Citation.from_chunk(hit.chunk, doc_id=hit.doc_id, filename=hit.filename, cite_id=hit.cite_id)


def _advanced(workbench, by_id, runs) -> None:
    st.title("Advanced tools")
    page = st.radio("Tool", ["Extraction", "Workflows", "Evaluation"], horizontal=True, label_visibility="collapsed")
    if page == "Evaluation":
        _evaluation()
        return
    if not by_id:
        st.info("Add a PDF to use these tools.")
        return
    selected = st.selectbox("Document", list(by_id), format_func=lambda key: by_id[key].filename, key="advanced_doc")
    record = by_id[selected]
    with st.container(key="split"):
        viewer = by_id.get(st.session_state.get("viewer_id"))
        if viewer:
            content, source = st.columns([1.12, 1], gap="large")
        else:
            content, source = st.container(), None
        with content:
            use_rerank = workbench.settings.rerank
            with st.expander("Technical details"):
                use_rerank = st.toggle("Rerank evidence", value=use_rerank)
                if workbench.settings.llm_provider == "cursor_composer":
                    st.write(f"Composer runs available locally: {max(0, workbench.settings.cursor_max_runs - len(runs))}")
            if page == "Extraction":
                _extract(workbench, record, use_rerank, runs)
            else:
                _workflow(workbench, record, use_rerank)
        if source:
            with source:
                _viewer(workbench, viewer)


def _saved_answer(workbench, by_id, run: dict) -> None:
    st.title("Saved answer")
    citations = run.get("citations") or []
    with st.container(key="split"):
        viewer = by_id.get(st.session_state.get("viewer_id"))
        if st.session_state.get("viewer_id") and not viewer:
            st.info("The source PDF is no longer in the workspace. Its saved quotation is still available.")
        if viewer:
            answer, source = st.columns([1.15, 1], gap="large")
        else:
            answer, source = st.container(key="chat_body"), None
        with answer:
            _render_user(run.get("question", ""))
            _render_answer(run["display_answer"], {"inference": run, "citations": citations,
                           "warnings": run.get("warnings") or []}, None, "saved")
            if run.get("fields"):
                _display_fields(run["fields"])
                _exports(run, run["fields"], "extraction")
        if source:
            with source:
                _viewer(workbench, viewer)


def _viewer(workbench, record) -> None:
    with st.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown("**Source document**")
            st.button("Close", icon=":material/close:", key="close_viewer", on_click=_close_viewer)
        st.caption(record.filename)
        key = f"page:{record.doc_id}"
        chosen = st.number_input("Page", min_value=1, max_value=max(1, record.page_count), step=1, key=key)
        focus = st.session_state.get(f"focus:{record.doc_id}")
        saved_boxes = st.session_state.get(f"focus-boxes:{record.doc_id}")
        if saved_boxes is None:
            chunk = next((chunk for chunk in record.chunks if chunk.chunk_id == focus), None)
            saved_boxes = (chunk.boxes or []) if chunk else []
        boxes = [box for box in saved_boxes if box["page"] == chosen]
        note = f"Page {chosen} of {record.page_count}"
        if boxes:
            note += " · Evidence highlighted"
        _show_page(workbench.source_pdf(record.doc_id), chosen, boxes, caption=note)


def _close_viewer() -> None:
    st.session_state.pop("viewer_id", None)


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
    if not PDFIUM_LOCK.acquire(blocking=False):
        st.info("Page preview is available after the current PDF finishes reading.")
        return
    try:
        image = render_page(pdf_path, page_number, boxes)
    except Exception as exc:
        st.error(f"Could not render page {page_number} ({type(exc).__name__}).")
        return
    finally:
        PDFIUM_LOCK.release()
    st.image(image, caption=caption, width="stretch")


@st.fragment(run_every=0.5)
def _ingestion_progress(jobs: IngestionJobs) -> None:
    job = jobs.current
    if job is None:
        return
    if not job.future.done():
        st.info(f"Reading {job.label} · {job.progress}")
        if st.button("Cancel indexing", disabled=job.cancelled.is_set()):
            job.cancelled.set()
        if job.cancelled.is_set():
            st.caption("Stopping after the current batch…")
        return
    if st.session_state.get("handled_ingestion") == job.id:
        return
    st.session_state["handled_ingestion"] = job.id
    try:
        record = job.future.result()
    except IngestionCancelled as exc:
        st.session_state["ingestion_notice"] = ("warning", str(exc))
    except (DocumentParseError, OSError) as exc:
        st.session_state["ingestion_notice"] = ("error", str(exc))
    except Exception as exc:
        st.session_state["ingestion_notice"] = ("error", f"The PDF could not be indexed ({type(exc).__name__}).")
    else:
        if record is not None:
            st.session_state["select_ingested_document"] = record.doc_id
            st.session_state["ingestion_notice"] = ("success", f"{record.filename} is ready.")
    st.rerun()


def _index_corpus(workbench: Workbench, job: IngestionJob):
    folder = ROOT / "samples" / "corpus"
    files = [
        ("helios_parts_spec.pdf", False),
        ("helios_ops_runbook.pdf", False),
        ("helios_q3_report.pdf", False),
        ("helios_invoice_scan.pdf", True),
    ]
    record = None
    for name, scan in files:
        path = folder / name
        if path.is_file():
            record = workbench.ingest(path, name, ocr=scan, on_status=job.update, cancelled=job.cancelled.is_set)
    return record


def _index_upload(workbench: Workbench, upload, jobs: IngestionJobs) -> None:
    filename = upload.name
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
            temporary = Path(handle.name)
            upload.seek(0)
            shutil.copyfileobj(upload, handle, length=1024 * 1024)

        def ingest(job):
            try:
                return workbench.ingest(temporary, filename, on_status=job.update, cancelled=job.cancelled.is_set)
            finally:
                temporary.unlink(missing_ok=True)

        started = jobs.start(filename, ingest)
    except OSError:
        st.error("The upload could not be saved locally.")
        started = False
    if started:
        st.rerun()
    if temporary is not None:
        temporary.unlink(missing_ok=True)


def _conversation(workbench, by_id) -> None:
    with st.container(key="scope_title"):
        st.title("Document conversation")
    if not by_id:
        st.write("Upload a PDF to start a conversation.")
        st.button("Open Documents", on_click=_navigate, args=("Documents",))
        return
    chats = st.session_state.setdefault("conversations", {})
    if st.session_state.get("active_chat") not in chats:
        preferred = next((doc for doc, record in by_id.items() if record.filename == "helios_parts_spec.pdf"), next(iter(by_id)))
        _new_conversation([preferred])
    key = st.session_state["active_chat"]
    chat = chats[key]
    scope = [doc_id for doc_id in chat["scope"] if doc_id in by_id]
    with st.container(key="scope"):
        selection = st.multiselect("Documents in this conversation", list(by_id), default=scope,
                                   format_func=lambda doc: by_id[doc].filename, key=f"scope:{key}",
                                   placeholder="Select one or more documents")
        if selection != chat["scope"] and chat["turns"]:
            _new_conversation(selection)
            st.rerun()
        chat["scope"] = selection
        blocked = [by_id[doc].filename for doc in selection if not workbench.cloud_eligible(by_id[doc])]
        restricted = workbench.settings.llm_provider == "cursor_composer"
        if restricted and blocked:
            st.caption("Local only · " + ", ".join(blocked))
            st.button("Manage AI access in Documents", on_click=_navigate, args=("Documents",))
        elif selection:
            st.caption("Questions and relevant excerpts are sent to an external AI service.")
        if any(by_id[doc].truncated for doc in selection):
            st.warning("A selected PDF has an earlier partial index. Rebuild it in Documents for full coverage.")
    with st.container(key="split"):
        viewer = by_id.get(st.session_state.get("viewer_id"))
        if viewer:
            content, source = st.columns([1.15, 1], gap="large")
        else:
            content, source = st.container(key="chat_body"), None
        with content:
            turns = chat["turns"]
            if not turns:
                with st.container(key="chat_intro"):
                    st.subheader("What would you like to find?")
                    st.write("Ask about a document or compare details across the files you select.")
            for index, turn in enumerate(turns):
                if turn["role"] == "user":
                    _render_user(turn["content"])
                else:
                    _render_answer(turn["content"], turn, None, f"{key}_{index}")
            pending = chat.pop("pending", None)
            if pending:
                _render_user(pending)
                history = [{"role": turn["role"], "content": turn["content"]} for turn in turns]
                if restricted:
                    history = [turn for turn in history if turn["role"] == "user"][-3:]
                try:
                    with st.spinner("Reading your documents…"):
                        kwargs = dict(use_rerank=workbench.settings.rerank, history_token=chat.get("token", ""))
                        result = (workbench.ask(selection[0], pending, history, **kwargs) if len(selection) == 1
                                  else workbench.ask_library(pending, history, doc_ids=selection, **kwargs))
                except (GenerationError, KeyError) as exc:
                    _analysis_error(exc)
                else:
                    turns.extend([{"role": "user", "content": pending},
                                  {"role": "assistant", "content": result.text, **_result_payload(result)}])
                    chat["token"] = result.history_token
                    st.rerun()
        if source:
            with source:
                _viewer(workbench, viewer)
    question = st.chat_input("Ask about your documents", key=f"ask:{key}", max_chars=4000,
                             disabled=not selection or bool(restricted and blocked))
    if question and question.strip():
        chat["pending"] = question.strip()
        st.rerun()


def _render_user(question: str) -> None:
    with st.chat_message("user"):
        st.write(question)


def _extract(workbench, record, use_rerank: bool, runs) -> None:
    st.subheader("Extract fields or summarise")
    mode = st.radio("Mode", ["Structured fields", "Summarise"], horizontal=True)
    preset = st.selectbox("Preset", ["Custom"] + list(PRESETS))
    instruction = st.text_area("Instruction", value=PRESETS.get(preset, ""), height=100,
                               key=f"instruction:{record.doc_id}:{preset}")
    token = (record.doc_id, mode, instruction)
    if mode == "Summarise":
        st.caption("Long documents use a sample of passages for the overview.")
    enabled = _analysis_available(workbench, record)
    if st.button("Run analysis", type="primary", disabled=not enabled):
        try:
            with st.spinner("Reading the document…"):
                result = (workbench.summarise(record.doc_id, focus=instruction) if mode == "Summarise"
                          else workbench.extract(record.doc_id, instruction, use_rerank=use_rerank))
            st.session_state["extract_token"] = token
            st.session_state["extract_result"] = result
        except GenerationError as exc:
            _analysis_error(exc)
    result = st.session_state.get("extract_result") if st.session_state.get("extract_token") == token else None
    if result is not None:
        _render_answer(result.summary, {"citations": [_citation_dict(cite) for cite in result.citations],
                       "warnings": result.warnings, "inference": result.inference}, record, "extract")
        _display_fields(result.fields)
        _exports(asdict(result), result.fields, "extraction")
    elif mode == "Structured fields":
        saved = next((run for run in reversed(runs) if run.get("fields") and run.get("document") == record.filename
                      and any(cite.get("doc_id") == record.doc_id for cite in run.get("citations", []))), None)
        if saved:
            with st.expander("Previous extraction"):
                _render_saved_extraction(saved, record)
    with st.expander("Tables in the document"):
        _parser_tables(record)


def _render_saved_extraction(run, record) -> None:
    _render_answer(run.get("display_answer", ""), {"citations": run.get("citations") or [],
                   "warnings": run.get("warnings") or [], "inference": run}, record, "previous", technical=False)
    _display_fields(run["fields"])
    _exports(run, run["fields"], "extraction")


def _display_fields(fields) -> None:
    if fields:
        columns = ["name", "value", "quote", "support_status"]
        frame = pd.DataFrame(fields).reindex(columns=columns)
        st.dataframe(frame.rename(columns={"name": "Field", "value": "Value", "quote": "Supporting text",
                                           "support_status": "Source check"}), hide_index=True)


def _analysis_available(workbench, record) -> bool:
    ready = workbench.settings.llm_provider != "cursor_composer" or workbench.cloud_eligible(record)
    if not ready:
        st.info("Enable AI analysis for this PDF in Documents to run this tool.")
    else:
        st.caption("Relevant excerpts and instructions are sent to an external AI service.")
    return ready


def _display_error(message: str, exc: Exception) -> None:
    st.error(message)
    with st.expander("Technical details"):
        st.text(str(exc))


def _analysis_error(exc: Exception) -> None:
    if isinstance(exc, CloudAccessError):
        st.warning(str(exc))
    else:
        _display_error("The analysis could not be completed. Check the service status or try again shortly.", exc)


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
    st.caption("Verify recovered tables against the PDF. Merged cells may be incomplete.")
    tables = tables_from_chunks(record.chunks)
    if not tables:
        st.info("No tables were detected in this document.")
    for table in tables:
        part = f" · part {table['part']}/{table['parts']}" if table.get("part") else ""
        st.markdown(f"**{table['section']}** · page {table['page']}{part}")
        st.dataframe(pd.DataFrame(table["rows"], columns=table["columns"]), hide_index=True)
        st.button("Show table on page", key=f"table:{table['citation_id']}", on_click=_focus_doc,
                  args=(record.doc_id, table["citation_id"], table["page"]))


def _workflow(workbench, record, use_rerank: bool) -> None:
    classification = workbench.classification(record.doc_id)["classification"]
    st.subheader(f"{DOCUMENT_TYPES.get(classification, classification)} checklist")
    st.write(instruction_for(classification))
    path = workbench.workspace.path_for(record.doc_id) / "workflow.json"
    payload = None
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st.warning("The saved workflow could not be opened.")
    enabled = _analysis_available(workbench, record)
    if st.button("Run class workflow", type="primary", disabled=not enabled):
        try:
            with st.spinner("Checking extracted fields against their sources…"):
                payload = workbench.run_workflow(record.doc_id, use_rerank=use_rerank)
        except GenerationError as exc:
            _analysis_error(exc)
    if payload is None:
        return
    decision = payload.get("decision", "review")
    render = {"pass": st.success, "fail": st.error}.get(decision, st.warning)
    render(f"{decision.title()} · {record.filename}")
    st.caption(f"Saved workflow · {payload.get('created_at', '')}")
    if payload.get("summary"):
        receipt = payload.get("inference") or {}
        _render_answer(payload["summary"], {"citations": receipt.get("citations", []),
                       "warnings": payload.get("warnings", []), "inference": receipt}, record, "workflow")
    for label, key in (("Accepted fields", "accepted_fields"), ("Fields requiring review", "rejected_fields")):
        if payload.get(key):
            st.subheader(label)
            _display_fields(payload[key])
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
        "boxes": citation.boxes,
    }


def _focus_doc(doc_id: str, chunk_id: str, page: int, boxes=None) -> None:
    st.session_state["viewer_id"] = doc_id
    st.session_state[f"focus:{doc_id}"] = chunk_id
    st.session_state[f"focus-boxes:{doc_id}"] = boxes
    st.session_state[f"page:{doc_id}"] = int(page)


_SOURCE_ID = re.compile(r"\[((?:c|s)\d+)\]")


def _number_citations(text: str, citations: list[dict]) -> tuple[str, list[dict]]:
    """Number validated references by first mention. Keep citation targets intact."""
    by_id = {(citation.get("cite_id") or citation["chunk_id"]): citation for citation in citations}
    order = {}

    def replace(match):
        alias = match.group(1)
        if alias not in by_id:
            return ""
        number = order.setdefault(alias, len(order) + 1)
        return f"[{number}]"

    display = _SOURCE_ID.sub(replace, text)
    ordered = [by_id[alias] for alias in order]
    ordered.extend(citation for alias, citation in by_id.items() if alias not in order)
    return display, ordered


def _render_answer(text, message, record, key, *, technical=True) -> None:
    display, citations = _number_citations(text, message.get("citations") or [])
    with st.container(key=f"answer_{key}"):
        st.markdown(display)
        warnings = message.get("warnings") or []
        if any(warning.startswith("This overview uses selected") for warning in warnings):
            st.caption("Sampled overview · Based on selected passages across the document.")
        if any("digests omit middle rows" in warning for warning in warnings):
            st.caption("Some table rows were omitted from this overview.")
        if any("was not accepted" in warning for warning in warnings):
            st.warning("Some extracted values need review. Check their supporting text against the PDF.")
        if any("Extraction used" in warning for warning in warnings):
            st.caption("Extraction used selected passages. Additional fields may appear elsewhere in the document.")
        if any(warning.lower().startswith(("numeric claims", "dropped citations")) for warning in warnings):
            st.warning("Some claims need verification against the original document.")
        missing = re.search(r"\b(?:does|do) not (?:state|mention|specify|provide|include)|"
                            r"\b(?:is|are) not (?:stated|mentioned|specified)|"
                            r"\bcould(?:n't| not) (?:find|confirm|verify)\b", display, re.I)
        if (message.get("unknown") or (message.get("uncited") and (citations or not missing))
                or (not citations and not missing and any("No source citation" in warning for warning in warnings))):
            st.caption("Some statements have no verified source reference.")
        if citations:
            with st.container(horizontal=True, gap="xsmall", key=f"citation_{key}"):
                for i, citation in enumerate(citations, 1):
                    _source_action(citation, record, f"{key}_chip_{i}", f"[{i}]  {_page_label(citation)}")
            if technical:
                with st.expander("Sources"):
                    _source_cards(citations, record, key)
        if technical and any(message.get(item) for item in ("warnings", "hits", "inference", "uncited", "unknown")):
            with st.expander("Technical details"):
                _inference_caption(message.get("inference"))
                for warning in warnings:
                    st.write(warning)
                if message.get("uncited"):
                    st.write({"Uncited": message["uncited"]})
                if message.get("unknown"):
                    st.write({"Unknown references": message["unknown"]})
                if message.get("hits"):
                    st.json(message["hits"], expanded=False)


def _page_label(citation) -> str:
    start, end = citation["page_start"], citation["page_end"]
    return f"Page {start}" if start == end else f"Pages {start}–{end}"


def _source_action(citation, record, key, label, page=None) -> None:
    doc_id = citation.get("doc_id") or (record.doc_id if record is not None else "")
    filename = citation.get("filename") or (record.filename if record else "Source document")
    st.button(label, key=f"source:{key}", help=f"{filename} · {citation['section']}", disabled=not doc_id,
              on_click=_focus_doc, args=(doc_id, citation["chunk_id"], page or citation["page_start"],
                                         citation.get("boxes") or []))


def _source_cards(citations, record, key_prefix: str) -> None:
    for index, citation in enumerate(citations, 1):
        filename = citation.get("filename") or (record.filename if record else "Source document")
        page, end = citation["page_start"], citation["page_end"]
        with st.container(border=True):
            st.text(f"[{index}]  {filename} · {_page_label(citation)}")
            st.caption(citation["section"])
            st.text(citation["excerpt"][:260])
            with st.container(horizontal=True):
                for current in range(page, end + 1):
                    label = "Open source" if page == end else f"Open page {current}"
                    _source_action(citation, record, f"{key_prefix}_card_{index}_{current}", label, current)


if __name__ == "__main__":
    main()
