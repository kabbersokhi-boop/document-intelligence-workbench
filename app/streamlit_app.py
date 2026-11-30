"""Document Intelligence Workbench.

Run from the repository root:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import hmac
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st

from diw.config import load_settings
from diw.generation import GenerationError
from diw.parsing import DocumentParseError
from diw.pipeline import Workbench, section_outline
from diw.preview import render_page

st.set_page_config(page_title="Document Intelligence Workbench", page_icon="▣", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.1rem; max-width: 1280px;}
      h1 {letter-spacing: -0.04em; font-weight: 650;}
      div[data-testid="stCaptionContainer"] {color: #3d4a43;}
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


def main() -> None:
    settings = load_settings()
    if not _gate(settings.app_password):
        return
    workbench = get_workbench()
    st.title("Document Intelligence Workbench")
    st.caption(
        "Parse a PDF with Docling, keep tables as grids, retrieve with BM25 plus embeddings, "
        "and answer from those chunks with citations you can check."
    )

    with st.sidebar:
        st.header("Documents")
        scope = st.radio("Ask", ["This document", "Library"], horizontal=True)
        ocr = st.toggle("OCR scanned pages", value=workbench.settings.ocr)
        use_rerank = st.toggle("Rerank the retrieved chunks", value=workbench.settings.rerank)
        upload = st.file_uploader("PDF", type=["pdf"], label_visibility="collapsed")
        if upload is not None and st.button("Index document", type="primary", use_container_width=True):
            _index_upload(workbench, upload, ocr)
        if st.button("Index the Helios library", use_container_width=True):
            _index_corpus(workbench)
            st.rerun()
        records = sorted(workbench.list_documents(), key=lambda item: item.created_at, reverse=True)
        if not records:
            st.info("Index a PDF to start. A sample agreement is in samples/.")
            selected = None
        else:
            labels = {record.doc_id: f"{record.filename}  ·  {record.classification}" for record in records}
            default = st.session_state.get("doc_id")
            ids = [record.doc_id for record in records]
            index = ids.index(default) if default in ids else 0
            selected = st.selectbox("Active document", ids, index=index, format_func=lambda doc_id: labels[doc_id])
            st.session_state["doc_id"] = selected
            record = workbench.get(selected).record
            st.markdown(f"**Type**  \n{record.classification}")
            st.caption(record.classification_reason)
            st.caption(f"{record.page_count} pages · {len(record.chunks)} chunks · {record.embed_model}")
            if st.button("Remove from library", use_container_width=True):
                workbench.delete(selected)
                st.session_state.pop("doc_id", None)
                st.rerun()

    page_col, work_col = st.columns([1.05, 1], gap="large")
    if selected is None:
        with page_col:
            st.subheader("Document")
            sample = ROOT / "samples" / "services_agreement.pdf"
            _show_page(sample, 1, [], caption="Sample agreement, not indexed yet")
        with work_col:
            st.subheader("Ask or extract")
            st.markdown(
                "This is the workbench. The page on the left is the document. "
                "Answers on the right cite a chunk, and **Show on page** paints that region."
            )
            st.markdown(
                "1. **Chat** for a grounded answer with page and section citations.\n"
                "2. **Extract / Summarise** for a summary or JSON fields. Tables stay the parser grid.\n"
                "3. **Chunks** to inspect exactly what retrieval can see."
            )
            if st.button("Index the sample agreement", type="primary"):
                _index_path(workbench, sample, sample.name, ocr=False)
                st.rerun()
            if st.button("Index the Helios library"):
                _index_corpus(workbench)
                st.rerun()
            st.caption("Or upload any PDF from the sidebar. Indexing stays on this machine.")
        return

    if scope == "This document":
        st.session_state["viewer_id"] = selected
    viewer_id = st.session_state.get("viewer_id") or selected
    if viewer_id not in {item.doc_id for item in records}:
        viewer_id = selected
    record = workbench.get(viewer_id).record
    focus_id = st.session_state.get(f"focus:{record.doc_id}")
    focus = next((chunk for chunk in record.chunks if chunk.chunk_id == focus_id), None)
    page_key = f"page:{record.doc_id}"
    if page_key not in st.session_state:
        st.session_state[page_key] = focus.page_start if focus else 1
    with page_col:
        st.subheader(record.filename)
        st.caption(f"{record.classification} · {record.classification_reason}")
        pages = list(range(1, max(record.page_count, 1) + 1))
        current = int(st.session_state.get(page_key) or 1)
        if current not in pages:
            current = pages[0]
        chosen = st.selectbox("Page", pages, index=pages.index(current))
        st.session_state[page_key] = chosen
        boxes = list(focus.boxes or []) if focus and focus.page_start == chosen else []
        note = f"Highlighting {focus.chunk_id} · {focus.section_label}" if boxes else "Select Show on page under a citation"
        _show_page(workbench.source_pdf(record.doc_id), chosen, boxes, caption=note)
        if record.warnings:
            with st.expander("Reading notes"):
                for warning in record.warnings:
                    st.warning(warning)
    with work_col:
        outline = section_outline(record.chunks)
        if outline:
            st.caption(" · ".join(outline[:8]))
        chat_tab, extract_tab, chunks_tab = st.tabs(["Chat", "Extract / Summarise", "Chunks"])
        with chat_tab:
            if scope == "Library":
                st.caption("Library search fuses every indexed document. Show on page opens the file that was cited.")
                _chat_library(workbench, use_rerank)
            else:
                _chat(workbench, workbench.get(selected).record, use_rerank)
        with extract_tab:
            active = workbench.get(selected).record
            st.caption(f"Extraction runs on {active.filename}, the document selected in the sidebar.")
            _extract(workbench, active, use_rerank)
        with chunks_tab:
            _chunks(record)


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
        ("docling_technical_report.pdf", False),
        ("helios_invoice_scan.pdf", True),
    ]
    for name, scan in files:
        path = folder / name
        if path.is_file():
            _index_path(workbench, path, name, ocr=scan)


def _index_upload(workbench: Workbench, upload, ocr: bool) -> None:
    suffix = Path(upload.name).suffix.lower() or ".pdf"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(upload.getvalue())
        temporary = Path(handle.name)
    try:
        _index_path(workbench, temporary, upload.name, ocr=ocr)
    except (DocumentParseError, GenerationError, OSError) as exc:
        st.error(str(exc))
    finally:
        temporary.unlink(missing_ok=True)


def _chat(workbench: Workbench, record, use_rerank: bool) -> None:
    doc_id = record.doc_id
    store = st.session_state.setdefault("chats", {})
    history = store.setdefault(doc_id, [])
    for index, message in enumerate(history):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_answer_meta(message, record, f"hist-{index}")

    question = st.chat_input("Ask a question that the document can answer")
    if not question:
        return
    history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            prior = [{"role": item["role"], "content": item["content"]} for item in history[:-1]]
            result = workbench.ask(doc_id, question, prior, use_rerank=use_rerank)
        except (GenerationError, KeyError) as exc:
            st.error(str(exc))
            history.pop()
            return
        st.markdown(result.text)
        payload = _result_payload(result)
        _render_answer_meta(payload, record, "live")
        history.append({"role": "assistant", "content": result.text, **payload})


def _chat_library(workbench: Workbench, use_rerank: bool) -> None:
    store = st.session_state.setdefault("chats", {})
    history = store.setdefault("__library__", [])
    for index, message in enumerate(history):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_answer_meta(message, None, f"lib-{index}")
    question = st.chat_input("Ask across the indexed documents", key="library-question")
    if not question:
        return
    history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            prior = [{"role": item["role"], "content": item["content"]} for item in history[:-1]]
            result = workbench.ask_library(question, prior, use_rerank=use_rerank)
        except GenerationError as exc:
            st.error(str(exc))
            history.pop()
            return
        st.markdown(result.text)
        payload = _result_payload(result)
        _render_answer_meta(payload, None, "lib-live")
        history.append({"role": "assistant", "content": result.text, **payload})


def _extract(workbench: Workbench, record, use_rerank: bool) -> None:
    doc_id = record.doc_id
    mode = st.radio("Mode", ["Summarise", "Structured fields"], horizontal=True)
    preset = st.selectbox("Preset", ["Custom"] + list(PRESETS))
    default = "" if preset == "Custom" else PRESETS[preset]
    instruction = st.text_area("Instruction", value=default, height=90)
    token = f"{doc_id}:{mode}:{instruction}"
    run_col, flow_col = st.columns(2)
    if flow_col.button("Run class workflow", use_container_width=True):
        try:
            with st.spinner(f"Workflow for {record.classification}"):
                payload = workbench.run_workflow(doc_id, use_rerank=use_rerank)
        except GenerationError as exc:
            st.error(str(exc))
            return
        decision = payload.get("decision", "review")
        label = f"Workflow {decision} · {record.filename} · {payload['classification']}"
        if decision == "pass":
            st.success(label)
        elif decision == "fail":
            st.error(label)
        else:
            st.warning(label)
        st.markdown(payload["summary"])
        if payload.get("accepted_fields"):
            st.subheader("Accepted fields")
            st.dataframe(pd.DataFrame(payload["accepted_fields"]), hide_index=True)
        if payload.get("rejected_fields"):
            st.subheader("Rejected fields")
            st.caption("A field is rejected when its quote is missing from the cited chunk.")
            st.dataframe(pd.DataFrame(payload["rejected_fields"]), hide_index=True)
        return
    if run_col.button("Run", type="primary", use_container_width=True):
        try:
            with st.spinner("Reading the indexed chunks"):
                if mode == "Summarise":
                    result = workbench.summarise(doc_id, focus=instruction)
                else:
                    result = workbench.extract(doc_id, instruction, use_rerank=use_rerank)
        except GenerationError as exc:
            st.error(str(exc))
            return
        st.session_state["extract_token"] = token
        st.session_state["extract_result"] = result
    result = st.session_state.get("extract_result")
    if result is None or st.session_state.get("extract_token") != token:
        st.caption("Run uses the indexed chunks. Summaries cite chunk ids. Structured tables are copied from the parser.")
        return
    st.caption(f"Model {result.model} · {result.chunks_used} of {result.chunks_total} chunks in context")
    for warning in result.warnings:
        st.warning(warning)
    if result.summary:
        st.markdown(result.summary)
    if result.fields:
        st.subheader("Fields")
        st.dataframe(pd.DataFrame(result.fields), hide_index=True)
    if result.tables:
        st.subheader("Tables from the parser")
        st.caption("These grids are the Docling cells, not text the model retyped.")
        for table in result.tables:
            part = f" · part {table['part']}/{table['parts']}" if table.get("part") else ""
            st.markdown(f"**{table['section']}** · page {table['page']} · `{table['citation_id']}`{part}")
            frame = pd.DataFrame(table["rows"], columns=table["columns"])
            st.dataframe(frame, hide_index=True)
    if result.citations:
        st.subheader("Citations")
        _citation_cards(result.citations, record, "extract")


def _chunks(record) -> None:
    rows = []
    for chunk in record.chunks:
        rows.append(
            {
                "id": chunk.chunk_id,
                "type": chunk.kind,
                "pages": chunk.page_start if chunk.page_start == chunk.page_end else f"{chunk.page_start}–{chunk.page_end}",
                "section": chunk.section_label,
                "chars": len(chunk.text),
                "preview": chunk.text[:180].replace("\n", " "),
            }
        )
    if not rows:
        st.info("No chunks were produced.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    choice = st.selectbox("Open a chunk", [row["id"] for row in rows])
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


def _focus(record, chunk_id: str, page: int) -> None:
    _focus_doc(record.doc_id, chunk_id, page)


def _focus_doc(doc_id: str, chunk_id: str, page: int) -> None:
    st.session_state["viewer_id"] = doc_id
    st.session_state[f"focus:{doc_id}"] = chunk_id
    st.session_state[f"page:{doc_id}"] = int(page)
    st.rerun()


def _render_answer_meta(message: dict, record, key_prefix: str) -> None:
    if message.get("model"):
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
            if doc_id and st.button("Show on page", key=f"{key_prefix}-{doc_id}-{chunk_id}-{index}"):
                _focus_doc(doc_id, chunk_id, pages)


if __name__ == "__main__":
    main()
else:
    main()
