# Document Intelligence Workbench

**Document intelligence and evidence-backed business workflows.**

Document Intelligence Workbench is a local-first PDF workspace for finding information, extracting structured records and reviewing requirements across business documents. It combines retrieval-augmented generation (RAG), document layout analysis and deterministic checks. The application is a working single-workspace prototype, not a hosted enterprise service.

## Capabilities

| Workspace | Capability |
| --- | --- |
| Document Library | Upload digital and scanned PDFs; inspect page coverage, classify documents, correct classifications without reindexing, and search locally. |
| Document Analyst | Ask contextual questions across selected documents with page-linked citations and saved answers. |
| Extraction Studio | Summarize documents, extract cited fields, inspect original table grids and export structured results. |
| Document checklist | Run type-specific extraction and evidence validation, with accepted and review-required fields. |
| Invoice reconciliation | Compare an invoice, purchase order and contract using explicit references, quantities, currencies and unit prices. |
| RFQ Intelligence | Review single-item enquiries or multi-item bills of quantities against technical catalogues; distinguish exact documented configurations, listed options, conflicts and missing evidence. Export and reopen review reports. |

RFQ assessments are technical evidence reviews, not stock checks, engineering approvals or authorization to quote. Invoice reconciliation and the core multi-item RFQ assessment run locally without generative inference. Optional LLM assistance can support an engineering handoff.

## Architecture

```mermaid
flowchart TD
  UI[Next.js / React workspace] --> API[FastAPI]
  API --> P[PDFium and Docling: text, layout, OCR, tables]
  P --> C[Structure-aware chunks and source geometry]
  C --> I[Local NumPy vectors and JSON metadata]
  API --> R[Hybrid retrieval: BGE + BM25 + RRF]
  I --> R
  R --> G[Configured inference provider]
  R --> D[Deterministic workflow rules]
  G --> V[Evidence and field validation]
  D --> V
  V --> UI
```

- **Ingestion:** direct text extraction for straightforward digital pages; Docling layout recognition, OCR and table structure recognition for complex pages. Parsing records readable, blank, failed and unprocessed pages. Tables retain column labels and row boundaries.
- **Retrieval:** BAAI/bge-small-en-v1.5 embeddings, exact similarity over normalized NumPy vectors, BM25 keyword matching, reciprocal rank fusion, and an optional MiniLM cross-encoder. Explicit identifiers, requested pages and paired cross-document evidence help retrieve technical facts.
- **Grounding:** retrieved chunks carry document identity, page and section metadata, table cells and available bounding boxes. The browser opens the original PDF at a cited page and highlights evidence where coordinates are available. Citation existence does not guarantee correct interpretation.
- **Persistence:** original PDFs, indexes, metadata, approvals and workflow records are stored locally. There is no dedicated vector database. Atomic index writes and memory-mapped vector files support repeated queries without re-embedding.
- **Inference:** configurable Groq, xAI and Cursor Composer adapters. The document pipeline is independent of the generation provider. With Composer, selected excerpts and questions are submitted to a dedicated configured cloud agent; the local ledger records run state and saved results.

## Getting started

Requirements: Python 3.10–3.14 (use Python 3.12 where practical), Node.js 20.9 or newer, and sufficient disk space and RAM for CPU-based document models. Initial model downloads require network access.

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
cp .env.example .env
```

Configure the generation provider in the server-side `.env` if you intend to use generative analysis. Upload, indexing, local search and deterministic workflows do not require an inference API key.

Run the backend (one model-owning process):

```bash
PYTHONPATH=src python -m uvicorn diw.api:create_app --factory --host 127.0.0.1 --port 8101
```

In a second terminal:

```bash
cd frontend
npm ci
npm run build
npm run start -- --hostname 127.0.0.1 --port 3100
```

Open [http://localhost:3100](http://localhost:3100). The Next.js server proxies the backend using `DIW_BACKEND_URL` (default `http://127.0.0.1:8101`). FastAPI's API reference is available at [http://127.0.0.1:8101/docs](http://127.0.0.1:8101/docs).

### Configuration

See [`.env.example`](.env.example) for supported settings.

| Setting | Purpose |
| --- | --- |
| `DIW_LLM_PROVIDER` | Choose `groq` (default), `xai` or `cursor_composer`. |
| `GROQ_API_KEY`, `XAI_API_KEY` | Server-side provider credentials. Choose a model your account can access. |
| `DIW_DATA_DIR` | Local workspace directory (default `data/`). |
| `DIW_EMBED_MODEL`, `DIW_RERANK` | Embedding model and optional reranking. |
| `DIW_MAX_PAGES`, `DIW_MAX_UPLOAD_MB` | Default upload limits: 500 pages and 100 MB. |
| `DIW_CURSOR_AI_ALWAYS_ON` | Workspace-wide Composer access; leave disabled for explicit per-document authorization. |

For Composer, configure the dedicated no-repository agent, environment, credentials and review flags described in the example environment. Keep secrets on the server. Review inherited access and MCP configuration before enabling the adapter. A cloud coding agent is not a hardened enterprise inference boundary; only submit authorized content.

### Streamlit alternative

The legacy Streamlit interface is available as a fallback. Stop the FastAPI model-owning process before performing model-backed actions through Streamlit.

```bash
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

## Example datasets

The fictional business datasets are provided for reproducible evaluation, not as real customer transactions.

| Use case | Files |
| --- | --- |
| Document analysis | [Services agreement](samples/services_agreement.pdf), [scanned notice](samples/scanned_notice.pdf), [Helios corpus](samples/corpus/) |
| Invoice reconciliation | [Northstar invoice, purchase order and contract](samples/reconciliation/) |
| Single-item RFQ | [Independent technical catalogue and enquiry examples](samples/rfq/) |
| Multi-item RFQ | [Manufacturing catalogue](samples/rfq/independent-boq-catalogue.pdf) and [customer BOQ](samples/rfq/independent-multiline-boq.pdf) |

For reconciliation, upload the three Northstar PDFs, select their respective roles under **Workflows → Invoice reconciliation**, and choose **Compare documents**. The fixture contains a unit-price discrepancy and a quantity discrepancy.

For multi-item RFQ, upload the independent BOQ catalogue and the customer BOQ. Under **Workflows → RFQ Intelligence**, select **Multi-item RFQ / BOQ**, choose the indexed enquiry and catalogue, and run the local review. The examples exercise documented configurations, conflicting specifications and missing evidence.

The corpus also includes the upstream [Docling technical report](https://arxiv.org/abs/2408.09869) for real-document parsing evaluation. It is distinct from the synthetic business fixtures.

## Verification

```bash
pytest                         # default regression suite
pytest -o addopts=""          # include model-backed parsing integration tests
python scripts/eval_retrieval.py
python scripts/eval_retrieval_bge.py
python scripts/eval_long.py

cd frontend
npm ci
npm run check
npm run build
```

The suite covers document parsing, table-aware chunking, retrieval, evidence binding, classification correction, numerical validation, API behaviour, provider recovery, RFQ line isolation and reconciliation. Some tests use deterministic fixtures or mock providers. Live-provider evaluation scripts require separately configured credentials and may consume usage.

## Scope and limitations

- PDF indexing and extraction are resource-dependent. Scans, complex layouts and malformed tables may need manual review; a page limit is not a throughput guarantee.
- Multi-item RFQ is limited to ten items and four catalogues per review. Ambiguous prose may require explicit numbering or bullets. Exact configurations require supporting indexed table evidence.
- Retrieval is bounded; missing evidence does not prove that a specification is absent from the entire document. Long summaries can omit details.
- Structured extraction and citation validation reduce unsupported claims but cannot guarantee semantic accuracy. Review critical technical, financial and compliance conclusions against the source.
- The invoice workflow compares indexed invoice, order and contract records; it does not approve payment or perform goods-receipt matching. RFQ does not query real inventory, certify manufacturability, calculate quotations or authorize sales.
- The application is designed for a trusted localhost workspace. A multi-user deployment requires authentication and role-based access, tenant isolation, encrypted storage, audited provider boundaries, scalable indexing, worker queues and operational monitoring. No cloud deployment or ERP integration is included.

## Repository structure

```text
frontend/    Next.js workspace and server-side API proxy
src/diw/     Document processing, retrieval, inference, storage and workflows
app/         Streamlit alternative
samples/     Reproducible example documents and regression fixtures
scripts/     Fixture generation and evaluation utilities
tests/       Automated regression and integration tests
Dockerfile   Local backend container definition
```
