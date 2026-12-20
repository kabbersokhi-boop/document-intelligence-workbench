# Document Intelligence Workbench

**Industrial procurement teams need to compare multi-line requests against technical catalogues without losing the evidence behind each decision.** Document Intelligence Workbench indexes PDFs, retrieves page-level evidence and assesses RFQ requirements against documented configurations. Its local-first workspace combines retrieval-augmented generation (RAG), document layout analysis and deterministic checks; reviewers can inspect matches, conflicts and missing evidence before making a decision.

## Review the application

**Document Library.** Index digital or scanned PDFs locally and inspect page coverage. The workspace below contains only the three synthetic procurement fixtures used for this demo.

![Document Library showing the indexed technical catalogue, manufacturing catalogue and customer BOQ](docs/screenshots/document-library.png)

**Document Analyst.** Ask a question over selected PDFs. Numbered citations resolve to retrieved chunks and open the original PDF at the cited page with a highlight where source coordinates are available.

![Document Analyst answering a catalogue question with a page 1 citation and the source PDF open](docs/screenshots/grounded-answer.png)

*The answer was generated locally by Qwen2.5-1.5B-Instruct through the existing OpenAI-compatible adapter. The interface footer still uses its default Composer wording.*

**RFQ Intelligence.** The deterministic workflow assesses each BOQ line independently. Exact configurations require one supporting catalogue row, so specifications from different variants cannot be combined to create a match. In this local run, two lines matched, one conflicted on grade, one lacked evidence for the requested radial load, and one needed a customer dimension.

![Local RFQ review showing five BOQ lines, documented configurations, a grade conflict and a missing load rating](docs/screenshots/rfq-assessment.png)

Invoice reconciliation also runs locally. It joins invoice, purchase order and contract records using explicit references and flags differences in quantities, currencies and unit prices. The workbench also supports cited field extraction, document summaries and type-specific validation.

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

- **Ingestion:** direct text extraction for straightforward digital pages; Docling handles layout recognition, per-page OCR and TableFormer grid extraction for complex pages. Section-aware chunking preserves table row boundaries and repeats headers when a table spans chunks. The index records readable, blank, failed and unprocessed pages.
- **Retrieval:** BAAI/bge-small-en-v1.5 embeddings, exact similarity over normalized NumPy vectors, BM25 keyword matching, reciprocal rank fusion, and an optional MiniLM cross-encoder. Explicit identifiers, requested pages and paired cross-document evidence help retrieve technical facts.
- **Grounding:** retrieved chunks carry document identity, page and section metadata, table cells and available bounding boxes. Answer citations are checked against the context actually supplied to the model. Structured workflows also check quotations and numerical values against cited evidence.
- **Local storage:** PDF parsing, embeddings, indexes and deterministic workflows run on the same machine. PDFs and results stay in the workspace directory, with atomic metadata writes and memory-mapped NumPy vectors for repeat queries.
- **Inference:** configurable Groq, xAI and Cursor Composer adapters. The document pipeline is independent of the generation provider. Cloud inference sends the user’s question or instruction and bounded evidence excerpts to the configured provider. Composer uses a dedicated configured cloud agent and checks document authorization. Provider credentials stay server-side.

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

Configure the generation provider in the server-side `.env` for generative analysis. Upload, indexing, local search and deterministic workflows run without an inference API key. Set `DIW_DATA_DIR` to an empty directory to reproduce the demo in a clean workspace.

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
| `XAI_BASE_URL`, `XAI_MODEL` | Point the OpenAI-compatible adapter at a model endpoint. The Analyst screenshot uses a local llama.cpp server. |
| `DIW_DATA_DIR` | Local workspace directory (default `data/`). |
| `DIW_EMBED_MODEL`, `DIW_RERANK` | Embedding model and optional reranking. |
| `DIW_MAX_PAGES`, `DIW_MAX_UPLOAD_MB` | Default upload limits: 500 pages and 100 MB. |
| `DIW_CURSOR_AI_ALWAYS_ON` | Workspace-wide Composer access; leave disabled for explicit per-document authorization. |

For Composer, configure the dedicated no-repository agent and review its inherited access and MCP settings. Submit only authorized content.

### Streamlit alternative

The legacy Streamlit interface is available as a fallback. Stop the FastAPI model-owning process before performing model-backed actions through Streamlit.

```bash
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

## Example datasets

The tracked business fixtures are synthetic and support reproducible evaluation. The local `data/` directory is ignored by Git and holds uploaded documents, indexes and saved results.

| Use case | Files |
| --- | --- |
| Document analysis | [Services agreement](samples/services_agreement.pdf), [scanned notice](samples/scanned_notice.pdf), [Helios corpus](samples/corpus/) |
| Invoice reconciliation | [Northstar invoice, purchase order and contract](samples/reconciliation/) |
| Single-item RFQ | [Independent technical catalogue](samples/rfq/independent-technical-catalogue.pdf) and [enquiry examples](samples/rfq/) |
| Multi-item RFQ | [Manufacturing catalogue](samples/rfq/independent-boq-catalogue.pdf) and [customer BOQ](samples/rfq/independent-multiline-boq.pdf) |

For reconciliation, upload the three Northstar PDFs, select their respective roles under **Workflows → Invoice reconciliation**, and choose **Compare documents**. The fixture contains a unit-price discrepancy and a quantity discrepancy.

To reproduce the Analyst example, index the independent technical catalogue, select it in Document Analyst, and ask for the GR-240 material, dimension and finish. Open the cited first page to compare the answer with the table.

For multi-item RFQ, upload the independent BOQ catalogue and the customer BOQ. Under **Workflows → RFQ Intelligence**, select **Multi-item RFQ / BOQ**, choose the indexed enquiry and catalogue, and run the local review. The examples exercise documented configurations, conflicting specifications and missing evidence. The [RFQ regression tests](tests/test_rfq_lines.py) check row-level evidence, quantities, units and persisted reports.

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

Retrieval evaluations check expected facts, pages and chunk types in the returned candidates. The regression suite covers parsing, table chunking, citation validation, numerical checks, API behavior, provider recovery, RFQ line isolation and reconciliation. Some tests use deterministic fixtures or mock providers. Live-provider evaluation scripts require separately configured credentials and may consume usage. See the [BGE retrieval evaluation](scripts/eval_retrieval_bge.py), [evidence validation tests](tests/test_evidence.py), [provider fallback tests](tests/test_generation.py) and [invoice reconciliation tests](tests/test_reconciliation.py).

## Deployment Scope

- Designed for a trusted localhost workspace. A multi-user deployment requires authentication, tenant isolation, controlled provider access, background processing and operational monitoring.
- PDF layout, OCR and retrieval can miss evidence. Long summaries may omit details. Review critical findings against the source, especially scanned or complex tables.
- A multi-item review accepts up to ten lines and four catalogues. RFQ supports technical review, while engineering approval, inventory and quoting remain outside the workflow. Reconciliation checks source records, with payment approval and goods receipt handled separately.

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
