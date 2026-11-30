# Document Intelligence Workbench

The [Papertrail walkthrough](NEXTJS_WALKTHROUGH.md) covers the Next.js workspace, its local setup, and the three-document invoice reconciliation demo.

Upload a PDF, including a scan or a page with a real table. Then either ask questions that come back with page and section citations, or extract a summary and structured fields. Tables in the JSON result are the parser grid, not a paragraph the model retyped.

The pipeline is local until you ask for an answer. Parsing, embeddings, and the index never leave the machine. Generation calls [Groq](https://console.groq.com/docs/quickstart) with `GROQ_API_KEY`.

## Architecture

```
PDF
 → Docling (OCR on by default, TableFormer accurate)
 → reading-order blocks (heading, text, list, caption, table grid)
 → section-aware chunks
 → BAAI/bge-small-en-v1.5  +  BM25
 → reciprocal rank fusion, then a small cross-encoder
 → Groq chat completions
 → citation check against the chunk ids that were actually sent
```

A library question searches each document on its own, then re-ranks that pool by embedding cosine and by query-token overlap. Chunk ids restart in every file, so the library prompt uses `s00`, `s01`, … and maps them back to a file and a chunk.

| Stage | Module | What it owns |
| --- | --- | --- |
| Parse | `src/diw/parsing.py` | Docling only. Emits `ParsedBlock`. |
| Chunk | `src/diw/chunking.py` | Heading stack, text windows, row-wise table splits. |
| Retrieve | `src/diw/retrieval.py` | Dense, BM25, RRF, library fusion, optional rerank. |
| Generate | `src/diw/generation.py` | Prompts, provider client, citation filter, JSON fields. |
| Workflow | `src/diw/workflows.py` | Class-specific extract instruction, saved as `workflow.json`. |
| API | `src/diw/api.py` | Local FastAPI: health, upload, query, workflow. |
| Index | `src/diw/store.py`, `pipeline.py` | `data/index/<id>/document.json` and `embeddings.npy`. |
| UI | `app/streamlit_app.py` | Upload, one-document chat, library chat, extract, chunk inspector. |

The generator talks to a chat-completions client. `GroqChatLLM` is the default. `DIW_LLM_PROVIDER=xai` sends the same prompts to SpaceXAI at `https://api.x.ai/v1` (`XAI_API_KEY`, model `grok-4.7`) without touching retrieval or citations.

## Design decisions

**Tables stay grids.** Docling's TableFormer export becomes `columns` and `rows` on the block. The chunker never splits a row. If a table is too long for one chunk, each part repeats the header and records `table part i/n`. Structured extraction copies those rows into the result. The model is told not to emit a tables array. A wrong number in a fee schedule is usually a regeneration error, so the grid bypasses the model.

**Hybrid retrieval.** BM25 and embedding similarity find passages for factual questions and paraphrases. Candidate pools adapt to index size within fixed limits. Search gives priority to explicitly requested pages, exact references, and matching headings. Multi-part questions get separate local searches. The optional CPU reranker loads on demand and is skipped for direct single-document lookups and low available memory.

**Cross-document relationships.** Broad comparisons look for shared identifiers, organizations, named table rows, and explicit document references in the selected indexes. Matching passages go to Composer in pairs, including the column labels and available values. Composer is instructed to cite both sides of a relationship and distinguish formal references from connections inferred from the records.

**Citations are ids, not free-typed page numbers.** Every chunk is `c000`, `c001`, … before the prompt is built. The model may cite only those ids. `resolve_citations` drops anything else, and the UI says so. Each kept id expands to page, section path, and, for a table, the grid. Retrieved chunks are listed separately from the sentences the model chose to cite, so a missed bracket does not hide the evidence. Quotes on extracted fields are checked as substrings of the cited chunk.

**Page coverage is recorded individually.** Long PDFs use the text layer for straightforward single-column pages. Docling handles tables, scans, and complex layouts in bounded batches and retries difficult pages individually. The workspace reports readable, blank, failed, and unprocessed pages. The default limits are 500 pages and 100 MB. Over-limit PDFs are rejected before indexing. For an earlier truncated index, use **Rebuild full index** in Documents or re-upload the same PDF. The source PDF and saved citations keep their document identity.

**Classification is a cue counter.** Invoice, contract, technical, procedure, report, form, correspondence, or other. It does not call the LLM. Two matching cues are required, otherwise the label stays `other`. **Run class workflow** uses that label to pick an extraction instruction and writes `workflow.json` next to the index. Ingest itself does not call the model.

**Library citations cannot be bare chunk ids.** `c000` exists in every file. A library answer cites `s00` style aliases, and each citation carries the filename and document id. The browser displays numbered references. Clicking a numbered source opens its PDF and highlights the relevant area when coordinates are available.

## Run

Python 3.10–3.14. CPU PyTorch is enough.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
cp .env.example .env
# edit GROQ_API_KEY
streamlit run app/streamlit_app.py
```

The browser opens to **Document conversation**. Select one or more PDFs, ask a question, and click a numbered source to open the referenced page alongside the chat. Use **Documents** to add PDFs, search locally, and review page coverage. Extraction, workflows, and evaluation are under **Advanced tools**.

Set `DIW_CURSOR_AI_ALWAYS_ON=1` to use Composer immediately with existing and newly uploaded PDFs. Add only documents you are authorized to share with Cursor. Questions and relevant excerpts go to Cursor when you use chat or run an analysis. With workspace-wide access off, enable AI analysis in Documents for each PDF you are authorized to share. Per-PDF approval is stored with the exact PDF hash and can be revoked for future submissions. See [INTERVIEW_DEMO.md](INTERVIEW_DEMO.md) for the demo and observed limits.

The same index is exposed locally, without a public URL:

```bash
PYTHONPATH=src uvicorn diw.api:create_app --factory --host 127.0.0.1 --port 8000
```

`GET /health`, `GET /documents`, `POST /documents`, `POST /query` with `doc_id` or an explicit `doc_ids` list for Composer, and `POST /documents/{id}/workflow`. Composer approval uses `PUT /documents/{id}/cloud-approval` with `sha256`, `approved`, and `authorized_to_share` when opting in. `Dockerfile` is the container shape for that API. It is not published to a registry, and this repo does not deploy to AWS, Azure, or Google Cloud.

The first PDF download is about 0.5 GB of Docling weights, plus the embedding model (~130 MB) and the reranker (~80 MB). They cache under your Hugging Face directory.

Indexing works with no API key. Chat and extract need one.

```bash
python -m diw.doctor          # key present? sample questions retrieved?
python scripts/eval_retrieval.py
pytest                        # chunking, retrieval, citations, store
pytest -m integration         # Docling on samples/services_agreement.pdf and the scan
python scripts/eval_corpus.py     # Helios library, real embeddings, Groq
python scripts/eval_long.py       # 100-page log and noisy scan, no model call
```

Sample files:

- `samples/services_agreement.pdf` is a 3-page agreement with a fee table.
- `samples/scanned_notice.pdf` is image-only. OCR has to read it.
- `samples/corpus/helios_parts_spec.pdf` is a sensor specification with a five-column parts table.
- `samples/corpus/helios_invoice_scan.pdf` is an image-only invoice. OCR has to read the total.
- `samples/corpus/helios_ops_runbook.pdf` is an operations runbook with a queue table.
- `samples/corpus/helios_q3_report.pdf` is a quarterly site report.
- `samples/corpus/docling_technical_report.pdf` is the Docling technical report, arXiv:2408.09869, kept as a real multi-page paper rather than another generated fixture.
- `samples/corpus/helios_maintenance_log.pdf` is a 100-page text log. The seal-kit table is on page 40. Bearing lot BL-7741 is on page 97.
- `samples/corpus/helios_field_sheet_scan.pdf` is a rotated, noisy, image-only sheet. OCR has to read offset 0.18 mm and stamp KX-9918.

Regenerate the agreement with `python scripts/make_sample_pdf.py`, the Helios set with `python scripts/make_corpus.py`, and the long log plus field sheet with `python scripts/make_long_doc.py`. The paper is the upstream PDF.

## Example questions

Ask these of `samples/services_agreement.pdf` after indexing.

| Question | What a good answer cites |
| --- | --- |
| What is the monthly fee for document review? | The fee-schedule table, page 2, cell **450** (USD per packet). |
| What late fee applies to overdue balances? | Section 4, page 2: **1.5% per month**, Net 15. |
| Who are the parties to the agreement? | Section 1, page 1: **Northwind Analytics Ltd** and **Helios Clinics Group**. |

`scripts/eval_retrieval.py` checks the retrieval half of that table without Groq. It chunks the same strings the PDF was built from and requires each expected phrase, page, and chunk type in the top 6 hits. It does not grade the model's prose. A citation-quality pass is: ask the three questions in the app, confirm each card's page and grid, and confirm a nonsense question returns "The document does not state this."

Select the relevant PDFs in **Documents in this conversation**, then ask:

| Question | Document the citation should name |
| --- | --- |
| What is the machining tolerance of the HS-440-A sensor head? | `helios_parts_spec.pdf`, the parts table, **±0.05 mm**. |
| What is the total due on invoice INV-2026-1844? | `helios_invoice_scan.pdf`, **6391.87**. |
| What is the resolution target for the priority support queue? | `helios_ops_runbook.pdf`, **4 hours**. |
| Which clinic site had a no-show rate above 10 percent in Q3 2026? | `helios_q3_report.pdf`, **Denver**, **11.4%**. |
| Which invoice number bills Helios for the HS-440-A sensor head, and who issued it? | The invoice, **INV-2026-1844**, **Northwind**, not the specification. |
| What license is Docling released under, and which model does it use for table structure? | The technical report, **MIT**, **TableFormer**. |
| What torque was applied to bearing lot BL-7741? | `helios_maintenance_log.pdf`, page **97**, **18.6 Nm**. |
| What is the unit cost of seal kit SK-12? | The same log, page **40**, **44.20**. |
| What offset was recorded for meter HX-17, and what is the calibration stamp? | `helios_field_sheet_scan.pdf`, **0.18 mm**, **KX-9918**. |

For extract mode, use the "Key fields" preset. The fee table under the answer should show three rows, and field quotes should be marked verified.

`scripts/eval_long.py` does not call Groq. Before the per-page OCR change, one local run indexed all 100 log pages (102 chunks), retrieved bearing lot BL-7741 from page 97, retrieved seal kit SK-12 at 44.20 from page 40, and OCR-read 0.18 mm and stamp KX-9918 from the noisy field sheet. That 100-page run has not been repeated on this branch. `samples/regression/last_run.json` is the Docling run for the small fixtures.

## Model id

`GROQ_MODEL` defaults to `llama-3.3-70b-versatile`, which Groq still serves on enterprise accounts. Developer accounts have received a decommissioned-model error for that id since 16 August 2026. The client then tries `GROQ_MODEL_FALLBACKS`: `qwen/qwen3.8-27b`, then `openai/gpt-oss-120b`. The answer caption shows which id actually ran. Set `GROQ_MODEL` to the fallback directly if you want to skip the failed first call.

## Production controls in this repo

- Uploads default to 500 pages and 100 MB. Straightforward digital pages use their text layer. Docling handles layout in batches of up to 6 pages and OCR in batches of up to 2 pages. A failed batch is retried one page at a time. The index records readable, blank, failed, and unprocessed pages separately.
- The workspace indexes one PDF at a time on CPU and uses embedding batches of 16 sections. The browser shows progress and **Cancel indexing** stops after the current batch. On Linux, ingestion checks available system memory between batches and stops below 512 MiB. A completed large extraction can be reused if its embedding stage is interrupted. A single process owns the workspace models.
- If Docling drops a text-layer table, a text-position grid is added and labelled as not a TableFormer result. When that grid cannot be formed, the missing lines are kept as text with an incomplete-extraction warning. The input file is not rewritten to hide the miss.
- Search widens the candidate pool as the chunk count grows, so a rare fact on a late page stays reachable. A follow-up that uses a pronoun is expanded with the previous user question before retrieval. The generator still sees the current wording.
- A long Composer summary uses one call and selects representative chapter passages. It can omit sections and table rows. Ask a focused question for source evidence of a specific financial or technical value.
- **Run class workflow** accepts a field only when its citation is real, its quote is in that chunk, and the quote contains the value's numbers and units. A wrong table row is rejected. An interpretation that is not a checked number or unit goes to review. The saved `workflow.json` records `pass`, `review`, or `fail`.
- Groq calls time out (`DIW_GROQ_TIMEOUT`, default 60s), do not use the SDK's hidden retries, and retry only rate limits and 5xx. A rate limit waits for the server's own "try again" hint. A 401 becomes "Groq rejected the API key" with the key redacted.
- Prompts and error strings are scrubbed for `gsk_…`, bearer tokens, and the configured key before they leave the process.
- Questions and extract instructions are capped at 4000 characters. Uploads are capped at 100 MB and 500 pages.
- Index writes are atomic. Document ids are hex only, so a path cannot escape `data/index`.
- An answer with no citation is rewritten once against the same retrieved chunks.
- Set `DIW_APP_PASSWORD` before binding the app to anything other than localhost. The check uses `hmac.compare_digest`.
- `scripts/eval_live.py` asks the three sample questions on Groq and checks that the cited chunk contains the fact.

Still outside this process, and required before a real multi-user deployment: a worker queue for Docling, object storage, a tenant-scoped vector database, and per-tenant token quotas. Nothing here is deployed to a cloud account. The page highlight, the library search, and the checked questions are already here.

## Layout

```
app/streamlit_app.py      UI
src/diw/                  library, including api.py and workflows.py
samples/                  agreement, scan, and samples/corpus
scripts/make_sample_pdf.py
scripts/make_corpus.py
scripts/eval_retrieval.py
scripts/eval_live.py
scripts/eval_corpus.py
Dockerfile                local API image, not published
tests/                    unit tests, plus an integration marker for Docling
```
