# Document Intelligence Workbench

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

| Stage | Module | What it owns |
| --- | --- | --- |
| Parse | `src/diw/parsing.py` | Docling only. Emits `ParsedBlock`. |
| Chunk | `src/diw/chunking.py` | Heading stack, text windows, row-wise table splits. |
| Retrieve | `src/diw/retrieval.py` | Dense, BM25, RRF, optional rerank. |
| Generate | `src/diw/generation.py` | Prompts, provider client, citation filter, JSON fields. |
| Index | `src/diw/store.py`, `pipeline.py` | `data/index/<id>/document.json` and `embeddings.npy`. |
| UI | `app/streamlit_app.py` | Upload, chat, extract, chunk inspector. |

The generator talks to a chat-completions client. `GroqChatLLM` is the default. `DIW_LLM_PROVIDER=xai` sends the same prompts to SpaceXAI at `https://api.x.ai/v1` (`XAI_API_KEY`, model `grok-4.7`) without touching retrieval or citations.

## Design decisions

**Tables stay grids.** Docling's TableFormer export becomes `columns` and `rows` on the block. The chunker never splits a row. If a table is too long for one chunk, each part repeats the header and records `table part i/n`. Structured extraction copies those rows into the result. The model is told not to emit a tables array. A wrong number in a fee schedule is usually a regeneration error, so the grid bypasses the model.

**Hybrid retrieval, light rerank.** Fees, party names, and cell strings are lexical. Paraphrases are not. BM25 and cosine search each return a candidate list. Reciprocal rank fusion merges them without pretending the raw scores share a scale. `cross-encoder/ms-marco-MiniLM-L-6-v2` reorders that short list. If the reranker cannot load, search still returns the fused list.

**Citations are ids, not free-typed page numbers.** Every chunk is `c000`, `c001`, … before the prompt is built. The model may cite only those ids. `resolve_citations` drops anything else, and the UI says so. Each kept id expands to page, section path, and, for a table, the grid. Retrieved chunks are listed separately from the sentences the model chose to cite, so a missed bracket does not hide the evidence. Quotes on extracted fields are checked as substrings of the cited chunk.

**Hard pages do not fail the upload.** The whole PDF is converted first. If that throws, or if it yields almost no text, the parser walks page by page and records which pages failed. Uploads stop at `DIW_MAX_PAGES` (default 30) and 30 MB, with an explicit note. Documents with very little text, or with half their pages failed, surface a reading note instead of a silent empty chat.

**Classification is a cue counter.** Invoice, contract, report, form, correspondence, or other. It does not call the LLM. Two matching cues are required, otherwise the label stays `other`.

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

The browser opens a two-column workbench: the PDF page on the left, chat and extraction on the right. **Index the sample agreement** loads the bundled contract. After an answer, **Show on page** highlights the cited region.

The first PDF download is about 0.5 GB of Docling weights, plus the embedding model (~130 MB) and the reranker (~80 MB). They cache under your Hugging Face directory.

Indexing works with no API key. Chat and extract need one.

```bash
python -m diw.doctor          # key present? sample questions retrieved?
python scripts/eval_retrieval.py
pytest                        # chunking, retrieval, citations, store
pytest -m integration         # Docling on samples/services_agreement.pdf and the scan
```

Sample files:

- `samples/services_agreement.pdf` is a 3-page agreement with a fee table.
- `samples/scanned_notice.pdf` is image-only. OCR has to read it.

Regenerate them with `python scripts/make_sample_pdf.py`.

## Example questions

Ask these of `samples/services_agreement.pdf` after indexing.

| Question | What a good answer cites |
| --- | --- |
| What is the monthly fee for document review? | The fee-schedule table, page 2, cell **450** (USD per packet). |
| What late fee applies to overdue balances? | Section 4, page 2: **1.5% per month**, Net 15. |
| Who are the parties to the agreement? | Section 1, page 1: **Northwind Analytics Ltd** and **Helios Clinics Group**. |

`scripts/eval_retrieval.py` checks the retrieval half of that table without Groq. It chunks the same strings the PDF was built from and requires each expected phrase, page, and chunk type in the top 6 hits. It does not grade the model's prose. A citation-quality pass is: ask the three questions in the app, confirm each card's page and grid, and confirm a nonsense question returns "The document does not state this."

For extract mode, use the "Key fields" preset. The fee table under the answer should show three rows, and field quotes should be marked verified.

## Model id

`GROQ_MODEL` defaults to `llama-3.3-70b-versatile`, which Groq still serves on enterprise accounts. Developer accounts have received a decommissioned-model error for that id since 16 August 2026. The client then tries `GROQ_MODEL_FALLBACKS`: `qwen/qwen3.8-27b`, then `openai/gpt-oss-120b`. The answer caption shows which id actually ran. Set `GROQ_MODEL` to the fallback directly if you want to skip the failed first call.

## Production controls in this repo

- Groq calls time out (`DIW_GROQ_TIMEOUT`, default 60s), do not use the SDK's hidden retries, and retry only rate limits and 5xx. A 401 becomes "Groq rejected the API key" with the key redacted.
- Prompts and error strings are scrubbed for `gsk_…`, bearer tokens, and the configured key before they leave the process.
- Questions and extract instructions are capped at 4000 characters. Uploads are capped at 30 MB and 30 pages.
- Index writes are atomic. Document ids are hex only, so a path cannot escape `data/index`.
- An answer with no citation is rewritten once against the same retrieved chunks.
- Set `DIW_APP_PASSWORD` before binding the app to anything other than localhost. The check uses `hmac.compare_digest`.
- `scripts/eval_live.py` asks the three sample questions on Groq and checks that the cited chunk contains the fact.

Still outside this process, and required before a real multi-user deployment: a worker queue for Docling, object storage, a tenant-scoped vector database, and per-tenant token quotas. The page highlight and the checked questions are already here.

## Layout

```
app/streamlit_app.py      UI
src/diw/                  library
samples/                  agreement PDF and image-only notice
scripts/make_sample_pdf.py
scripts/eval_retrieval.py
tests/                    unit tests, plus an integration marker for Docling
```
