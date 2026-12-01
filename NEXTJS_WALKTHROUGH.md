# Papertrail · interview walkthrough

Open the [Next.js workspace](http://127.0.0.1:3100). The application uses the original indexed PDFs, inference ledger, and Cursor Composer agent. AI analysis is available for every indexed PDF. In Document Analyst, select the PDFs you want to ask about and send a question. Composer receives the question and relevant excerpts. Saved answers replay without a model call.

## Five-minute demonstration

1. **Document Analyst.** Open the saved answer beginning *Compare the Helios parts specification and maintenance log*. It finds the HS-440-C face seal in both records at USD 4.80. Click a numbered citation for specification page 1, then maintenance log page 40. Show the highlighted table on each original page. The saved follow-up *How many of that same component were used?* finds one unit in the log.
2. **Document Library.** Open the 318-page Alder Coast report and search for `TD-7249 on page 282`. Open the matching page for the USD 27,418,650 reserve and 18 December 2025 review date. Select a PDF to see classification, page coverage, and local search. Upload runs one PDF at a time and can be cancelled during indexing.
3. **Extraction Studio.** Choose `helios_invoice_scan.pdf` and review the saved fields for INV-2026-1844. The accepted total is USD 6,391.87. Two line descriptions need review against the scan. Export the record as JSON or CSV. Choose `helios_parts_spec.pdf` and select **Original tables** to open a parser-extracted grid at its source page.
4. **Workflows → Invoice reconciliation.** Select the three Northstar PDFs from [samples/reconciliation](samples/reconciliation/). If they are absent from the library, upload them one at a time from the reconciliation form. Run **Compare documents**. Both document references match. CP-100 satisfies the order and contract. DS-240 is billed at USD 87.75 per unit against USD 82.50. VT-360 is billed for 12 units against an order of 10 and a contract maximum of 10. Open source references and export the review report as CSV and JSON. The fixtures are fictional and reconciliation runs locally.
5. **Workflows → Document checklist.** Choose the Helios invoice to show its genuine saved **Review** result and field decisions. **Settings** shows evaluation and remaining local Composer runs.

For the AI Lead / Generative AI Engineer conversation, lead with the two-source answer and invoice exception report. The first shows evidence-grounded RAG and a contextual follow-up. The second shows how parsed document evidence becomes a reviewable business outcome with deterministic financial checks and exportable provenance.

## Run locally

Use the existing Python environment and server-side `.env`. Run FastAPI from the repository root with a single worker:

```sh
DIW_CURSOR_AI_ALWAYS_ON=1 PYTHONPATH=src python -m uvicorn diw.api:create_app --factory --host 127.0.0.1 --port 8101
```

Build and serve the frontend in another terminal:

```sh
cd frontend
npm ci
npm run build
npm run start -- --hostname 127.0.0.1 --port 3100
```

The Next.js server proxies workspace requests to `127.0.0.1:8101`. Set `DIW_BACKEND_URL` on the Next.js server to change that address. The browser never needs a Cursor credential.

The [Streamlit fallback](http://127.0.0.1:8501) can replay saved answers while FastAPI owns the models. For uploads, local searches, or new analyses in Streamlit, stop FastAPI first. Refresh or restart Streamlit to pick up documents added by FastAPI. Stop Streamlit before returning to FastAPI for model-backed actions. To start the fallback from the repository root:

```sh
DIW_CURSOR_AI_ALWAYS_ON=0 python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

## Verification and scope

- Browser verification covered citable saved and live conversations, signed follow-up history, highlighted page navigation, upload and cancellation, local search, document removal, saved extraction and checklist results, reconciliation and downloads. Existing records and indexes were preserved.
- Acceptance runs were `run-144c3321-eddd-4618-bc02-aa82a57520cd` and `run-832736d7-c5bf-4ba8-924b-f010220fed56`. The ledger moved from 12 to 14 used of 30. The first response cited both source PDFs. The follow-up used the first response's signed history and cited the page 40 quantity.
- Reconciliation reads structured indexed tables and explicit purchase order and contract references. It supports common column headings, unit aliases, and explicit currencies. Missing and ambiguous evidence needs review. Free-form terms, custom line layouts, unit conversions, and pooled quantities across multiple invoices require human review.
- Conversation grouping is stored in the browser. Individual genuine answers are preserved in the backend ledger. Starting a new conversation renews signed context after a backend restart.

## Manufacturing RFQ demo

Open **Workflows → RFQ Intelligence**. Paste the [synthetic Canco enquiry](samples/rfq/canco-synthetic-enquiry.txt), select the indexed Canco chemical anchor catalogue, and confirm that the enquiry and selected excerpts are authorized for external analysis. For the tested result, select the Canco entry under **Saved RFQ reports**. Saved reports can be reopened and exported without running Composer.

Open the thread diameter, grade, finish and length evidence. The M20 diameter fits the listed range. The catalogue lists property class 8.8 and shows HDG in its materials/options row. The full 250 mm configuration, stock availability and engineering suitability require separate review.

The [independent catalogue](samples/rfq/independent-technical-catalogue.pdf) pairs with the [supported enquiry](samples/rfq/independent-supported-enquiry.txt) and [exceptions enquiry PDF](samples/rfq/independent-exceptions-enquiry.pdf). The supported enquiry has one exact guide-roller catalogue row. The exceptions enquiry requests a conflicting finish and a radial load the catalogue cannot establish.

RFQ accepts one pasted enquiry up to 8,000 characters or one fully indexed enquiry PDF within the text budget, and up to four catalogues. Exact matches require one explicit indexed table row containing the requested identity and options. The report still requires human review for engineering suitability or commercial commitments.
