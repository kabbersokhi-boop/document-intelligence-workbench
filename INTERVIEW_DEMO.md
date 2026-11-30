# Document Intelligence Workbench demo

Start at [the local Workbench](http://127.0.0.1:8501). Library → **Index the Helios library** creates the synthetic collection from PDFs. In Library, open the specification and invoice to show their classifications, indexed evidence, and OCR coverage. The invoice renderer has one OCR-backed text chunk, including the invoice lines and totals.

## Question sequence

| View | Exact prompt or action | Check against |
| --- | --- | --- |
| Document Analyst → Active document → `helios_parts_spec.pdf` | What machining tolerance is specified for the HS-440-A sensor head? Cite the parts table. | Specification, page 1, parts table, **±0.05 mm**. |
| Document Analyst → Library | Which invoice billed Helios for the HS-440-A sensor head, how many were billed, and what tolerance applies to it in the specification? Cite both files. | Scanned invoice, page 1, **INV-2026-1844**, six units. Specification, page 1, **±0.05 mm**. |
| Same library conversation | What is its unit cost in the specification? | Specification, page 1, parts table, **USD 86.40**. |
| Workflows → `helios_invoice_scan.pdf` | Run class workflow. | Invoice, page 1. Verify **Northwind Analytics Ltd**, **INV-2026-1844**, **Net 15**, and **USD 6,391.87** against the evidence quotes. Review the field validation outcome and export JSON or CSV. |
| Only if approved capacity remains | What is the manufacturer's warranty period for the HS-440-A sensor head? | The synthetic specification and invoice omit the warranty period. Expect insufficient evidence. |

Use **Show on page** to move the viewer to the cited file and highlight source geometry when available. In Extraction, **Show table on page** highlights the source grid even when the model is unavailable. Evaluation displays the recorded BGE benchmark and its scope. Overview shows completed live answers from the local ledger with their actual Cursor run IDs. Expand a saved answer and choose **Open saved analysis** to revisit it beside the cited PDF without using a run.

## Local configuration

Reuse the project's Python environment and cached Docling and BGE models. Configure Composer using the variables in `.env.example`. Keep credentials in a gitignored local `.env` with mode 0600. Set the reviewed environment version and inheritance review flag only after reviewing the designated Cursor environment. The API omits model identity on the observed run payload, so the UI distinguishes the dashboard-configured model from actual completed runs.

```sh
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Each submitted chatbot turn, extraction, workflow, or summary uses a Composer slot. PDF ingestion, OCR, citation viewing, and export use no slots. The local allowance is separate from Cursor account limits. Use only synthetic questions and bundled synthetic documents for Composer. Uploads can still be parsed, classified, and inspected locally. Table grids inferred from text positions require review, merged cells have limited geometry, and long-document summaries may omit middle text and table rows.
