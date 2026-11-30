# Document Workspace interview demo

Open [Document Workspace](http://127.0.0.1:8501). It opens on the conversation and uses the existing local index. Saved answers can be demonstrated without spending a live slot.

## Fastest demo

1. In the sidebar, open **Earlier saved answers** and choose the machining tolerance answer. Click **[1] Page 1** to see **±0.05 mm** highlighted on the approved parts table. Open **Sources** to show the document name, section, and supporting quote.
2. Open the saved invoice comparison. Verify **INV-2026-1844**, **six units**, and **±0.05 mm**. Its numbered references open two different PDFs. The saved follow-up shows **USD 86.40**. The warranty answer shows how the workspace handles missing evidence.
3. Select **New conversation** and choose the approved PDF or PDFs in **Documents in this conversation**. Show a live question if a slot is available. One question and its follow-up each use a slot. Changing the document selection starts a new conversation so earlier questions stay with their original selection.
4. Open **Documents**, select `helios_maintenance_log.pdf`, and expand **Search this document locally**. Use the questions below and open the matching source. These searches use no Composer slots.
5. Open **Advanced tools → Extraction**, select the scanned invoice, and expand **Previous extraction**. Verify the **USD 6,391.87** total and download CSV or JSON. Two line-item values need review against the PDF because the quoted text omits the unit. **Workflows** and **Evaluation** remain under Advanced tools.

| Local search | Verified PDF evidence |
| --- | --- |
| What is the unit cost of seal kit SK-12? | Page 40. **USD 44.20 per unit** in the parts table. |
| What torque was applied to bearing lot BL-7741? | Page 97. **18.6 Nm** after the sleeve replacement. |
| What happened on site visit 100? | Page 100. **Filter pressure was normal. No unscheduled parts were replaced.** |
| What is closure code ZZ-1009? | The separate `final_page_fact.pdf` fixture, page 4. Select **Open page 4** on the saved index’s cross-page search result. |

## Upload and authorize a PDF

Use **Upload PDF → Add to workspace**. The app processes the PDF locally, shows reading progress, and lists page outcomes. Review the file and its sharing permissions. If it is public, synthetic, or otherwise authorized non-confidential content, confirm **I’m authorized to share this document** and click **Enable AI analysis**. Composer receives relevant bounded excerpts and questions. It does not receive the PDF file. **Revoke AI access** stops future submissions for that exact hash. Earlier remote history is retained. A fresh synthetic pump inspection PDF was authorized, answered **13.7 bar**, and supported a follow-up confirming the discharge valve required no adjustment.

The fresh browser upload of the actual 100-page maintenance log took **31.91 seconds** with cached models. Browser-ready coverage was **100 readable, 0 blank, 0 failed, 0 unprocessed**. Streamlit's peak resident memory during indexing was **1.26 GiB** (Linux `VmHWM`, 1,326,188 KiB). The parser read **99** simple pages directly from the PDF text layer. **Docling** processed the page 40 table. The detailed per-page status and method are under **Technical details**. The timing is for this digital log. Scanned or complex documents can take longer. The saved live bearing answer cites page 97 and opens its highlighted source.

## Limits and provenance

- Long Composer summaries use one run and disclose when they use a representative sample. Focused Q&A is preferable for exact requirements or values. Table grids recovered from text positions and merged cells should be checked against the PDF.
- Chat, extraction, summaries, and workflows use slots. Upload, local search, saved replay, citation viewing, and export use none. Advanced tools shows the current local allowance, which is separate from Cursor account limits. The verified ledger contained **9 of 20** used after this refinement.
- Recent conversation threads live in the browser session. Individual Composer answers remain available for saved replay after a restart.
- **Technical details** retains the provider receipt and verification notes. The dashboard is configured for Composer 2.5. The API did not report the model identity on the inspected responses.
- Reuse the existing Python environment, cached models, and the Git-ignored local `.env`. The dedicated no-repository environment review is pinned to its reviewed version.

```sh
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```
