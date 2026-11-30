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

## Upload a PDF and start chatting

Use **Upload PDF → Add to workspace**. The app processes the PDF locally, shows reading progress, and lists page outcomes. With `DIW_CURSOR_AI_ALWAYS_ON=1` in the demo workspace, click **Chat with this document** when the PDF is ready. Add only documents you are authorized to share with Cursor. When you send a question, Composer receives the question and relevant bounded excerpts. In the synthetic pump inspection demo, Composer answered **13.7 bar** and confirmed in a follow-up that the discharge valve required no adjustment.

The fresh browser upload of the actual 100-page maintenance log took **31.91 seconds** with cached models. Browser-ready coverage was **100 readable, 0 blank, 0 failed, 0 unprocessed**. Streamlit's peak resident memory during indexing was **1.26 GiB** (Linux `VmHWM`, 1,326,188 KiB). The parser read **99** simple pages directly from the PDF text layer. **Docling** processed the page 40 table. The detailed per-page status and method are under **Technical details**. The timing is for this digital log. Scanned or complex documents can take longer. The saved live bearing answer cites page 97 and opens its highlighted source.

## Relationship and large-document checks

Open the newest saved answer to **What is the actual relation between these two documents?** The specification's page 1 table marks the HS-440-C face seal critical, specifies Shore 70A, and lists a unit cost of USD 4.80. The maintenance log's page 40 table records one HS-440-C face seal at the same unit cost. The answer links the approved part to its recorded use and leaves the relationship to the calibration device log unverified.

Both rows were already parsed correctly. Replaying the original question through the earlier retrieval code reproduced the same six passages from the saved answer. Neither table reached the generation context. The current code matches shared references locally and supplies both source passages together with their row labels and values.

| Synthetic PDF uploaded via the browser | Pages | Readable / blank / failed / unprocessed | Time to ready | App peak RSS |
| --- | ---: | --- | ---: | ---: |
| Alder Coast FY 2025 financial and operations report | 318 | 317 / 1 / 0 / 0 | 88.29 s | 2,152,344 KiB |
| Granite Reach independent inspection register | 306 | 306 / 0 / 0 / 0 | 21.82 s | 713,328 KiB |

These timings include indexing and browser confirmation with cached model files. Alder Coast used 311 direct text pages, five layout pages, and one OCR page. Granite Reach used the direct text layer throughout. The uploads ran sequentially, and their source PDFs and indexes are stored independently. The Granite Reach retry after browser cancellation had at least 1,550,180 KiB of system memory available during the measured intake. A local comparison paired the Alder Coast reserve entry on page 282 with its Granite Reach inspection record on page 268.

- **Alder Coast p. 134** — AR-6417 industrial receivables allowance of USD 8,617,240.
- **Alder Coast p. 273** — OCR recovered confirmation SC-9273 and the USD 18,420 custody fee.
- **Alder Coast p. 282** — The saved Composer answer cites the TD-7249 reserve balance of USD 27,418,650 and its review date of 18 December 2025.
- **Alder Coast p. 318** — The final-page certificate CF-6318 identifies a contingency earmark of USD 3,206,175.
- **Granite Reach p. 268** — The TD-7249 inspection confirms independent custody verification.

The reports can be regenerated with `python scripts/make_large_report.py OUTPUT.pdf` and `python scripts/make_large_report.py --companion OUTPUT.pdf`. The RBI 2023–24 report was inspected locally for layout workload. Of its 310 pages, 307 would require layout processing, so the benchmark used the synthetic reports. [RBI Annual Report 2023–24](https://www.rbi.org.in/Scripts/AnnualReportPublications.aspx?Id=1395)

## Limits and provenance

- Long Composer summaries use one run and disclose when they use a representative sample. Focused Q&A is preferable for exact requirements or values. Table grids recovered from text positions and merged cells should be checked against the PDF.
- Chat, extraction, summaries, and workflows use slots. Upload, local search, saved replay, citation viewing, and export use none. **Advanced tools → Technical details** shows the remaining local allowance. Cursor account limits are managed separately.
- Recent conversation threads live in the browser session. Individual Composer answers remain available for saved replay after a restart.
- **Technical details** retains the provider receipt and verification notes. The dashboard is configured for Composer 2.5. The API did not report the model identity on the inspected responses.
- Reuse the existing Python environment, cached models, and the Git-ignored local `.env`. The dedicated no-repository environment review is pinned to its reviewed version.

```sh
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```
