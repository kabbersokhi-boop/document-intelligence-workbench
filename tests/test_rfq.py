from dataclasses import replace
import json
from pathlib import Path
import re

from fastapi.testclient import TestClient

from diw.api import create_app
from diw.parsing import ParseResult
from diw.pipeline import Workbench
from diw.retrieval import HashEmbedder
from diw.types import ParsedBlock

from test_library import _settings

FIXTURES = Path(__file__).resolve().parents[1] / "samples/rfq"
COLUMNS = ["Part number", "Product", "Material", "Dimensions", "Surface finish"]
ROWS = [["GR-240", "guide rollers", "POM", "40 mm", "Ground"],
        ["GR-360", "guide rollers", "Aluminium", "60 mm", "Anodized"]]
BOXES = [dict(page=1, x0=.12, y0=.10, x1=.88, y1=.32)]


class RFQFixtureParser:
    def parse(self, path, on_status=None):
        import pypdfium2 as pdfium
        from contextlib import closing
        with pdfium.PdfDocument(path) as pdf, closing(pdf[0]) as page, closing(page.get_textpage()) as text:
            content = text.get_text_bounded()
        if "Synthetic technical catalogue" in content:
            block = ParsedBlock("table", "", 1, table_columns=COLUMNS, table_rows=ROWS, boxes=BOXES)
        else:
            block = ParsedBlock("text", content, 1, boxes=BOXES)
        return ParseResult([block], page_count=1)


class RFQFixtureComposer:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, **kwargs):
        self.calls += 1
        request = messages[-1]["content"]
        enquiry, catalogue = request.split("Catalogue excerpts:", 1)
        source_id = re.search(r"\[(email|e\d+)\]", enquiry)[1]
        catalogue_id = re.search(r"\[(s\d+)\]", catalogue)[1]
        values = {"customer": "Meridian Test Systems", "product": "guide rollers", "sku": "GR-240",
                  "quantity": "24", "material": "POM", "dimensions": "40 mm",
                  "finish": "Anodized" if "Anodized" in enquiry else "Ground",
                  "performance": "800 N", "delivery": "tomorrow"}
        requirements = [
            {"field": field, "value": value, "source_id": source_id, "quote": value}
            for field, value in values.items()
        ]
        exact_row = "| GR-240 | guide rollers | POM | 40 mm | Ground |"
        return json.dumps({
            "requirements": requirements,
            "findings": [
                {"field": "finish", "status": "conflict", "source_id": catalogue_id, "quote": exact_row},
                {"field": "performance", "status": "listed_separately", "source_id": catalogue_id, "quote": "800 N"},
            ] if values["finish"] == "Anodized" else [],
            "configuration": {"source_id": catalogue_id, "quote": exact_row},
        })


def make_fixture_app(data_dir):
    parser = RFQFixtureParser()
    llm = RFQFixtureComposer()
    bench = Workbench(replace(_settings(data_dir), llm_provider="cursor_composer", cursor_ai_always_on=True),
                      parser=parser, embedder=HashEmbedder(), llm=llm)
    records = {}
    for name in ("independent-technical-catalogue.pdf", "independent-exceptions-enquiry.pdf"):
        records[name] = bench.ingest(FIXTURES / name, name)
    return create_app(bench), llm, records


def test_rfq_requires_approval_and_replays_exact_configuration_and_exceptions(tmp_path):
    app, llm, records = make_fixture_app(tmp_path)
    client = TestClient(app)
    catalogue, enquiry = records.values()
    base = {"catalogue_ids": [catalogue.doc_id], "approved_documents": {catalogue.doc_id: catalogue.sha256}}
    pasted = (FIXTURES / "independent-supported-enquiry.txt").read_text()
    path = "/workspace/rfq"
    assert client.post(path, json={**base, "enquiry_text": pasted}).status_code == 403
    approved = {**base, "enquiry_text": pasted, "authorized_to_share": True}
    assert client.post(path, json={**approved, "approved_documents": {catalogue.doc_id: "0" * 64}}).status_code == 403
    assert llm.calls == 0
    response = client.post(path, json=approved)
    assert response.status_code == 200, response.text
    exact = response.json()
    assert exact["configuration"] == "confirmed_match"
    assert exact["requirements"][9]["status"] == "confirmed_match"
    assert client.get(f"{path}/{exact['id']}").json() == exact

    response = client.post(path, json={
        **base, "enquiry_id": enquiry.doc_id, "authorized_to_share": True,
        "approved_documents": base["approved_documents"] | {enquiry.doc_id: enquiry.sha256},
    })
    assert response.status_code == 200, response.text
    report = response.json()
    fields = {row["field"]: row for row in report["requirements"]}
    assert report["configuration"] == "engineering_review"
    assert report["overall"] == "conflict"
    assert fields["finish"]["status"] == "conflict"
    assert fields["performance"]["value"] == "800 N"
    assert fields["performance"]["status"] == "engineering_review"
    assert fields["delivery"]["value"] is None
    assert fields["delivery"]["status"] == "missing_requirement"
    assert {citation["doc_id"] for citation in report["citations"].values()} == {catalogue.doc_id, enquiry.doc_id}
    assert llm.calls == 2
    assert len(client.get(path).json()) == 2


def test_independent_option_lists_stay_separate_and_keep_original_catalogue_labels():
    from diw.rfq import _verified_report
    from diw.types import Chunk

    table = ("Table\n\n| Spec | Options |\n| --- | --- |\n| Property class | 6.8 / 10.9 |"
             "\n| Material | SS · HDG |\n| Size range | M8 - M24 |")
    chunk = Chunk("c001", "table", table, 1, 1, [], table,
                  table_columns=["Spec", "Options"],
                  table_rows=[["Property class", "6.8 / 10.9"], ["Material", "SS · HDG"], ["Size range", "M8 - M24"]])
    enquiry = "Customer requests M12, property class 10.9, hot-dip galvanized. Confirm availability."
    response = {
        "requirements": [{"field": k, "value": v, "source_id": "email", "quote": enquiry} for k, v in {
            "thread_diameter": "M12", "grade": "property class 10.9", "finish": "hot-dip galvanized",
            "instructions": "Confirm availability",
        }.items()],
        "findings": [
            {"field": "thread_diameter", "status": "within_range", "source_id": "s00", "quote": "M8 - M24"},
            {"field": "grade", "status": "within_range", "source_id": "s00", "quote": "6.8 / 10.9"},
        ],
        "configuration": {"source_id": "s00", "quote": table},
    }
    report = _verified_report(response, {"email": (None, enquiry, None)}, {"s00": (chunk, table, None)})
    rows = {row["field"]: row for row in report["requirements"]}
    assert rows["thread_diameter"]["status"] == "within_range"
    assert rows["grade"]["status"] == "listed_separately"
    assert rows["finish"]["status"] == "listed_separately"
    assert rows["finish"]["catalogue_quote"] == "| Material | SS · HDG |"
    assert rows["instructions"]["value"] == "Confirm availability"
    assert report["configuration"] == "engineering_review"
