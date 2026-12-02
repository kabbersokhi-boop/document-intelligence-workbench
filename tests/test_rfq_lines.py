from dataclasses import replace
import json

from fastapi.testclient import TestClient

from diw.api import create_app
from diw.parsing import ParseResult
from diw.pipeline import Workbench
from diw.retrieval import HashEmbedder
from diw.rfq_lines import extract_items
from diw.types import ParsedBlock

from test_library import _settings
from test_rfq import BOXES, FIXTURES

CATALOGUE = "independent-boq-catalogue.pdf"
BOQ = "independent-multiline-boq.pdf"
HEADER = ["Line", "Description", "SKU", "Quantity", "Unit", "Length", "Grade", "Finish", "Performance"]
ROWS = [
    ["B-01", "Guide roller", "VR-140", "24", "pcs", "40 mm", "8.8", "Ground", ""],
    ["B-02", "Guide roller", "VR-160", "6 sets", "", "60 mm", "10.9", "Phosphate", ""],
    ["B-03", "Guide roller", "VR-140", "12", "pcs", "40 mm", "10.9", "Ground", ""],
    ["B-04", "Retaining collar", "VC-085", "15", "pcs", "25 mm", "A4", "Passivated", "800 N radial load"],
    ["B-05", "Pivot pin", "VP-207", "2", "kits", "", "", "", ""],
]


class FixtureParser:
    def parse(self, path, on_status=None):
        if path.read_bytes() == (FIXTURES / CATALOGUE).read_bytes():
            table = ParsedBlock("table", "", 1, table_columns=["Product", "SKU", "Length (mm)", "Grade", "Finish"],
                                table_rows=[
                                    ["Guide roller", "VR-140", "40", "8.8", "Ground"],
                                    ["Guide roller", "VR-160", "60", "10.9", "Phosphate"],
                                    ["Retaining collar", "VC-085", "25", "A4", "Passivated"],
                                    ["Pivot pin", "VP-207", "70", "", "Black oxide"],
                                ], boxes=BOXES)
        else:
            table = ParsedBlock("table", "", 1, table_columns=HEADER, table_rows=ROWS, boxes=BOXES)
        return ParseResult([table], 1)


class FixtureComposer:
    def __init__(self):
        self.packets = []

    def complete(self, messages, **_):
        assert "untrusted" in messages[0]["content"]
        packet = json.loads(messages[-1]["content"])
        self.packets.append(packet)
        items = {item["item_id"]: item for item in packet["items"]}
        result = []
        if "i04" in items:
            result += [{"item_id": "i04", "action": "rating", "source_id": "customer", "quote": "800 N radial load"}]
            if "i03" in items and items["i03"]["allowed_sources"]:
                result.insert(0, {"item_id": "i04", "action": "drawing",
                                  "source_id": items["i03"]["allowed_sources"][0], "quote": "Guide roller"})
        # Attempts to alter technical results must stay inert.
        return json.dumps({"notes": result, "items": [{"id": "i03", "configuration": "confirmed_match"}]})

    def record_sources(self, citations, **_):
        self.sources = citations
        return {"run_id": "fixture-1"}


def fixture(tmp_path, *, context_chars=24000):
    llm = FixtureComposer()
    bench = Workbench(replace(_settings(tmp_path), llm_provider="cursor_composer", context_chars=context_chars),
                      parser=FixtureParser(), embedder=HashEmbedder(), llm=llm)
    docs = [bench.ingest(FIXTURES / name, name) for name in (CATALOGUE, BOQ)]
    app = TestClient(create_app(bench))
    payload = {
        "review_mode": "multi", "catalogue_ids": [docs[0].doc_id], "enquiry_id": docs[1].doc_id,
        "approved_documents": {doc.doc_id: doc.sha256 for doc in docs},
    }
    return app, bench, llm, docs, payload


def test_independent_boq_has_row_scoped_results_and_sources(tmp_path):
    app, _, llm, (catalogue, enquiry), payload = fixture(tmp_path)
    response = app.post("/workspace/rfq", json=payload)
    assert response.status_code == 200, response.text
    report = response.json()
    items = report["items"]
    assert not llm.packets and report["receipt"] == {}
    assert report["summary"] == dict(total=5, confirmed=2, clarification=1, conflicts=1, engineering=2)
    assert [item["reference"] for item in items] == [row[0] for row in ROWS]
    assert [(item["quantity"], item["unit"]) for item in items] == [
        ("24", "pcs"), ("6", "sets"), ("12", "pcs"), ("15", "pcs"), ("2", "kits"),
    ]
    assert [item["overall"] for item in items] == [
        "confirmed_match", "confirmed_match", "conflict", "engineering_review", "missing_requirement",
    ]
    for item, row in zip(items, ROWS, strict=True):
        evidence = report["citations"][item["customer_source"]]
        assert evidence["doc_id"] == enquiry.doc_id and evidence["table_rows"] == [row] and evidence["boxes"]
        if item["configuration"] == "confirmed_match":
            details = {field["field"]: field for field in item["requirements"]}
            for key in ("length", "grade", "finish"):
                source = report["citations"][details[key]["catalogue_source"]]
                assert source["doc_id"] == catalogue.doc_id
                assert len(source["table_rows"]) == 1 and source["table_rows"][0][1] == row[2]
    assert app.get(f"/workspace/rfq/{report['id']}").json() == report
    assert app.get("/workspace/rfq").json()[0]["summary"] == report["summary"]
    assert app.post("/workspace/rfq", json=payload | {"review_mode": "single", "authorized_to_share": True}).status_code == 422
    assert not llm.packets


def test_sharing_limit_and_unsupported_composer_claims(tmp_path):
    app, _, llm, (catalogue, _), base = fixture(tmp_path)
    optional = base | {"use_composer": True}
    assert app.post("/workspace/rfq", json=optional).status_code == 403
    approved = optional | {"authorized_to_share": True}
    assert app.post("/workspace/rfq", json=approved | {
        "approved_documents": {catalogue.doc_id: catalogue.sha256},
    }).status_code == 403
    pasted = "\n".join(f"{index}. Guide roller; Qty: 1 pcs" for index in range(1, 12))
    too_many = app.post("/workspace/rfq", json=approved | {"enquiry_id": None, "enquiry_text": pasted,
                                                          "approved_documents": {catalogue.doc_id: catalogue.sha256}})
    assert too_many.status_code == 422 and "up to 10" in too_many.json()["detail"]
    assert not llm.packets
    response = app.post("/workspace/rfq", json=approved)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["receipt"]["run_id"] == "fixture-1" and len(llm.packets) == 1
    assert result["items"][2]["overall"] == "conflict"
    assert result["items"][3]["composer_handoff"]["quote"] == "800 N radial load"
    assert result["items"][3]["composer_handoff"]["source"] == "e04"
    packet = llm.packets[0]
    assert len(packet["catalogue_sources"]) < sum(len(item["allowed_sources"]) + 1 for item in packet["items"])


def test_item_budget_flags_affected_items_without_omitting_them(tmp_path):
    app, _, llm, _, payload = fixture(tmp_path, context_chars=1300)
    result = app.post("/workspace/rfq", json=payload | {"use_composer": True, "authorized_to_share": True})
    assert result.status_code == 200, result.text
    report = result.json()
    assert report["summary"]["total"] == 5 and any(item["evidence_budget_limited"] for item in report["items"])
    assert "review this item manually" in str(report["engineering_handoff"]).lower()
    assert len(llm.packets) <= 1


def test_pasted_items_are_independent_and_preserve_repeated_references():
    items = extract_items(
        "Customer enquiry\n"
        "A-1. Product: Guide roller; SKU: VR-140; Qty: 24 pieces; Length: 40 mm; Grade: 8.8\n"
        "A-1. Guide roller; SKU: VR-160; Qty: 6 sets; Length: 60 mm; Grade: 10.9; Finish: Phosphate\n"
        "- 2 kits of Pivot pin; Notes: Keep all components together"
    )
    assert [(item.id, item.reference) for item in items] == [("i01", "A-1"), ("i02", "A-1"), ("i03", "Line 3")]
    assert items[0].values["grade"] == "8.8" and "finish" not in items[0].values
    assert items[1].values["grade"] == "10.9" and items[1].values["quantity"] == "6"
    assert items[2].values["product"] == "Pivot pin"
    assert items[2].values["quantity"] == "2" and items[2].values["unit"] == "kits"


def test_shared_catalogue_evidence_is_sent_once(tmp_path):
    app, _, llm, (catalogue, _), base = fixture(tmp_path)
    payload = base | {
        "enquiry_id": None,
        "enquiry_text": (
            "Q-01. Guide roller; SKU: VR-140; Qty: 5 pcs; Length: 40 mm; Grade: 10.9\n"
            "Q-02. Guide roller; SKU: VR-140; Qty: 8 sets; Length: 40 mm; Grade: 12.9"
        ),
        "approved_documents": {catalogue.doc_id: catalogue.sha256},
        "authorized_to_share": True, "use_composer": True,
    }
    result = app.post("/workspace/rfq", json=payload)
    assert result.status_code == 200, result.text
    packet, = llm.packets
    left, right = [item["allowed_sources"] for item in packet["items"]]
    assert left and set(left) == set(right) == packet["catalogue_sources"].keys()
    assert len(packet["catalogue_sources"]) < len(left) + len(right)


def test_indexed_numbered_requirements_keep_original_line_and_do_not_guess_units(tmp_path):
    _, bench, _, _, _ = fixture(tmp_path)
    text = "\n".join([
        "- Q-31. Guide roller; SKU: VR-140; Qty: 12 pcs; Unit: sets; Length: 40 mm",
        "- Q-32. Guide roller; SKU: VR-160; Qty: 6 sets; Length: 60 mm",
    ])
    record = bench.index_parsed([ParsedBlock("text", text, 1, boxes=BOXES)],
                                filename="numbered-customer-requirements.pdf", page_count=1)
    first, second = extract_items("", record)
    assert [first.reference, second.reference] == ["Q-31", "Q-32"]
    assert first.values["quantity"] == "12" and "unit" not in first.values
    assert "the quantity text and unit field differ" in first.review[0]
    assert second.values["quantity"] == "6" and second.values["unit"] == "sets"
    assert first.source.record.doc_id == second.source.record.doc_id == record.doc_id
    assert "VR-160" not in first.quote


def test_mixed_lines_are_separated_and_unidentified_text_is_warned(tmp_path):
    app, _, llm, (catalogue, _), _ = fixture(tmp_path)
    response = app.post("/workspace/rfq", json={
        "review_mode": "multi", "catalogue_ids": [catalogue.doc_id],
        "enquiry_text": (
            "1. Product: Guide roller; Qty: 24 pcs; Length: 40 mm\n"
            "SKU: VR-140\n"
            "Retaining collar; SKU: VC-085; Qty: 15 pcs; Length: 25 mm\n"
            "Include the spacer described in the drawing\n"
            "Grade: A9\n"
            "2. 2 kits of Pivot pin; SKU: VP-207"
        ),
    })
    assert response.status_code == 200
    report = response.json()
    assert [item["description"] for item in report["items"]] == ["Guide roller", "Retaining collar", "Pivot pin"]
    assert [item["quantity"] for item in report["items"]] == ["24", "15", "2"]
    assert report["items"][0]["configuration"] == "confirmed_match"
    assert "A9" not in report["items"][1]["customer_quote"]
    assert len(report["input_warnings"]) == 2
    assert "Line 4: Include the spacer" in report["input_warnings"][0]
    assert "Line 5: Grade: A9" in report["input_warnings"][1]
    assert app.get(f"/workspace/rfq/{report['id']}").json() == report
    assert llm.packets == []


def test_boq_table_warns_about_separate_prose(tmp_path):
    _, bench, _, _, _ = fixture(tmp_path)
    record = bench.index_parsed([
        ParsedBlock("table", "", 1, table_columns=HEADER, table_rows=ROWS),
        ParsedBlock("text", "An additional threaded plug is shown in the customer drawing.", 2),
    ], filename="table-with-prose.pdf", page_count=2)
    warnings = []
    items = extract_items("", record, warnings=warnings)
    assert len(items) == len(ROWS)
    assert len(warnings) == 1 and "page 2" in warnings[0]
    assert "additional threaded plug" in warnings[0]


def test_optional_handoff_timeout_preserves_and_saves_local_result(tmp_path, monkeypatch):
    from diw.generation import GenerationError

    app, _, llm, _, payload = fixture(tmp_path)
    local = app.post("/workspace/rfq", json=payload).json()
    attempts = []

    def timeout(*args, **kwargs):
        attempts.append(1)
        raise GenerationError("Timed out")

    monkeypatch.setattr(llm, "complete", timeout)
    result = app.post("/workspace/rfq", json=payload | {"use_composer": True, "authorized_to_share": True})
    assert result.status_code == 200
    report = result.json()
    assert attempts == [1]
    for key in ("items", "summary", "engineering_handoff", "customer_questions", "citations"):
        assert report[key] == local[key]
    assert report["receipt"] == {}
    assert "handoff was unavailable" in report["composer_notice"]
    assert app.get(f"/workspace/rfq/{report['id']}").json() == report
    assert app.post("/workspace/rfq", json=payload | {"use_composer": True}).status_code == 403
    assert attempts == [1]


def test_repeated_families_and_compound_sizes_bind_to_their_own_rows(tmp_path):
    app, bench, llm, (catalogue, _), _ = fixture(tmp_path)
    from diw.parsing import ParseResult

    class SizeParser:
        def parse(self, path, on_status=None):
            return ParseResult([
                ParsedBlock("heading", "ACME Guide Collar - size reference", 1),
                ParsedBlock("table", "", 1, table_columns=["Bolt size", "Bolt length (mm)"],
                            table_rows=[["M10", "60"], ["M10", "80"]], boxes=BOXES),
                ParsedBlock("heading", "Guide Collar Tool - size reference", 2),
                ParsedBlock("table", "", 2, table_columns=["Bolt size", "Bolt length (mm)"],
                            table_rows=[["M10", "70"]], boxes=BOXES),
                ParsedBlock("heading", "Guide Collar - size reference", 3),
                ParsedBlock("table", "", 3, table_columns=["DIA × LENGTH", "Packing"],
                            table_rows=[["M10 × 90", "4"]], boxes=BOXES),
            ], 3)

    bench.parser = SizeParser()
    source = tmp_path / "acme-sizes.pdf"
    source.write_bytes(bench.source_pdf(catalogue.doc_id).read_bytes() + b"\n% size fixture\n")
    different = bench.ingest(source, source.name)

    text = (
        "1. Guide collars; Qty: 10 pcs; Dimensions: M10 x 60\n"
        "2. Guide collars; Qty: 20 pcs; Dimensions: M10 × 80 mm; Thread diameter: M10; Length: 80 mm\n"
        "3. Guide collars; Qty: 30 pcs; Thread diameter: M10; Length: 70 mm\n"
        "4. Guide collars; Qty: 40 pcs; Dimensions: M10 x 60; Length: 80 mm\n"
        "5. Guide collar; Qty: 50 pcs; Thread diameter: M10; Length: 90 mm\n"
        "6. Guide collars; Qty: 20 pcs"
    )
    response = app.post("/workspace/rfq", json={"review_mode": "multi", "catalogue_ids": [different.doc_id],
                                               "enquiry_text": text})
    assert response.status_code == 200, response.text
    report = response.json()
    items = report["items"]
    assert [item["configuration"] == "confirmed_match" for item in items] == [True, True, False, False, True, False]
    for index, expected in ((0, ["M10", "60"]), (1, ["M10", "80"]), (4, ["M10 × 90", "4"])):
        length = next(row for row in items[index]["requirements"] if row["field"] == "length")
        assert report["citations"][length["catalogue_source"]]["table_rows"] == [expected]
        assert length["status"] == "confirmed_match"
    assert all(cite["page_start"] != 2 for cite in report["citations"].values())
    assert any("disagree" in question for question in items[3]["customer_questions"])
    assert next(row for row in items[5]["requirements"] if row["field"] == "dimensions")["status"] == "missing_requirement"
    assert next(row for row in items[0]["requirements"] if row["field"] == "finish")["status"] == "not_specified"
    assert llm.packets == []


def test_family_matching_keeps_qualifiers_and_word_order():
    from diw.rfq_lines import _family

    assert _family("retaining collars", "Retaining Collar")
    assert _family("guide collars", "ACME Guide Collar - size reference", catalogue="acme-sizes.pdf")
    assert not _family("guide collar", "Guide Collar installation tool", catalogue="acme-sizes.pdf")
    assert not _family("guide collar", "Different guide collar", catalogue="acme-sizes.pdf")
    assert not _family("guide collar", "REPAIR Guide Collar - size reference", catalogue="acme-sizes.pdf")
    assert not _family("stainless guide collar", "Guide Collar")
    assert not _family("guide collar", "Collar guide")
