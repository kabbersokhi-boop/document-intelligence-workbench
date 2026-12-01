from fastapi.testclient import TestClient

from diw.api import create_app
from diw.pipeline import Workbench
from diw.reconciliation import reconcile
from diw.retrieval import HashEmbedder
from diw.types import ParsedBlock

from test_library import _settings


def add(bench, name, reference, rows, columns=None):
    return bench.index_parsed([
        ParsedBlock("text", reference, 1),
        ParsedBlock("table", "Line items", 2, table_columns=columns or [
            "Item code", "Description", "Quantity", "Unit", "Unit price USD", "Line amount USD"
        ], table_rows=rows, boxes=[dict(page=2, x0=.1, y0=.35, x1=.9, y1=.65)]),
    ], filename=name, page_count=2)


def test_reconciliation_uses_exact_decimal_values_limits_and_source_pages(tmp_path):
    bench = Workbench(_settings(tmp_path), embedder=HashEmbedder())
    invoice = add(bench, "invoice.pdf", "Purchase order: PO-813\nContract: CT-847", [
        ["TA-130", "Pressure gauge", "3", "EA", "0.10", "0.30"],
        ["SE-580", "Coupling", "5", "EA", "10.07", "50.35"],
        ["SY-949", "Oil filter", "7", "EA", "USD 3.26", "22.82"],
    ])
    order = add(bench, "order.pdf", "Purchase order: PO813 Contract: CT-847 Buyer: Example Ltd", [
        ["TA 130", "Pressure gauge", "3", "Each", "USD 0.100", "0.30"],
        ["SE 580", "Coupling", "5", "Each", "10.02", "50.10"],
        ["SY 949", "Oil filter", "6", "Each", "3.26", "19.56"],
    ])
    contract = add(bench, "contract.pdf", "Contract: CT847", [
        ["ta–130", "Pressure gauge", "10", "Pieces", "0.10"],
        ["se–580", "Coupling", "5", "Pieces", "10.02"],
        ["sy–949", "Oil filter", "6", "Pieces", "3.26"],
    ], ["Item code", "Description", "Max quantity", "Unit", "Agreed unit price USD"])

    client = TestClient(create_app(bench))
    mapping = {"invoice": invoice.doc_id, "purchase_order": order.doc_id, "contract": contract.doc_id}
    data = client.post("/workspace/reconcile", json=mapping)
    assert data.status_code == 200
    result = data.json()
    assert [ref["status"] for ref in result["references"]] == ["matched", "matched"]
    rows = {row["item"]: row for row in result["rows"]}
    assert [row["status"] for row in rows.values()] == ["matched", "mismatched", "mismatched"]
    assert {check["field"] for check in rows["SE-580"]["checks"]} == {"Unit price"}
    assert {check["field"] for check in rows["SY-949"]["checks"]} == {"Quantity"}
    assert any("contract maximum" in check["reason"] for check in rows["SY-949"]["checks"])
    assert rows["TA-130"]["values"]["invoice"]["amount"] == "0.30"
    assert rows["TA-130"]["values"]["purchase_order"]["unit"] == "EA"
    assert rows["TA-130"]["sources"]["contract"][0]["page_start"] == 2
    assert rows["TA-130"]["sources"]["contract"][0]["boxes"][0]["page"] == 2
    assert client.post("/workspace/reconcile", json={**mapping, "contract": invoice.doc_id}).status_code == 400
    assert not (bench.settings.data_dir / "cursor_composer_ledger.json").exists()


def test_missing_duplicate_currency_and_reference_checks_remain_explicit(tmp_path):
    bench = Workbench(_settings(tmp_path), embedder=HashEmbedder())
    invoice = add(bench, "one.pdf", "Purchase order: PO-982", [
        ["NX-981", "Seal", "3", "EA", "4.00", "12.00"],
        ["TT-190", "Coupler", "1", "EA", "EUR 11", "11"],
        ["MV-192", "Connector", "2", "EA", "20", "40"],
    ])
    order = add(bench, "two.pdf", "Purchase order: PO-983\nContract: CT-931", [
        ["NX-981", "Seal", "3", "EA", "4.00", "12.00"],
        ["NX-981", "Seal", "2", "EA", "4.00", "8.00"],
        ["TT-190", "Coupler", "1", "EA", "11", "11"],
    ])
    contract = add(bench, "three.pdf", "Contract: CT-931", [
        ["NX-981", "Seal", "3", "EA", "4.00", "12.00"],
        ["TT-190", "Coupler", "1", "EA", "11", "11"],
    ])
    result = reconcile(dict(invoice=invoice, purchase_order=order, contract=contract))
    rows = {row["item"]: row for row in result["rows"]}
    assert [row["status"] for row in rows.values()] == ["ambiguous", "ambiguous", "missing"]
    assert result["references"][0]["status"] == "mismatched"
    assert rows["NX-981"]["sources"]["purchase_order"][0]["filename"] == "two.pdf"
    assert not any(check["field"] == "Unit price" for check in rows["TT-190"]["checks"])
