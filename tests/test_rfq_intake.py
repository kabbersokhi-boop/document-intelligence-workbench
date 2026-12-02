import json

from test_rfq_lines import fixture

EMAIL = (
    "Could you supply 24 pieces of Guide roller VR-140 at 40 mm? "
    "We will also need about 6 sets of Guide roller VR-160 at 60 mm and grade 10.9.\n\n"
    "Please include 15 pieces of Retaining collar, but the dimensions are still pending.\n\n"
    "For the second roller only, please confirm its minimum order quantity.\n\n"
    "For the last line allow 2 kits of Pivot pin. Could you tell us lead time for those?"
)
QUOTES = (
    "Could you supply 24 pieces of Guide roller VR-140 at 40 mm?",
    "We will also need about 6 sets of Guide roller VR-160 at 60 mm and grade 10.9.",
    "Please include 15 pieces of Retaining collar, but the dimensions are still pending.",
    "For the second roller only, please confirm its minimum order quantity.",
    "For the last line allow 2 kits of Pivot pin.",
    "Could you tell us lead time for those?",
)
DRAFT = {"items": [
    {"values": {"product": "Guide roller", "sku": "VR-140", "quantity": "24", "unit": "pieces", "length": "40 mm"},
     "quotes": [QUOTES[0]]},
    {"values": {"product": "Guide roller", "sku": "VR-160", "quantity": "6", "unit": "sets", "length": "60 mm",
                "grade": "10.9", "instructions": "please confirm its minimum order quantity"},
     "quotes": [QUOTES[1], QUOTES[3]]},
    {"values": {"product": "Retaining collar", "quantity": "15", "unit": "pieces", "length": "25 mm"},
     "quotes": [QUOTES[2]], "ambiguous": True},
    {"values": {"product": "Pivot pin", "quantity": "2", "unit": "kits", "instructions": QUOTES[5]},
     "quotes": [QUOTES[4], QUOTES[5]]},
]}


def test_email_authorization_and_one_call_local_review(tmp_path, monkeypatch):
    app, _, llm, (catalogue, _), _ = fixture(tmp_path)
    calls = []

    def complete(messages, **kwargs):
        calls.append(messages)
        assert messages[1]["content"] == EMAIL
        assert "untrusted" in messages[0]["content"]
        assert catalogue.filename not in json.dumps(messages)
        assert kwargs["json_mode"]
        return json.dumps(DRAFT)

    monkeypatch.setattr(llm, "complete", complete)
    draft_url = "/workspace/rfq/extract-email"
    assert app.post(draft_url, json={"enquiry_text": EMAIL}).status_code == 403
    assert app.post(draft_url, json={"enquiry_text": EMAIL, "authorized_to_share": True,
                                   "catalogue_ids": [catalogue.doc_id]}).status_code == 422
    assert not calls
    resp = app.post(draft_url, json={"enquiry_text": EMAIL, "authorized_to_share": True})
    assert resp.status_code == 200, resp.text
    draft = resp.json()
    items = draft["items"]
    assert len(items) == 4 and len(calls) == 1
    assert [item["values"]["quantity"] for item in items] == ["24", "about 6", "15", "2"]
    assert [item["values"].get("length") for item in items] == ["40 mm", "60 mm", None, None]
    assert items[1]["flags"] and items[2]["flags"]
    assert items[1]["quotes"] == [QUOTES[1], QUOTES[3]]
    assert items[2]["quotes"] == [QUOTES[2]]

    rows = [{key: item[key] for key in ("values", "quotes")} for item in items]
    rows[2]["values"]["length"] = "25 mm"
    removed = rows.pop()
    assert removed["values"]["product"] == "Pivot pin"
    rows.append({"values": {"product": "Pivot pin", "quantity": "2", "unit": "kits"}, "quotes": [QUOTES[4]]})
    payload = {"review_mode": "multi", "catalogue_ids": [catalogue.doc_id],
               "enquiry_text": EMAIL, "reviewed_items": rows}
    assert app.post("/workspace/rfq", json=payload).status_code == 422
    assert app.post("/workspace/rfq", json=payload | {"requirements_confirmed": True, "use_composer": True}).status_code == 422
    result = app.post("/workspace/rfq", json=payload | {"requirements_confirmed": True})
    assert result.status_code == 200, result.text
    reviewed = result.json()
    assert len(calls) == 1 and not reviewed["receipt"]
    assert reviewed["summary"]["total"] == 4 and reviewed["summary"]["confirmed"] >= 2
    length = next(row for row in reviewed["items"][2]["requirements"] if row["field"] == "length")
    assert length["value"] == "25 mm" and length["reviewer_supplied"] and length["customer_quote"] is None
    assert reviewed["items"][2]["customer_quote"] == QUOTES[2]
    assert app.get(f"/workspace/rfq/{reviewed['id']}").json() == reviewed


def test_email_warns_about_omissions_and_rejects_invented_quotes(tmp_path, monkeypatch):
    app, _, llm, (catalogue, _), _ = fixture(tmp_path)
    monkeypatch.setattr(llm, "complete", lambda *args, **kwargs: json.dumps({"items": [
        DRAFT["items"][0], {"values": {"product": "Unknown fastener"}, "quotes": ["An invented quote."]},
    ]}))
    draft = app.post("/workspace/rfq/extract-email", json={"enquiry_text": EMAIL, "authorized_to_share": True}).json()
    assert len(draft["items"]) == 1
    assert any("omitted item" in warning for warning in draft["warnings"])
    assert any("about 6 sets" in warning and "15 pieces" in warning for warning in draft["warnings"])

    payload = {"review_mode": "multi", "catalogue_ids": [catalogue.doc_id], "enquiry_text": EMAIL,
               "requirements_confirmed": True, "reviewed_items": [{"values": {"product": "Guide roller"},
                                                                 "quotes": ["An invented quote."]}]}
    result = app.post("/workspace/rfq", json=payload)
    assert result.status_code == 422 and "not in the original email" in result.json()["detail"]
    assert app.post("/workspace/rfq", json=payload | {"reviewed_items": payload["reviewed_items"] * 11}).status_code == 422
    assert app.post("/workspace/rfq", json=payload | {"catalogue_ids": [catalogue.doc_id] * 5}).status_code == 422


def test_extraction_never_returns_truncated_results_at_item_limit(tmp_path, monkeypatch):
    app, _, llm, _, _ = fixture(tmp_path)
    calls = []

    def complete(*args, **kwargs):
        calls.append(1)
        return json.dumps({"items": DRAFT["items"] * 3})

    monkeypatch.setattr(llm, "complete", complete)
    reply = app.post("/workspace/rfq/extract-email", json={"enquiry_text": EMAIL, "authorized_to_share": True})
    assert reply.status_code == 422 and "10 items" in reply.json()["detail"]
    assert calls == [1]
