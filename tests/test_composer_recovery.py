import json

import httpx
import pytest

from diw.cursor_composer import CursorComposerLLM
from diw.generation import GenerationError


class Cursor:
    def __init__(self):
        self.agent = {"id": "agent", "env": {"id": "env"}, "repos": [], "status": "IDLE"}
        self.environment = {
            "id": "env", "repos": [], "versionId": "reviewed", "owner": "personal",
            "environmentJson": '{"disableAllMcpServers": true}',
        }
        self.post_status = 200
        self.run_status = "FINISHED"
        self.posts = []

    def __call__(self, request):
        path = request.url.path
        if path.endswith("/agents/agent"):
            return httpx.Response(200, json=self.agent)
        if path.endswith("/environments/env"):
            return httpx.Response(200, json=self.environment)
        if request.method == "POST":
            self.posts.append(json.loads(request.content))
            return httpx.Response(self.post_status, json={"run": {"id": "run-1"}})
        if path.endswith("/runs"):
            return httpx.Response(200, json={"runs": []})
        assert path.endswith("/runs/run-1")
        return httpx.Response(200, json={"id": "run-1", "status": self.run_status,
                                         "result": "30 Nm [c001]", "durationMs": 900})


def adapter(tmp_path, cursor, max_runs=1):
    return CursorComposerLLM(
        api_key="unit_test_cursor_key", agent_id="agent", environment_id="env",
        mcp_reviewed="reviewed", inheritance_reviewed=True, max_runs=max_runs,
        ledger_path=tmp_path / "ledger.json", timeout=0.025,
        transport=httpx.MockTransport(cursor),
    )


def ask(client, text="What torque does the table specify?"):
    return client.complete([{"role": "user", "content": text}])


@pytest.mark.parametrize("field", ["agent-repos", "environment-repos", "version", "explicit-mcp"])
def test_rejects_missing_or_contradictory_preflight_metadata(tmp_path, field):
    cursor = Cursor()
    if field == "agent-repos":
        del cursor.agent["repos"]
    elif field == "environment-repos":
        del cursor.environment["repos"]
    elif field == "version":
        cursor.environment["versionId"] = "changed"
    else:
        cursor.environment["environmentJson"] = {"disableAllMcpServers": False}
    with pytest.raises(GenerationError):
        ask(adapter(tmp_path, cursor))
    assert not cursor.posts


def test_ambiguous_post_persists_intent_and_blocks_second_post(tmp_path):
    cursor = Cursor()
    cursor.post_status = 500
    with pytest.raises(GenerationError, match="submission is uncertain"):
        ask(adapter(tmp_path, cursor))
    entry = json.loads((tmp_path / "ledger.json").read_text())[0]
    assert entry["status"] == "pending"
    assert entry["submission_id"] in cursor.posts[0]["prompt"]["text"]
    with pytest.raises(GenerationError, match="unconfirmed submission"):
        ask(adapter(tmp_path, cursor), "What material is it made of?")
    assert len(cursor.posts) == 1


def test_known_run_can_be_recovered_at_cap_and_persists_source_mapping(tmp_path):
    cursor = Cursor()
    cursor.run_status = "RUNNING"
    with pytest.raises(GenerationError, match="timed out"):
        ask(adapter(tmp_path, cursor))
    cursor.run_status = "FINISHED"
    client = adapter(tmp_path, cursor)
    assert ask(client) == "30 Nm [c001]"
    receipt = client.record_sources([{"cite_id": "c001", "page_start": 2}],
                                   answer="30 Nm [c001]", document="spec.pdf", question="Torque?", warnings=[])
    assert receipt["run_id"] == "run-1"
    assert receipt["duration_ms"] == 900
    assert receipt["reported_model"] is None
    assert json.loads((tmp_path / "ledger.json").read_text())[0]["citations"][0]["page_start"] == 2
    assert len(cursor.posts) == 1


def test_unrelated_request_cannot_receive_recovered_answer(tmp_path):
    cursor = Cursor()
    cursor.run_status = "RUNNING"
    with pytest.raises(GenerationError, match="timed out"):
        ask(adapter(tmp_path, cursor))
    cursor.run_status = "FINISHED"
    with pytest.raises(GenerationError, match="earlier Composer run"):
        ask(adapter(tmp_path, cursor), "What material is it made of?")
    assert len(cursor.posts) == 1


def test_terminal_failure_consumes_slot_and_clears_active_run(tmp_path):
    cursor = Cursor()
    cursor.run_status = "EXPIRED"
    with pytest.raises(GenerationError, match="expired"):
        ask(adapter(tmp_path, cursor))
    assert json.loads((tmp_path / "ledger.json").read_text())[0]["status"] == "failed"
    with pytest.raises(GenerationError, match="exhausted"):
        ask(adapter(tmp_path, cursor))
    assert len(cursor.posts) == 1


@pytest.mark.parametrize("secret", ["unit_test_cursor_key", "grok_" + "x" * 32])
def test_outbound_payload_guard_refuses_keys(tmp_path, secret):
    cursor = Cursor()
    with pytest.raises(GenerationError, match="credential check") as exc:
        ask(adapter(tmp_path, cursor), secret)
    assert secret not in str(exc.value)
    assert not cursor.posts


def test_earlier_request_can_collect_answer_after_unrelated_reconciliation(tmp_path):
    cursor = Cursor()
    cursor.run_status = "RUNNING"
    with pytest.raises(GenerationError):
        ask(adapter(tmp_path, cursor))
    cursor.run_status = "FINISHED"
    with pytest.raises(GenerationError, match="earlier Composer run"):
        ask(adapter(tmp_path, cursor), "A different question")
    assert ask(adapter(tmp_path, cursor)) == "30 Nm [c001]"
    assert len(cursor.posts) == 1


def test_two_adapters_sharing_ledger_cannot_overspend_one_slot(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    cursor = Cursor()
    barrier = Barrier(2)

    def submit(question):
        barrier.wait(timeout=2)
        try:
            return ask(adapter(tmp_path, cursor), question)
        except GenerationError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, ["Question one", "Question two"]))
    assert results.count("30 Nm [c001]") == 1
    assert sum("exhausted" in result for result in results) == 1
    assert len(cursor.posts) == 1
