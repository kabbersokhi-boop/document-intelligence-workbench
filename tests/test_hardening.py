import numpy as np
import pytest

from diw.generation import GenerationError, limit_text, retry_delay, retryable
from diw.secrets import redact
from diw.store import Workspace
from diw.types import DocumentRecord


def test_redact_strips_keys_and_an_explicit_secret():
    text = redact("token gsk_ABCDEF123456 and Bearer secret-token", ["custom-secret-value"])
    assert "gsk_ABCDEF" not in text
    assert "secret-token" not in text
    hidden = redact("prefix custom-secret-value suffix", ["custom-secret-value"])
    assert "custom-secret-value" not in hidden
    assert "[redacted]" in hidden


def test_question_limit():
    with pytest.raises(GenerationError):
        limit_text("x" * 4001, 4000, "Question")


def test_rate_limit_is_retryable_and_a_missing_model_is_not_only_via_status():
    class Rate(Exception):
        status_code = 429

    assert retryable(Rate())
    assert not retryable(RuntimeError("syntax error in the prompt"))
    assert retry_delay(RuntimeError("Please try again in 3.5s."), 0.4) == 4.0


def test_document_ids_cannot_escape_the_index(tmp_path):
    workspace = Workspace(tmp_path)
    with pytest.raises(ValueError):
        workspace.path_for("../etc")
    with pytest.raises(ValueError):
        workspace.path_for("not-hex")
    record = DocumentRecord(
        doc_id="abc123def456",
        filename="a.pdf",
        sha256="abc",
        classification="other",
        classification_reason="",
        page_count=1,
        warnings=[],
        created_at="2026-11-30T00:00:00+00:00",
        chunks=[],
        embed_model="hash",
    )
    workspace.save(record, np.zeros((0, 1), dtype=np.float32))
    loaded = workspace.load(record.doc_id)
    assert loaded.record.filename == "a.pdf"
    assert not list(workspace.path_for(record.doc_id).glob("*.tmp"))
    assert not list(workspace.path_for(record.doc_id).glob("*.write.npy"))
