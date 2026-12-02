import json

import pytest

from app import evaluate_indicators


def _record(conversation_id, annotations, status="adjudicated"):
    return {
        "conversation_id": conversation_id,
        "messages": [
            {"speaker": "User A", "text": "Message one."},
            {"speaker": "User B", "text": "Message two."},
        ],
        "annotations": annotations,
        "review_status": status,
    }


def test_load_annotation_dataset_validates_and_reads_jsonl(tmp_path):
    path = tmp_path / "annotations.jsonl"
    path.write_text(
        json.dumps(_record("chat-1", {"physical_harm": 1})) + "\n",
        encoding="utf-8",
    )

    records = evaluate_indicators.load_annotation_dataset(path)

    assert len(records) == 1
    assert records[0]["annotations"]["physical_harm"] == 1


def test_load_annotation_dataset_rejects_unknown_indicator(tmp_path):
    path = tmp_path / "annotations.jsonl"
    path.write_text(
        json.dumps(_record("chat-1", {"final_category": 1})),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown or non-annotatable"):
        evaluate_indicators.load_annotation_dataset(path)


def test_evaluate_records_ignores_unclear_and_non_adjudicated_labels(monkeypatch):
    records = [
        _record("chat-1", {"physical_harm": 1, "sexual_context": None}),
        _record("chat-2", {"physical_harm": 0}, status="reviewed"),
    ]

    def fake_detector(_processed, _document):
        return {
            "physical_harm": {"present": True},
            "sexual_context": {"present": False},
        }

    monkeypatch.setattr(evaluate_indicators, "detect_indicators", fake_detector)
    report = evaluate_indicators.evaluate_records(records)

    assert report["dataset"]["evaluated_indicator_labels"] == 1
    assert report["dataset"]["unclear_labels"] == 1
    assert report["dataset"]["not_adjudicated_conversations"] == 1
    assert report["per_indicator"]["physical_harm"]["true_positive"] == 1
    assert report["per_indicator"]["sexual_context"]["evaluated"] == 0
