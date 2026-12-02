from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from . import mbert
from .indicators import detect_indicators
from .preprocess import conversation_document, preprocess_messages
from .scoring import load_rules

NON_ANNOTATABLE_INDICATORS = {"electronic_communication"}
REVIEW_STATUSES = {"draft", "reviewed", "adjudicated"}


def _indicator_ids() -> set[str]:
    return set(load_rules()["indicators"]) - NON_ANNOTATABLE_INDICATORS


def load_annotation_dataset(path: Path) -> list[dict[str, Any]]:
    allowed_indicators = _indicator_ids()
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8-sig") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Dataset line {line_number} is not valid JSON.") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Dataset line {line_number} must contain a JSON object.")

            conversation_id = record.get("conversation_id")
            if not isinstance(conversation_id, str) or not conversation_id.strip():
                raise ValueError(
                    f"Dataset line {line_number} needs a non-empty conversation_id."
                )
            if conversation_id in seen_ids:
                raise ValueError(
                    f"Dataset line {line_number} repeats conversation_id "
                    f"{conversation_id!r}."
                )
            seen_ids.add(conversation_id)

            messages = record.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(
                    f"Dataset line {line_number} needs a non-empty messages array."
                )
            for message in messages:
                if (
                    not isinstance(message, dict)
                    or message.get("speaker") not in {"User A", "User B"}
                    or not isinstance(message.get("text"), str)
                    or not message["text"].strip()
                ):
                    raise ValueError(
                        f"Dataset line {line_number} has an invalid message; "
                        "each message needs speaker User A/User B and non-empty text."
                    )

            annotations = record.get("annotations")
            if not isinstance(annotations, dict):
                raise ValueError(
                    f"Dataset line {line_number} needs an annotations object."
                )
            unknown = set(annotations) - allowed_indicators
            if unknown:
                raise ValueError(
                    f"Dataset line {line_number} has unknown or non-annotatable "
                    f"indicators: {', '.join(sorted(unknown))}."
                )
            for indicator, value in annotations.items():
                if value not in (0, 1, None) or isinstance(value, float):
                    raise ValueError(
                        f"Dataset line {line_number} annotation {indicator!r} "
                        "must be 1 (present), 0 (absent), or null (unclear)."
                    )

            status = record.get("review_status")
            if status not in REVIEW_STATUSES:
                raise ValueError(
                    f"Dataset line {line_number} review_status must be one of "
                    f"{', '.join(sorted(REVIEW_STATUSES))}."
                )

            records.append(record)

    if not records:
        raise ValueError("Dataset contains no annotation records.")
    return records


def _metric_counts(tp: int, fp: int, tn: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = tp + fp + tn + fn
    return {
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "support": tp + fn,
        "evaluated": total,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round((tp + tn) / total, 4) if total else 0.0,
    }


def evaluate_records(
    records: list[dict[str, Any]], *, with_mbert: bool = False
) -> dict[str, Any]:
    indicator_ids = sorted(_indicator_ids())
    counts: dict[str, list[int]] = {
        indicator: [0, 0, 0, 0] for indicator in indicator_ids
    }
    adjudicated = [record for record in records if record["review_status"] == "adjudicated"]
    annotated_count = 0

    for record in adjudicated:
        messages = record["messages"]
        processed = preprocess_messages(messages)
        document = conversation_document(processed)
        detected = detect_indicators(processed, document)

        for indicator, gold in record["annotations"].items():
            if gold is None:
                continue
            annotated_count += 1
            expected = bool(gold)
            predicted = bool(detected.get(indicator, {}).get("present"))
            bucket = counts[indicator]
            if expected and predicted:
                bucket[0] += 1
            elif predicted:
                bucket[1] += 1
            elif not expected:
                bucket[2] += 1
            else:
                bucket[3] += 1

    if not adjudicated:
        raise ValueError("Dataset has no adjudicated conversations to evaluate.")
    if not annotated_count:
        raise ValueError("No adjudicated, non-unclear indicator labels were found.")

    per_indicator = {
        indicator: _metric_counts(*counts[indicator])
        for indicator in indicator_ids
    }
    supported = [
        metrics["f1"]
        for metrics in per_indicator.values()
        if metrics["evaluated"] > 0
    ]
    micro_counts = [
        sum(values[index] for values in counts.values())
        for index in range(4)
    ]

    return {
        "dataset": {
            "conversations": len(records),
            "adjudicated_conversations": len(adjudicated),
            "not_adjudicated_conversations": len(records) - len(adjudicated),
            "evaluated_indicator_labels": annotated_count,
            "unclear_labels": sum(
                value is None
                for record in adjudicated
                for value in record["annotations"].values()
            ),
        },
        "detector": {
            "mbert_similarity_enabled": with_mbert,
            "similarity_threshold": 0.42 if with_mbert else None,
        },
        "micro": _metric_counts(*micro_counts),
        "macro_f1": round(sum(supported) / len(supported), 4) if supported else 0.0,
        "per_indicator": per_indicator,
        "note": (
            "This evaluates indicator detection only, not category scoring or legal "
            "classification. Unclear and non-adjudicated annotations are excluded. "
            "The detector's cue and structural rules are not trained by this command."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate HARAYA's indicator detector against adjudicated annotations."
    )
    parser.add_argument("--dataset", type=Path, required=True, help="UTF-8 JSONL annotation file.")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report.")
    parser.add_argument(
        "--with-mbert",
        action="store_true",
        help="Load mBERT and include similarity-based indicators in evaluation.",
    )
    args = parser.parse_args()

    try:
        records = load_annotation_dataset(args.dataset)
        if args.with_mbert and not mbert.load_mbert():
            raise RuntimeError(
                "Could not load mBERT; check model availability and HARAYA_MBERT_ID."
            )
        report = evaluate_records(records, with_mbert=args.with_mbert)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
