from __future__ import annotations

import argparse
import csv
from pathlib import Path


LABEL_MAP = {
    "blackmail": "Unauthorized Sharing of Personal Information",
    "doxxing": "Unauthorized Sharing of Personal Information",
    "cyberbullying": "Psychological / Emotional Threat",
    "gender_cyberbullying": "Psychological / Emotional Threat",
    "hate_speech": "Psychological / Emotional Threat",
    "intimidation": "Psychological / Emotional Threat",
    "threat": "Physical Threat",
    "misogyny": "Misogynistic Remarks/Comments",
    "sexist": "Sexist Remarks/Comments",
    "homophobic": "Homophobic Remarks/Comments",
    "transphobic": "Transphobic Remarks/Comments",
    "sexual_harassment": "Unwanted Sexual Remarks/Comments",
    "unwanted_contact": "Incessant Messaging",
    "stalking": "Cyberstalking",
    "informal": "Non-Harassment",
    "negative": "Non-Harassment",
    "positive": "Non-Harassment",
}


def prepare(input_path: Path, output_path: Path) -> int:
    with input_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if "Original Text" not in (reader.fieldnames or []):
            raise ValueError("CSV is missing the 'Original Text' column.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(
                destination,
                fieldnames=[
                    "conversation_id",
                    "conversation",
                    "final_label",
                    "data_origin",
                    "validation_status",
                ],
            )
            writer.writeheader()

            count = 0
            unmapped: set[str] = set()
            for row in reader:
                source_label = (row.get("Original Dataset Label") or "").strip()
                final_label = LABEL_MAP.get(source_label)
                if not final_label:
                    unmapped.add(source_label)
                    continue

                text = (row.get("Original Text") or "").strip()
                record_id = (row.get("Record ID") or "").strip()
                if not text or not record_id:
                    continue

                writer.writerow(
                    {
                        "conversation_id": record_id,
                        "conversation": text,
                        "final_label": final_label,
                        "data_origin": "synthetic-derived, expert-review-required",
                        "validation_status": "pending expert review",
                    }
                )
                count += 1

            if unmapped:
                raise ValueError(f"Unmapped source labels: {', '.join(sorted(unmapped))}")

    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert HARAYA source CSV labels into the direct-category classifier format."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    count = prepare(args.input, args.output)
    print(f"Wrote {count} rows to {args.output}")


if __name__ == "__main__":
    main()
