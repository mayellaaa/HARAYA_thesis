# HARAYA 2.0

Rule-guided contextual classification using multilingual BERT.

HARAYA 2.0 keeps **mBERT as the contextual language-understanding component**. A **rule-based legal scoring engine** then checks whether the conversation satisfies the operational elements of each gender-based online harassment category mapped to the Safe Spaces Act (RA 11313) and its IRR.

The system does **not** ask “does this message contain a threatening word?” It asks whether the **entire conversation** supplies the legal indicators required for a category.

This is a research prototype, not a legal finding. Indicator weights in `backend/data/legal_rules.json` are drafts and should be finalized with a legal expert.

## Workflow

User input (text or screenshot) → preprocessing / Taglish, slang, emoji, and Gay Lingo normalization → mBERT context analysis → legal indicator detection → weighted legal scoring → prediction, confidence, and legal explanation.

## Setup

### Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy ..\.env.example ..\.env
uvicorn app.main:app --reload --port 8000
```

Check `http://localhost:8000/health`. The first mBERT download (`google-bert/bert-base-multilingual-cased`) can take several minutes. Set `HARAYA_REQUIRE_MBERT=true` if the API must refuse to start without the encoder.

Optional: point `HARAYA_CLASSIFIER_ID` at a HARAYA 1.0 fine-tuned checkpoint. That classifier is **contextual evidence only**; it does not make the legal decision.

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### Image-to-text

Set `GEMINI_API_KEY` in `.env`. Screenshots are transcribed only; they are not classified by Gemini.

### Indicator annotation and evaluation

HARAYA's primary research workflow is to annotate indicators in context and evaluate the indicator detector, rather than treating a direct category label as the training target. Use `backend/data/indicator_dataset_template.jsonl`; each line is one complete conversation in JSON Lines format. Keep each message's speaker and order.

Annotate each indicator as `1` (present in context), `0` (absent with enough context to judge), or `null` (unclear). Annotations are conversation-level. The evaluator ignores `null`, missing indicators, and conversations not marked `adjudicated`. `electronic_communication` is excluded because the application sets it from the input channel, not from conversation evidence. `evidence` can map indicator IDs to supporting message IDs and notes. Use pseudonymous conversation IDs and source groups; do not put names, handles, phone numbers, or other identifying details in the file.

Example record:

```json
{"conversation_id":"chat-001","messages":[{"speaker":"User A","text":"Please stop messaging me."},{"speaker":"User B","text":"I will keep contacting you."}],"annotations":{"continued_after_refusal":1,"repeated_communication":0,"intimidation":0},"evidence":{"continued_after_refusal":["m1","m2"]},"review_status":"adjudicated","source_group":"source-001"}
```

From the `backend` directory, evaluate the current rule/structure/cue detector:

```powershell
.\.venv\Scripts\python.exe -m app.evaluate_indicators --dataset .\data\your_annotations.jsonl --output .\evaluation\indicators.json
```

By default this evaluates structural and text-cue signals without loading the mBERT encoder. To include mBERT similarity (and download/load its model if needed), add `--with-mbert`. The report includes precision, recall, F1, accuracy, and confusion counts per indicator plus micro/macro summaries. This command evaluates only; it does not train a model or change app predictions. The existing detector still uses its current fixed patterns, thresholds, and scoring rules.

Have reviewers use a written annotation guide, keep evidence for positive/unclear labels, and adjudicate disagreements. Split evaluation data by source or related-conversation group when comparing future versions; near-duplicates across sets inflate results. Keep a final held-out set untouched during rule tuning. These metrics measure agreement with the annotations, not legal validity.

### Optional direct-category classifier baseline

The separate `backend/app/train.py` command remains a single-label conversation classifier. It requires `conversation_id`, conversation text, and a `final_label` from `legal_rules.json`; it does not learn from indicator columns. This can be used as a research baseline, but it is not the indicator-first workflow above.

```powershell
.\.venv\Scripts\python.exe -m app.train --dataset .\csv\your_dataset.csv --output-dir .\models\haraya-classifier
```

The repository includes a converter for the source CSV:

```powershell
.\.venv\Scripts\python.exe -m app.prepare_classifier_dataset --input .\csv\HARAYA_Gender_Harassment_Clean_250_Dataset.csv --output .\csv\HARAYA_Gender_Harassment_Classifier_250.csv
```

This creates a 250-row direct-category baseline dataset by mapping source labels to `legal_rules.json` categories. The generated data is marked for expert review and should not be treated as a validated legal dataset.

### Tests

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest
```

## Architecture map

| Stage | Code |
| --- | --- |
| Text / image input | `frontend/src/App.tsx`, `backend/app/vision.py` |
| Preprocessing and normalization | `backend/app/preprocess.py`, `backend/data/lexicons.json` |
| mBERT context | `backend/app/mbert.py` |
| Legal indicator detection | `backend/app/indicators.py` |
| Rule-based legal scoring engine | `backend/app/scoring.py`, `backend/data/legal_rules.json` |
| Explainable output | `POST /analyze`, frontend detection panel |

## Design notes

- Analysis is **conversation-level**, so repeated contact after refusal can support Cyberstalking even when no single message is decisive.
- mBERT embeddings are compared to legal-indicator definitions (contextual similarity), in addition to conversation structure and cue evidence.
- Output includes prediction, confidence, checked legal indicators, rule score, and a short legal explanation.
