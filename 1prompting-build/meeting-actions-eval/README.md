# Meeting Action Item Extraction Eval

Simple prompt evaluation harness for extracting action items (`task`, `owner`, `deadline`) from meeting notes across three prompt versions.

## Structure

```text
meeting-actions-eval/
├── prompts/
│   ├── prompt_v1.txt        # Minimal baseline prompt
│   ├── prompt_v2.txt        # Explicit rules + JSON schema
│   └── prompt_v3.txt        # Strict rules + few-shot examples
├── dataset/
│   └── meeting_notes.json   # 10 ground-truth test cases (TC01-TC10)
├── results/
│   ├── outputs.json         # Model outputs (30 total: 10 cases x 3 prompts)
│   └── evaluation.json      # Computed precision, recall, F1, and field accuracy
├── src/
│   ├── run_eval.py          # Renders prompts / runner stub for API calls
│   └── score_eval.py        # Strict exact-match scorer
└── README.md
```

## Usage

1. **Generate prompts for manual runs** (or implement `call_llm` in `src/run_eval.py`):
   ```bash
   python src/run_eval.py --print --prompt prompt_v1
   ```
   Paste the model JSON outputs into `results/outputs.json` under each prompt and test ID.

2. **Score the outputs**:
   ```bash
   python src/score_eval.py
   ```
   Writes measured metrics to `results/evaluation.json`.

## Scoring & Normalization

- **Strict item matching**: An extracted item counts as a True Positive only when `task`, `owner`, and `deadline` all match an expected item after normalization.
- **Normalization**: Strings are lowercased with whitespace trimmed/collapsed; `null`, `""`, `"none"`, and `"null"` are treated as `null`.
- **Field-level accuracy**: Tracked separately per field (`task`, `owner`, `deadline`) alongside overall `TP`, `FP`, `FN`, `precision`, `recall`, and `f1`.
