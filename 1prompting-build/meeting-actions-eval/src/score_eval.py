"""Score extracted action items against ground truth using strict matching.

Normalization rules:
- Strip leading/trailing whitespace, collapse internal whitespace, and lowercase strings.
- Treat None, "", "none", and "null" as None.
"""

from collections import Counter
import json
from pathlib import Path
import re

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "meeting_notes.json"
OUTPUTS_PATH = BASE_DIR / "results" / "outputs.json"
EVAL_PATH = BASE_DIR / "results" / "evaluation.json"
FIELDS = ("task", "owner", "deadline")


def normalize_value(value: object) -> str | None:
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value).strip()).lower()
    if text in {"", "none", "null"}:
        return None
    return text


def normalize_item(item: dict) -> tuple[str | None, str | None, str | None]:
    return tuple(normalize_value(item.get(field)) for field in FIELDS)


def score_prompt(dataset: list[dict], predictions_by_id: dict[str, list[dict]]) -> dict:
    tp = fp = fn = 0
    field_hits = {field: 0 for field in FIELDS}
    total_expected = 0

    for case in dataset:
        expected_items = [normalize_item(item) for item in case["expected"]]
        predicted_items = [normalize_item(item) for item in predictions_by_id.get(case["id"], [])]

        exp_counts = Counter(expected_items)
        pred_counts = Counter(predicted_items)

        case_tp = sum((exp_counts & pred_counts).values())
        tp += case_tp
        fp += sum(pred_counts.values()) - case_tp
        fn += sum(exp_counts.values()) - case_tp

        total_expected += len(expected_items)
        for idx, field in enumerate(FIELDS):
            exp_field = Counter(item[idx] for item in expected_items)
            pred_field = Counter(item[idx] for item in predicted_items)
            field_hits[field] += sum((exp_field & pred_field).values())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    field_accuracy = {
        field: round(field_hits[field] / total_expected, 4) if total_expected else 0.0
        for field in FIELDS
    }

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "field_accuracy": field_accuracy,
    }


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    outputs = json.loads(OUTPUTS_PATH.read_text(encoding="utf-8"))

    evaluation = {
        "evaluation": "meeting_actions_v1",
        "results": {
            prompt_name: score_prompt(dataset, preds)
            for prompt_name, preds in outputs.items()
        },
    }

    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")

    for prompt_name, metrics in evaluation["results"].items():
        print(
            f"{prompt_name}: TP={metrics['TP']} FP={metrics['FP']} FN={metrics['FN']} "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f}"
        )


if __name__ == "__main__":
    main()
