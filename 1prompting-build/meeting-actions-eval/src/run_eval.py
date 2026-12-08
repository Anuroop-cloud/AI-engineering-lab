import argparse
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "meeting_notes.json"
PROMPTS_DIR = BASE_DIR / "prompts"
OUTPUTS_PATH = BASE_DIR / "results" / "outputs.json"
PROMPT_NAMES = ["prompt_v1", "prompt_v2", "prompt_v3"]


def load_dataset() -> list[dict]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def load_prompts() -> dict[str, str]:
    return {
        name: (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")
        for name in PROMPT_NAMES
    }


def render_prompt(template: str, notes: str) -> str:
    return template.replace("{{MEETING_NOTES}}", notes)


def call_llm(prompt: str) -> list[dict]:
    """Replace this stub with an API call (e.g. OpenAI, Anthropic, Gemini) to automate runs."""
    raise NotImplementedError("Connect an LLM API here or fill results/outputs.json manually.")


def init_outputs_template(dataset: list[dict]) -> None:
    template = {
        prompt_name: {case["id"]: [] for case in dataset}
        for prompt_name in PROMPT_NAMES
    }
    OUTPUTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUTS_PATH.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote empty outputs template to {OUTPUTS_PATH}")


def print_rendered_prompts(dataset: list[dict], prompts: dict[str, str], prompt_filter: str | None) -> None:
    selected = [prompt_filter] if prompt_filter else PROMPT_NAMES
    for prompt_name in selected:
        for case in dataset:
            print(f"=== {prompt_name} | {case['id']} ===")
            print(render_prompt(prompts[prompt_name], case["notes"]))
            print()


def run_api_eval(dataset: list[dict], prompts: dict[str, str]) -> None:
    results = {prompt_name: {} for prompt_name in PROMPT_NAMES}
    for prompt_name in PROMPT_NAMES:
        for case in dataset:
            rendered = render_prompt(prompts[prompt_name], case["notes"])
            results[prompt_name][case["id"]] = call_llm(rendered)
    OUTPUTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved model outputs to {OUTPUTS_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or prepare meeting action item evaluations.")
    parser.add_argument("--init", action="store_true", help="Create empty results/outputs.json template.")
    parser.add_argument("--print", dest="print_prompts", action="store_true", help="Print rendered prompts for manual runs.")
    parser.add_argument("--prompt", choices=PROMPT_NAMES, help="Filter printed prompts to a single version.")
    args = parser.parse_args()

    dataset = load_dataset()
    prompts = load_prompts()

    if args.init:
        init_outputs_template(dataset)
    elif args.print_prompts:
        print_rendered_prompts(dataset, prompts, args.prompt)
    else:
        run_api_eval(dataset, prompts)


if __name__ == "__main__":
    main()
