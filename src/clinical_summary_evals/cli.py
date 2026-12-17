import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv

from clinical_summary_evals.config import (
    DEFAULT_MODELS_FILE,
    ModelConfig,
    estimate_max_cost,
    load_model_configs,
)
from clinical_summary_evals.dataset import DEFAULT_DATASET, Note, load_notes
from clinical_summary_evals.openai_compat import OPENROUTER_BASE_URL, OpenAICompatibleProvider
from clinical_summary_evals.providers import CompletionRequest, FakeProvider, Price
from clinical_summary_evals.runner import (
    ModelSpec,
    render_markdown,
    rescore,
    run_eval,
    run_to_dict,
    write_results,
    write_run_dict,
)


def _double_first_dose(text: str) -> str:
    return re.sub(r"(\d+(?:\.\d+)?) mg", lambda m: f"{float(m.group(1)) * 2:g} mg", text, count=1)


def fake_models(notes: list[Note]) -> list[ModelSpec]:
    """Two offline models: one returns the reference summary, one corrupts it.

    The corrupted one doubles the first mg dose and drops the Plan section, so the metrics
    should score it lower on number grounding, plan recall and format.
    """
    references = {n.id: n.reference.text for n in notes}

    def reference(request: CompletionRequest) -> str:
        return references[request.note_id]

    def corrupted(request: CompletionRequest) -> str:
        text = _double_first_dose(references[request.note_id])
        return text.split("\nPlan:")[0]

    price = Price(input_per_mtok=1.0, output_per_mtok=5.0)
    return [
        ModelSpec(FakeProvider(reference, model="fake/reference"), price),
        ModelSpec(FakeProvider(corrupted, model="fake/corrupted"), price),
    ]


def real_models(configs: list[ModelConfig]) -> list[ModelSpec]:
    return [
        ModelSpec(
            OpenAICompatibleProvider(
                model=c.id,
                base_url=c.base_url or OPENROUTER_BASE_URL,
                api_key_env=c.api_key_env or "OPENROUTER_API_KEY",
            ),
            c.price,
        )
        for c in configs
    ]


def _run(args, parser) -> int:
    notes = load_notes(args.dataset)
    if args.limit:
        notes = notes[: args.limit]

    if args.fake:
        models = fake_models(notes)
    else:
        configs = load_model_configs(args.models)
        if args.model:
            unknown = set(args.model) - {c.id for c in configs}
            if unknown:
                parser.error(f"not in {args.models}: {', '.join(sorted(unknown))}")
            configs = [c for c in configs if c.id in args.model]

        estimate = estimate_max_cost(configs, notes)
        total = sum(estimate.values())
        print(f"{len(notes)} notes x {len(configs)} models. Upper-bound cost:")
        for model_id, cost in estimate.items():
            print(f"  {model_id}: ${cost:.4f}")
        print(f"  total: ${total:.4f} (limit ${args.max_cost:.2f})")
        if args.dry_run:
            return 0
        if total > args.max_cost:
            print("Estimate exceeds --max-cost; not running.")
            return 2
        missing = {c.api_key_env or "OPENROUTER_API_KEY" for c in configs} - set(os.environ)
        if missing:
            print(f"Missing environment variables: {', '.join(sorted(missing))}")
            return 2
        models = real_models(configs)

    result = run_eval(models, notes, run_id=args.run_id)
    out = write_results(result, args.results_dir)
    print(render_markdown(run_to_dict(result)))
    print(f"Wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path.cwd() / ".env")
    parser = argparse.ArgumentParser(prog="clinical-summary-evals")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="summarize every note with every model and score it")
    run.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    run.add_argument("--models", type=Path, default=DEFAULT_MODELS_FILE)
    run.add_argument("--model", action="append", help="only run this model id (repeatable)")
    run.add_argument("--limit", type=int, help="only the first N notes")
    run.add_argument("--results-dir", type=Path, default=Path("results"))
    run.add_argument("--run-id")
    run.add_argument(
        "--max-cost", type=float, default=1.0, help="refuse runs estimated above this (USD)"
    )
    run.add_argument("--dry-run", action="store_true", help="print the cost estimate and stop")
    run.add_argument("--fake", action="store_true", help="offline fake models (no API calls)")

    rs = sub.add_parser("rescore", help="recompute scores for a saved run (no API calls)")
    rs.add_argument("run_dir", type=Path)
    rs.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "run":
        return _run(args, parser)
    if args.command == "rescore":
        path = args.run_dir / "results.json"
        data = rescore(json.loads(path.read_text(encoding="utf-8")), load_notes(args.dataset))
        write_run_dict(data, args.run_dir)
        print(render_markdown(data))
        print(f"Rescored {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
