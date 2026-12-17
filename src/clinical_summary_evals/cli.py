import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv

from clinical_summary_evals.calibration import (
    DEFAULT_LABELS_DIR,
    calibrate,
    labeling_session,
    load_labels,
    render_calibration,
)
from clinical_summary_evals.config import (
    DEFAULT_MODELS_FILE,
    ModelConfig,
    estimate_judge_cost,
    estimate_max_cost,
    load_judge_config,
    load_model_configs,
)
from clinical_summary_evals.dataset import DEFAULT_DATASET, Note, load_notes
from clinical_summary_evals.judge import JudgeSpec, judge_run, pending_judgements
from clinical_summary_evals.judge_check import (
    DEFAULT_PLANTED,
    check_cases,
    load_planted,
    render_check,
    run_check,
)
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


def _provider(c: ModelConfig) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        model=c.id,
        base_url=c.base_url or OPENROUTER_BASE_URL,
        api_key_env=c.api_key_env or "OPENROUTER_API_KEY",
    )


def real_models(configs: list[ModelConfig]) -> list[ModelSpec]:
    return [ModelSpec(_provider(c), c.price) for c in configs]


def _guard(estimate: float, args, key_envs: set[str]) -> int | None:
    """Print the estimate; return an exit code if the run must not go ahead."""
    print(f"Upper-bound cost: ${estimate:.4f} (limit ${args.max_cost:.2f})")
    if args.dry_run:
        return 0
    if estimate > args.max_cost:
        print("Estimate exceeds --max-cost; not running.")
        return 2
    missing = key_envs - set(os.environ)
    if missing:
        print(f"Missing environment variables: {', '.join(sorted(missing))}")
        return 2
    return None


def _judge(args) -> int:
    path = args.run_dir / "results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    notes = load_notes(args.dataset)
    config = load_judge_config(args.models)
    pending = pending_judgements(data, config.id, args.model, args.overwrite)
    by_id = {n.id: n for n in notes}
    print(f"{len(pending)} summaries to judge with {config.id}.")
    estimate = estimate_judge_cost(config, [(by_id[r["note_id"]], r["summary"]) for r in pending])
    stop = _guard(estimate, args, {config.api_key_env or "OPENROUTER_API_KEY"})
    if stop is not None:
        return stop
    spec = JudgeSpec(_provider(config), config.price)
    judge_run(data, notes, spec, models=args.model, overwrite=args.overwrite)
    data = rescore(data, notes)
    write_run_dict(data, args.run_dir)
    print(render_markdown(data))
    return 0


def _labels_path(args, data: dict) -> Path:
    return args.labels or DEFAULT_LABELS_DIR / f"{data['run_id']}.jsonl"


def _label(args) -> int:
    data = json.loads((args.run_dir / "results.json").read_text(encoding="utf-8"))
    labeling_session(data, load_notes(args.dataset), _labels_path(args, data), labeler=args.labeler)
    return 0


def _calibrate(args) -> int:
    data = json.loads((args.run_dir / "results.json").read_text(encoding="utf-8"))
    result = calibrate(data, load_labels(_labels_path(args, data)))
    (args.run_dir / "calibration.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    report = render_calibration(result)
    (args.run_dir / "calibration.md").write_text(report, encoding="utf-8")
    print(report)
    if result["compared"] == 0:
        print("No summaries have both a hand label and a judge verdict yet.")
        return 1
    return 0


def _judge_check(args) -> int:
    notes = load_notes(args.dataset)
    config = load_judge_config(args.models)
    cases = check_cases(notes, load_planted(args.planted))
    by_id = {n.id: n for n in notes}
    print(f"{len(cases)} cases to judge with {config.id}.")
    estimate = estimate_judge_cost(config, [(by_id[c["note_id"]], c["summary"]) for c in cases])
    stop = _guard(estimate, args, {config.api_key_env or "OPENROUTER_API_KEY"})
    if stop is not None:
        return stop
    result = run_check(JudgeSpec(_provider(config), config.price), notes, cases)
    out = args.results_dir / (args.run_id or "judge-check")
    out.mkdir(parents=True, exist_ok=True)
    (out / "judge_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "judge_check.md").write_text(render_check(result), encoding="utf-8")
    print(render_check(result))
    print(f"Wrote {out}")
    return 0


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
        "--max-cost", type=float, default=2.0, help="refuse runs estimated above this (USD)"
    )
    run.add_argument("--dry-run", action="store_true", help="print the cost estimate and stop")
    run.add_argument("--fake", action="store_true", help="offline fake models (no API calls)")

    rs = sub.add_parser("rescore", help="recompute scores for a saved run (no API calls)")
    rs.add_argument("run_dir", type=Path)
    rs.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)

    jd = sub.add_parser("judge", help="add LLM-judge scores to a saved run")
    jd.add_argument("run_dir", type=Path)
    jd.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    jd.add_argument("--models", type=Path, default=DEFAULT_MODELS_FILE)
    jd.add_argument("--model", action="append", help="only judge this model's summaries")
    jd.add_argument("--overwrite", action="store_true", help="judge again even if already done")
    jd.add_argument("--max-cost", type=float, default=2.0)
    jd.add_argument("--dry-run", action="store_true")

    jc = sub.add_parser("judge-check", help="test the judge on planted-error summaries")
    jc.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    jc.add_argument("--planted", type=Path, default=DEFAULT_PLANTED)
    jc.add_argument("--models", type=Path, default=DEFAULT_MODELS_FILE)
    jc.add_argument("--results-dir", type=Path, default=Path("results"))
    jc.add_argument("--run-id")
    jc.add_argument("--max-cost", type=float, default=2.0)
    jc.add_argument("--dry-run", action="store_true")

    lb = sub.add_parser("label", help="hand-label summaries of a saved run (blind, resumable)")
    lb.add_argument("run_dir", type=Path)
    lb.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    lb.add_argument("--labels", type=Path, help="default: labels/<run_id>.jsonl")
    lb.add_argument("--labeler", help="optional name stored with each label")

    cb = sub.add_parser("calibrate", help="compare judge verdicts with hand labels")
    cb.add_argument("run_dir", type=Path)
    cb.add_argument("--labels", type=Path, help="default: labels/<run_id>.jsonl")

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "run":
        return _run(args, parser)
    if args.command == "label":
        return _label(args)
    if args.command == "calibrate":
        return _calibrate(args)
    if args.command == "judge":
        return _judge(args)
    if args.command == "judge-check":
        return _judge_check(args)
    if args.command == "rescore":
        path = args.run_dir / "results.json"
        data = rescore(json.loads(path.read_text(encoding="utf-8")), load_notes(args.dataset))
        write_run_dict(data, args.run_dir)
        print(render_markdown(data))
        print(f"Rescored {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
