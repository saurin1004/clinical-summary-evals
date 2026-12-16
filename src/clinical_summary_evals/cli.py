import argparse
import re
from pathlib import Path

from clinical_summary_evals.dataset import DEFAULT_DATASET, Note, load_notes
from clinical_summary_evals.providers import CompletionRequest, FakeProvider, Price
from clinical_summary_evals.runner import (
    ModelSpec,
    render_markdown,
    run_eval,
    run_to_dict,
    write_results,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clinical-summary-evals")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="summarize every note with every model and score it")
    run.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    run.add_argument("--results-dir", type=Path, default=Path("results"))
    run.add_argument("--run-id")
    run.add_argument(
        "--fake", action="store_true", help="use offline fake models (no API calls, no cost)"
    )

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "run":
        notes = load_notes(args.dataset)
        if not args.fake:
            parser.error("no real providers are configured yet; use --fake")
        result = run_eval(fake_models(notes), notes, run_id=args.run_id)
        out = write_results(result, args.results_dir)
        print(render_markdown(run_to_dict(result)))
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
