"""Plan and run experiments, check and plot their results, and rerun the calibration search."""

import argparse
import json
import os
from pathlib import Path


def main():
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ.setdefault(name, "1")
    parser = argparse.ArgumentParser(prog="ot_latent_model", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List the declared studies")

    for name, text in [
        ("plan", "Show the selected cases and budgets; creates nothing"),
        ("run", "Fit and score cases"),
    ]:
        command = commands.add_parser(name, help=text)
        command.add_argument("--study", required=True, help="Study name under experiments/, or a settings JSON file")
        command.add_argument("--panel", help="Restrict to one named panel of the study")
        modes = command.add_mutually_exclusive_group()
        modes.add_argument("--full", action="store_true", help="Every declared case of the study or panel")
        modes.add_argument("--pilot", action="store_true", help="The declared pilot subset at normal budgets (default)")
        modes.add_argument("--smoke", action="store_true", help="One case, two FSM updates: a plumbing check only")
        modes.add_argument("--case-id", nargs="+", help="Explicit case IDs")
    command.add_argument("--output", type=Path, help="Run folder; repeat the same command to resume it")
    command.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    command.add_argument("--workers", type=int, default=1, help="Cases processed in parallel")
    command.add_argument(
        "--train", action="store_true", help="Train new global maps instead of using the supplied ones"
    )
    command.add_argument("--examples", action="store_true", help="Also save geometry displays for curve studies")

    command = commands.add_parser("calibrate", help="Rerun a family's development search for ridge and MMLS settings")
    command.add_argument("--study", required=True)
    command.add_argument("--plan", action="store_true", help="Show the cohort and candidates; creates nothing")
    command.add_argument("--output", type=Path)
    command.add_argument("--device", choices=["cpu", "cuda"])
    command.add_argument("--workers", type=int, default=1, help="Concurrent FSM trials")
    command.add_argument("--cpu-workers", type=int, default=1, help="Concurrent MMLS trials")

    command = commands.add_parser("check", help="Verify a completed run's artifacts and tables")
    command.add_argument("--run", dest="run_path", required=True, type=Path)

    command = commands.add_parser("plot", help="Quick-look plots of a run's tables")
    command.add_argument("--run", dest="run_path", required=True, type=Path)
    command.add_argument("--panel")
    command.add_argument("--metric", help="Plot this metric instead of the primary one")
    command.add_argument("--examples", action="store_true", help="Also render saved examples")
    args = parser.parse_args()

    from .io import ROOT, read_json, resolve

    if args.command == "list":
        for path in sorted((ROOT / "experiments").rglob("settings.json")):
            print(path.parent.relative_to(ROOT / "experiments"))
        return
    if args.command == "calibrate":
        from .calibration import calibrate, calibration_plan

        if args.plan:
            definition = calibration_plan(args.study)
            result = {key: value for key, value in definition.items() if key != "trials"}
        else:
            if args.output is None:
                parser.error("calibrate requires --output; use --plan for a read-only plan")
            result = calibrate(
                args.study, args.output, device=args.device, workers=args.workers, cpu_workers=args.cpu_workers
            )
    elif args.command in {"plan", "run"}:
        from .workflow import load_settings, plan, run

        settings = load_settings(args.study)
        pilot = args.pilot or (not args.full and not args.smoke and not args.case_id)
        selection = dict(panel=args.panel, pilot=pilot, smoke=args.smoke, case_ids=args.case_id)
        if args.command == "plan":
            result = plan(settings, **selection)
        else:
            if args.examples:
                settings["illustration"] = True
            result = run(
                settings, output=args.output, device=args.device, workers=args.workers, train=args.train, **selection
            )
    else:
        folder = resolve(args.run_path)
        if args.command == "check":
            from .results import check_results

            result = check_results(folder)
        else:
            from .plotting import plot_results

            manifest = read_json(folder / "manifest.json")
            files = plot_results(
                folder,
                title=manifest["settings"]["study"] + " (" + manifest["scope"] + ")",
                settings=manifest["settings"],
                panel=args.panel or manifest.get("panel"),
                metric=args.metric,
                examples=args.examples,
            )
            result = dict(files=files)
    print(json.dumps(result, indent=2))
    if args.command == "calibrate" and not args.plan and result["state"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
