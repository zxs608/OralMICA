import argparse
import logging
from pathlib import Path
from typing import Sequence

import torch

from case_mix import baseline, disparity, review_table, screening
from discrimination import Summary
from fitting import Training, process_group
from protocol import Plan, atomic, plan
from readers import reader_report, readings, reread
from registry import TARGETS, Registry
from transfer import full_comparison, support_sensitivity
from trials import ablations, open_study, search, train_series, variants
from windows import analyse_events, load_events

OPERATIONS = (
    "retrain",
    "draws",
    "audit",
    "screen",
    "fit",
    "fit-series",
    "search",
    "evaluate",
    "shots",
    "stress",
    "fairness",
    "ablation",
    "windows",
    "errors",
    "readers",
    "agreement",
)


def arguments(args: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired oral lesion study")
    parser.add_argument("operation", choices=OPERATIONS)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--auxiliary", type=Path)
    parser.add_argument("--cohort", choices=TARGETS)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parsed = parser.parse_args(args)
    op = parsed.operation
    if op == "draws" and not parsed.seeds:
        parser.error("provide adaptation seeds")
    if op in (
        "retrain",
        "draws",
        "evaluate",
        "shots",
        "stress",
        "fairness",
        "ablation",
    ):
        if not parsed.cohort or not parsed.state:
            parser.error("provide cohort and state")
    if op in ("screen", "errors", "search", "fairness") and parsed.auxiliary is None:
        parser.error("auxiliary table required")
    if parsed.resume and op not in ("fit", "fit-series"):
        parser.error("resume only applies to training")
    if parsed.output.resolve() in {
        p.resolve() for p in (parsed.table, parsed.auxiliary, parsed.state) if p
    }:
        parser.error("output conflicts with input")
    if parsed.output.exists() and not parsed.resume:
        parser.error("choose an unused output")
    return parsed


def analyse(args: argparse.Namespace, cfg: Plan) -> Summary:
    op = args.operation
    path = args.table
    repeats = cfg.published.bootstrap
    seed = cfg.engineering.seed
    if op == "windows":
        return analyse_events(path, repeats, seed)
    if op == "readers":
        return reader_report(readings(path), repeats, seed)
    if op == "agreement":
        return reread(path)
    if op == "errors":
        return review_table(load_events(path), args.auxiliary, seed)
    registry = Registry(path)
    if op == "audit":
        return {"flow": registry.audit(), "baseline": baseline(registry)}
    if op == "screen":
        return screening(args.auxiliary, registry)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if op == "search":
        return search(cfg, registry, args.auxiliary, device)
    if op == "ablation":
        return ablations(cfg, registry, args.state, device, args.cohort)
    study = open_study(cfg, args.state, registry, device)
    if op == "retrain":
        return full_comparison(study, args.cohort)
    if op == "draws":
        return support_sensitivity(study, args.cohort, args.seeds)
    if op == "shots":
        return study.adaptation_curve(args.cohort)
    if op == "stress":
        return study.perturbations(args.cohort)
    sample, report = study.cohort(args.cohort)
    if op == "fairness":
        if sample is None:
            raise ValueError("empty assessment")
        return disparity(
            sample, cfg.published.lower, cfg.published.upper, args.auxiliary
        )
    return report


def main(args: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    opts = arguments(args)
    cfg = plan(opts.overrides)
    if opts.operation in ("fit", "fit-series"):
        registry = Registry(opts.table)
        with process_group() as device:
            if opts.operation == "fit-series":
                train_series(variants(cfg), registry, opts.output, device, opts.resume)
            else:
                training = Training(registry, cfg, device)
                if opts.resume:
                    training.resume(opts.output)
                training.fit(opts.output)
        return
    result = analyse(opts, cfg)
    atomic(opts.output, result)


if __name__ == "__main__":
    main()
