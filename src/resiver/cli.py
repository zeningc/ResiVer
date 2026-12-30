"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from . import __version__
from .audit import audit_arguments
from .calibration import estimate_alarms
from .contract import ContractSet
from .residual import summarise
from .schema import StateSchema
from .synthesis import SynthesisConfig, learn_contracts
from .trace import TraceLog


def _table(rows: Sequence[Sequence[object]], header: Sequence[str]) -> str:
    cells = [list(header), *([str(cell) for cell in row] for row in rows)]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in cells
    ]
    return "\n".join([lines[0], "  ".join("-" * width for width in widths), *lines[1:]])


def _config(options: argparse.Namespace) -> SynthesisConfig:
    return SynthesisConfig(
        tolerance=options.tolerance,
        max_samples=options.max_samples,
        min_samples=options.min_samples,
    )


def _learn(options: argparse.Namespace) -> int:
    traces = TraceLog.load(options.traces)
    contracts = learn_contracts(traces, config=_config(options))
    contracts.save(options.output)
    skipped = sorted({trace.tool for trace in traces} - set(contracts.contracts))
    print(f"{len(contracts)} contracts from {len(traces)} calls written to {options.output}")
    if skipped:
        print(f"too few calls: {', '.join(skipped)}")
    return 0


def _show(options: argparse.Namespace) -> int:
    contracts = ContractSet.load(options.contracts)
    missing = [tool for tool in options.tool if tool not in contracts]
    if missing:
        print(f"no contract for: {', '.join(missing)}", file=sys.stderr)
        return 2
    print("\n\n".join(contracts[tool].render() for tool in options.tool or contracts.contracts))
    return 0


def _check(options: argparse.Namespace) -> int:
    contracts = ContractSet.load(options.contracts)
    traces = TraceLog.load(options.traces)
    residuals = [contracts.verify(trace.tool, trace.observe(contracts.schema)) for trace in traces]
    if options.json:
        for number, residual in enumerate(residuals):
            print(
                json.dumps({"call": number, **residual.to_dict()}, ensure_ascii=False, default=str)
            )
    else:
        for number, residual in enumerate(residuals):
            if residual:
                print(f"call {number}  {residual.render()}\n")
        rows = [[tool, *row.values()] for tool, row in sorted(summarise(residuals).items())]
        print(_table(rows, ["tool", "calls", "flagged", "missing", "mismatch", "unexpected"]))
    return 1 if any(residuals) else 0


def _validate(options: argparse.Namespace) -> int:
    estimates = estimate_alarms(
        TraceLog.load(options.traces), config=_config(options), folds=options.folds
    )
    rows = [[e.tool, e.calls, e.alarms, f"{e.rate:.1%}", f"{e.upper_bound:.1%}"] for e in estimates]
    print(_table(rows, ["tool", "calls", "alarms", "rate", "95% bound"]))
    return 0


def _audit(options: argparse.Namespace) -> int:
    traces = TraceLog.load(options.traces)
    schema = traces.schema or StateSchema.infer(trace.pre for trace in traces)
    usages = audit_arguments(traces, schema)
    rows = [
        [
            u.tool,
            u.argument,
            u.persisted,
            u.ignored,
            u.unchanged,
            "never stored" if u.suspicious else "",
        ]
        for u in usages
    ]
    print(_table(rows, ["tool", "argument", "stored", "ignored", "no change", "finding"]))
    return 1 if any(usage.suspicious for usage in usages) else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="resiver", description="Verify the state effects of tool calls."
    )
    parser.add_argument("--version", action="version", version=f"resiver {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    fitting = argparse.ArgumentParser(add_help=False)
    fitting.add_argument(
        "--tolerance", type=float, default=0.1, help="share of unexplained calls per rule"
    )
    fitting.add_argument("--max-samples", type=int, default=400, help="calls used per tool")
    fitting.add_argument("--min-samples", type=int, default=10, help="calls needed per tool")

    learn = commands.add_parser(
        "learn", parents=[fitting], help="learn contracts from recorded calls"
    )
    learn.add_argument("traces")
    learn.add_argument("-o", "--output", default="contracts.json")
    learn.set_defaults(run=_learn)

    show = commands.add_parser("show", help="print contracts")
    show.add_argument("contracts")
    show.add_argument("tool", nargs="*")
    show.set_defaults(run=_show)

    check = commands.add_parser(
        "check", help="verify recorded calls; exit status 1 if any is inconsistent"
    )
    check.add_argument("contracts")
    check.add_argument("traces")
    check.add_argument("--json", action="store_true", help="one JSON object per call")
    check.set_defaults(run=_check)

    validate = commands.add_parser(
        "validate", parents=[fitting], help="cross-validated false-alarm rate"
    )
    validate.add_argument("traces")
    validate.add_argument("--folds", type=int, default=5)
    validate.set_defaults(run=_validate)

    audit = commands.add_parser("audit", help="find arguments that a tool accepts but never stores")
    audit.add_argument("traces")
    audit.set_defaults(run=_audit)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    try:
        return options.run(options)
    except (OSError, ValueError) as error:
        print(f"resiver: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
