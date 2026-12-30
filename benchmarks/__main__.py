"""Run experiments: ``python -m benchmarks <name> ...``."""

from __future__ import annotations

import argparse
import importlib

EXPERIMENTS = {
    "download": "environments and trajectories",
    "replay": "state changes of all recorded calls and episodes",
    "defect": "natural faults in the benchmark environments",
    "injection": "recall and false alarms on injected faults",
    "learning": "number and quality of training traces",
    "llm_judge": "open-weight model as read-back judge (optional)",
    "lag": "replication lag and calibrated deadlines",
    "readback": "when to read written records again",
    "agent_side": "silent failures from episode outcomes",
    "decisions": "prevalence, fixed-threshold decisions, repair, ablation",
    "figures": "figures from the result tables",
}
DEFAULT = [name for name in EXPERIMENTS if name not in ("download", "llm_judge")]


def main() -> None:
    listing = "\n".join(f"  {name:<12}{text}" for name, text in EXPERIMENTS.items())
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description="Experiments, in the order in which they depend on each other:\n" + listing,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("names", nargs="+", choices=[*EXPERIMENTS, "all"], metavar="name")
    names = parser.parse_args().names
    for name in DEFAULT if "all" in names else names:
        print(f"== {name}: {EXPERIMENTS[name]}", flush=True)
        importlib.import_module(f".{name}", __package__).main()


if __name__ == "__main__":
    main()
