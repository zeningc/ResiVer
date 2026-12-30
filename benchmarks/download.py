"""Download environments and trajectories (about 1.5 GB)."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import urllib.request

from .paths import DATA, TAU1, TAU2, TAU2_RELEASE, TRAJECTORIES

DATASET = "AgentSuite/tau2-bench-trajectories"
HUB = "https://huggingface.co"
GITHUB = "https://github.com/sierra-research"
RELEASE = "v0.2.0"


def git(*args: str, cwd=None) -> bytes:
    return subprocess.run(["git", *args], cwd=cwd, check=True, stdout=subprocess.PIPE).stdout


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for target in (TAU1, TAU2):
        if not target.exists():
            git("clone", "--depth", "1", f"{GITHUB}/{target.name}.git", str(target))
    if not TAU2_RELEASE.exists():
        # The trajectories were recorded with this release of the environments.
        git("fetch", "--depth", "1", "origin", "tag", RELEASE, cwd=TAU2)
        archive = git("archive", RELEASE, "src", "data/tau2/domains", "pyproject.toml", cwd=TAU2)
        with tarfile.open(fileobj=io.BytesIO(archive)) as files:
            files.extractall(TAU2_RELEASE, filter="data")

    TRAJECTORIES.mkdir(exist_ok=True)
    with urllib.request.urlopen(f"{HUB}/api/datasets/{DATASET}") as response:
        names = [item["rfilename"] for item in json.load(response)["siblings"]]
    for name in sorted(name for name in names if name.endswith(".jsonl")):
        target = TRAJECTORIES / name
        if not target.exists():
            print(name, flush=True)
            partial = target.with_suffix(".part")
            urllib.request.urlretrieve(f"{HUB}/datasets/{DATASET}/resolve/main/{name}", partial)
            partial.rename(target)
