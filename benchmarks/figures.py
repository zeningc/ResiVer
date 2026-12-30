"""Figures from the tables in ``results/``. No other input is needed."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from .field_vote import FIELD_VOTE
from .injection import CLEAN
from .paths import FIGURES, load_table

OURS = "ResiVer"
BLUE, ORANGE, GREEN, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
GREY, DARK = "#8c8c8c", "#222222"
DOMAINS = {"retail": (BLUE, "o"), "airline": (ORANGE, "s"), "telecom": (GREEN, "^")}
MARKERS = {"mec": "white", "mew": 0.7}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8a8a8a",
        "axes.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "axes.labelcolor": DARK,
        "text.color": DARK,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def save(figure, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png")
    plt.close(figure)


def label_panels(axes, x: float) -> None:
    for axis, letter in zip(axes, "abc"):
        axis.set_title(f"({letter})", loc="left", fontsize=9, fontweight="bold", x=x)


def overview() -> None:
    figure, axis = plt.subplots(figsize=(7.5, 3.9))
    axis.set_xlim(-1, 149)
    axis.set_ylim(0, 78)
    axis.axis("off")

    def box(x, y, width, height, text="", fill="white", edge="#9a9a9a", size=7.2, **font):
        style = "round,pad=0,rounding_size=1.4"
        axis.add_patch(
            FancyBboxPatch((x, y), width, height, boxstyle=style, fc=fill, ec=edge, lw=0.9)
        )
        middle = (x + width / 2, y + height / 2)
        axis.text(*middle, text, ha="center", va="center", fontsize=size, linespacing=1.3, **font)

    def arrow(start, end, color="#666666"):
        shape = {"arrowstyle": "-|>", "mutation_scale": 8, "lw": 1.1, "shrinkA": 0, "shrinkB": 0}
        axis.add_patch(FancyArrowPatch(start, end, color=color, **shape))

    def write(x, y, text, size, **font):
        axis.text(x, y, text, fontsize=size, va="center", **font)

    strong = {"fill": BLUE, "edge": BLUE, "fontweight": "bold", "color": "white"}
    write(0, 75, "Observed episode", 8.4, fontweight="bold")
    box(0, 60, 15, 9, "User")
    box(24, 60, 18, 9, "Agent")
    arrow((15.6, 66.5), (23.4, 66.5))
    arrow((23.4, 62.5), (15.6, 62.5))
    box(24, 42, 18, 9, "Tool")
    arrow((30, 59.4), (30, 51.6))
    arrow((36, 51.6), (36, 59.4), "#008a17")
    write(28.7, 55.5, "call $c_t$", 7, ha="right")
    write(37.3, 55.5, '"success"', 7, color="#008a17")
    box(0, 24, 17, 9, "State $S_{t-1}$", "#f3f3f3")
    box(25, 24, 17, 9, "State $S_t$", "#f3f3f3")
    arrow((17.6, 28.5), (24.4, 28.5))
    arrow((33, 41.4), (33, 33.6))
    box(5, 5, 32, 9, r"Observed delta $\Delta^{obs}$", size=7.3, **strong)
    arrow((21, 23.4), (21, 14.6))

    write(54, 75, r"Reference delta $\Delta^{ref}$", 8.4, fontweight="bold")
    box(54, 43, 46, 28, "", "#eef5fd", "#a9cdf5")
    write(56, 67.3, "A  Contract (per call)", 6.9, fontweight="bold", color="#0f4a96")
    box(56, 55.5, 42, 8, "Past traces → effect-program search", size=6.3)
    box(56, 45, 42, 7.5, "Contract executed on $(c_t, S_{t-1})$", size=6.3)
    arrow((77, 55), (77, 53))
    box(54, 2, 46, 28, "", "#fef3ec", "#f9c4a6")
    write(56, 26.3, "B  Replicas (per episode)", 6.9, fontweight="bold", color="#a8430f")
    box(56, 14.5, 42, 8, "$K$ shadow agents on forked state", size=6.3)
    box(56, 4, 42, 7.5, "Label-free reliability-weighted vote", size=6.3)
    arrow((77, 14), (77, 12))

    write(110, 75, "Residual and action", 8.4, fontweight="bold")
    residual = "Typed residual\n" + r"$\rho=\Delta^{obs}\ominus\Delta^{ref}$"
    box(110, 52, 37, 14, residual, size=8.2, **strong)
    arrow((100.6, 59), (109.4, 59), "#0f4a96")
    arrow((100.6, 17), (115, 51.4), "#a8430f")
    axis.plot([37.6, 48, 48, 106, 106], [9.5, 9.5, 36.5, 36.5, 54.5], color=BLUE, lw=1.1, ls="--")
    arrow((106, 54.5), (109.4, 54.5), BLUE)
    write(77, 38.6, "observed delta, read back before any claim", 6.7, ha="center", color="#1757ac")
    kinds = {
        "missing": "lost, partial, ignored argument",
        "mismatch": "corrupted value",
        "unexpected": "wrong target, duplicate, collateral",
    }
    for i, (kind, causes) in enumerate(kinds.items()):
        write(119, 43 - 8.6 * i, kind, 7.4, fontweight="bold")
        write(119, 39.7 - 8.6 * i, causes, 5.9, color="#555555")
    arrow((139, 51.4), (139, 46.5))
    box(110, 3, 37, 9.5, "Block claim, diagnose, repair", "#f3f3f3", size=6.4)
    arrow((139, 19.2), (139, 13.1))
    save(figure, "overview")


def prevalence() -> None:
    per_model, totals = (
        load_table("prevalence_by_model"),
        load_table("prevalence").set_index("domain"),
    )
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.32}
    )
    for domain in ("retail", "airline"):
        color, marker = DOMAINS[domain]
        rows = per_model[per_model.domain == domain]
        share = 100 * rows.silent_failures / rows.failures
        style = {"s": 30, "color": color, "marker": marker, "edgecolor": "white", "lw": 0.7}
        left.scatter(100 * rows.success_rate, share, label=domain.capitalize(), zorder=3, **style)
    left.set_xlabel("Task success rate of the agent model (%)")
    left.set_ylabel("Silent share of failures (%)")
    left.set_ylim(0, 105)
    left.grid(True)
    left.legend(loc="upper left", ncol=2, handletextpad=0.2, bbox_to_anchor=(0, 1.14))
    left.set_title("(a)", loc="left", fontsize=9, fontweight="bold", x=-0.12, y=1.02)

    kinds = {"omission": BLUE, "commission": ORANGE, "wrong value": GREEN, "mixed": YELLOW}
    names = []
    for row, domain in enumerate(("retail", "airline")):
        total, start = totals.loc[domain, "silent_failures"], 0.0
        names.append(f"{domain.capitalize()}\n(n={total:.0f})")
        for kind, color in kinds.items():
            share = 100 * totals.loc[domain, kind] / total
            label = kind.capitalize() if row == 0 else None
            right.barh(row, share - 0.6, left=start + 0.3, color=color, height=0.46, label=label)
            ink = "white" if color == BLUE else DARK
            right.text(start + share / 2, row, f"{share:.0f}", ha="center", va="center", color=ink)
            start += share
    right.set_yticks([0, 1], names)
    right.tick_params(left=False)
    right.spines["left"].set_visible(False)
    right.set_xlabel("Share of silent failures (%)")
    right.set_xlim(0, 100)
    right.set_ylim(-0.6, 1.6)
    right.legend(
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(-0.05, 1.2),
        fontsize=7.6,
        handlelength=1,
        columnspacing=1,
    )
    right.set_title("(b)", loc="left", fontsize=9, fontweight="bold", x=-0.28, y=1.02)
    save(figure, "prevalence")


def injection() -> None:
    faults = {
        "lost": "Lost\nwrite",
        "partial": "Partial\nwrite",
        "ignored-argument": "Ignored\nargument",
        "wrong-value": "Corrupted\nvalue",
        "wrong-target": "Wrong\ntarget",
        "duplicate": "Duplicate\nwrite",
        "collateral": "Collateral\nwrite",
        CLEAN: "False\nalarms",
    }
    detectors = [
        "State-changed",
        "Argument echo",
        "Isolation forest",
        "Delta template",
        "TCR-State",
        "Unary invariants",
        OURS,
    ]
    table = load_table("injection")
    sums = table.groupby(["detector", "domain", "fault"])[["flagged", "calls"]].sum()
    rates = (100 * sums.flagged / sums.calls).groupby(["detector", "fault"]).mean()
    blues = ["#f4f9fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
    recall = LinearSegmentedColormap.from_list("recall", blues)
    alarms = LinearSegmentedColormap.from_list("alarms", ["#fff8f4", "#f9b690", "#f47230"])
    figure, axis = plt.subplots(figsize=(7.2, 3.1))
    ticks = []
    for column, fault in enumerate(faults):
        x = column + (0.18 if fault == CLEAN else 0)
        ticks.append(x + 0.5)
        for row, detector in enumerate(detectors):
            rate, y = rates[detector, fault], len(detectors) - 1 - row
            color = alarms(min(rate / 15, 1)) if fault == CLEAN else recall(rate / 100)
            axis.add_patch(Rectangle((x + 0.02, y + 0.03), 0.96, 0.94, fc=color, ec="none"))
            text = "100" if rate >= 99.95 else f"{rate:.1f}"
            ink = "white" if fault != CLEAN and rate > 55 else DARK
            weight = "bold" if detector == OURS else "normal"
            axis.text(
                x + 0.5, y + 0.5, text, ha="center", va="center", color=ink, fontweight=weight
            )
    axis.set_xlim(0, len(faults) + 0.2)
    axis.set_ylim(0, len(detectors))
    axis.set_xticks(ticks, faults.values(), fontsize=7.6)
    axis.set_yticks([len(detectors) - 0.5 - i for i in range(len(detectors))], detectors)
    axis.get_yticklabels()[-1].set_fontweight("bold")
    axis.xaxis.tick_top()
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    save(figure, "injection")


def synthesis() -> None:
    curve, noise = load_table("learning_curve"), load_table("contamination")
    curve = curve[curve.variant == "full"]
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), gridspec_kw={"wspace": 0.42})
    for domain, (color, marker) in DOMAINS.items():
        means = (
            curve[curve.domain == domain].groupby("traces")[["false_alarms", "recall"]].mean() * 100
        )
        style = {"color": color, "marker": marker, "ms": 5, "lw": 1.8, **MARKERS}
        axes[0].plot(means.index, means.false_alarms, label=domain.capitalize(), **style)
        axes[1].plot(means.index, means.recall, **style)
    sizes = np.array(sorted(curve.traces.unique()))
    axes[0].plot(sizes, 100 / (sizes + 1), color=GREY, ls="--", lw=1.2, label="$1/(m+1)$")
    for axis in axes[:2]:
        axis.set_xscale("log")
        axis.set_xticks([3, 10, 40, 160], ["3", "10", "40", "160"])
        axis.minorticks_off()
        axis.set_xlabel("Clean traces per tool, $m$")
    axes[0].set_ylabel("False alarms (%)")
    axes[0].legend(fontsize=7.4, loc="upper right", handlelength=1.6)
    axes[1].set_ylabel("Fault recall (%)")
    axes[1].set_ylim(90, 100.6)
    for tolerance, color, marker in ((0.0, GREY, "v"), (0.1, YELLOW, "D"), (0.3, BLUE, "o")):
        means = 100 * noise[noise.tolerance == tolerance].groupby("faulty_share").recall.mean()
        label = rf"$\eta={tolerance:g}$"
        style = {"color": color, "marker": marker, "ms": 5, "lw": 1.8, "label": label, **MARKERS}
        axes[2].plot(100 * means.index, means, **style)
    axes[2].set_xlabel("Faulty training traces (%)")
    axes[2].set_ylabel("Fault recall (%)")
    axes[2].set_ylim(0, 104)
    axes[2].legend(fontsize=7.6, loc="lower left", handlelength=1.6)
    for axis in axes:
        axis.grid(True)
    label_panels(axes, -0.3)
    save(figure, "synthesis")


def readback() -> None:
    lag, reads = load_table("replication_lag"), load_table("readback")
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.26}
    )
    policies = {
        "immediate": ("Immediate read-back", ORANGE),
        "fixed 10 ms": ("Fixed 10 ms wait", YELLOW),
        "calibrated, alpha=0.01": (r"Calibrated deadline, $\alpha=0.01$", BLUE),
    }
    profiles = list(lag.profile.unique())
    for i, (policy, (label, color)) in enumerate(policies.items()):
        rates = 100 * lag[lag.policy == policy].set_index("profile").false_alarms[profiles]
        position = np.arange(len(profiles)) + (i - 1) * 0.26
        left.bar(position, rates, width=0.24, color=color, label=label)
        for x, rate in zip(position, rates):
            left.text(x, rate + 1, f"{rate:.1f}", ha="center", fontsize=7.2)
    left.set_xticks(range(len(profiles)), profiles)
    left.set_ylabel('False "lost write" alarms (%)')
    left.set_ylim(0, 70)
    left.grid(True, axis="y")
    left.legend(fontsize=7.2, loc="upper left", bbox_to_anchor=(0.36, 1.14))

    markers = {"eager": "o", "primary record": "^", "end of episode": "D", "claim-gated": "*"}
    for row in reads.itertuples():
        size = 130 if row.policy == "claim-gated" else 42
        style = {
            "marker": markers[row.policy],
            "s": size,
            "edgecolor": "white",
            "lw": 0.7,
            "zorder": 4,
        }
        right.scatter(
            row.reads_per_episode, row.unverified_messages, color=DOMAINS[row.domain][0], **style
        )
    handles = [
        Line2D(
            [], [], ls="", marker=marker, color="#666666", ms=10 if marker == "*" else 6, label=name
        )
        for name, marker in markers.items()
    ]
    handles += [
        Line2D([], [], ls="", marker="s", color=DOMAINS[domain][0], ms=6, label=domain.capitalize())
        for domain in ("retail", "airline")
    ]
    right.legend(handles=handles, fontsize=7.4, loc="center right", bbox_to_anchor=(1.03, 0.52))
    right.set_xlabel("Verification reads per episode")
    right.set_ylabel("Unverified messages sent")
    right.set_xlim(1.45, 2.42)
    right.set_ylim(-0.22, 2.15)
    right.grid(True)
    label_panels((left, right), -0.13)
    save(figure, "readback")


def detection() -> None:
    table = load_table("detection")
    series = {
        OURS: (BLUE, "o"),
        "Dawid-Skene posterior": (VIOLET, "P"),
        "Delta majority": (ORANGE, "s"),
        FIELD_VOTE: (YELLOW, "D"),
        "Message agreement": (GREEN, "^"),
    }
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, gridspec_kw={"wspace": 0.08})
    for axis, domain in zip(axes, ("retail", "airline")):
        rows = table[table.domain == domain]
        for name, (color, marker) in series.items():
            line, own = rows[rows.detector == name], name == OURS
            size, width = (5.5, 2.2) if own else (4.6, 1.6)
            style = {"color": color, "marker": marker, "ms": size, "lw": width, **MARKERS}
            axis.plot(line.replicas, line.auroc, label=name, zorder=4 if own else 3, **style)
        reference = rows[rows.detector == "TF-IDF transcript"].auroc.iloc[0]
        axis.axhline(reference, color=GREY, ls="--", lw=1.2)
        text = "TF-IDF transcript classifier (supervised)"
        axis.text(
            7.05, reference + 0.008, text, ha="right", va="bottom", fontsize=7.2, color="#555555"
        )
        axis.set_title(domain.capitalize(), fontsize=9, loc="left", fontweight="bold")
        axis.set_xlabel("Shadow replicas, $K$")
        axis.set_xticks(sorted(rows.replicas[rows.replicas > 0].unique()))
        axis.grid(True)
    axes[0].set_ylabel("AUROC, silent failures")
    axes[0].set_ylim(0.5, 1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        fontsize=7.2,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.97),
        handlelength=1.6,
        columnspacing=1.1,
    )
    save(figure, "detection")


def reliability() -> None:
    table = load_table("reliability")
    limits = {"retail": (0, 0.95), "airline": (0.1, 0.8)}
    figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.75), gridspec_kw={"wspace": 0.3})
    for axis, (domain, span) in zip(axes, limits.items()):
        color, marker = DOMAINS[domain]
        rows: pd.DataFrame = table[table.domain == domain]
        axis.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--", zorder=1)
        style = {
            "s": 30,
            "color": color,
            "marker": marker,
            "edgecolor": "white",
            "lw": 0.7,
            "zorder": 3,
        }
        axis.scatter(rows.accuracy, rows.estimated, **style)
        correlation = rows.accuracy.corr(rows.estimated)
        title = f"{domain.capitalize()}  (Pearson $r$ = {correlation:.3f})"
        axis.set_title(title, fontsize=8.8, loc="left", fontweight="bold")
        axis.set_xlabel("True task success rate")
        axis.set_ylabel(r"Label-free reliability $\hat r_m$")
        axis.set_xlim(*span)
        axis.set_ylim(*span)
        axis.grid(True)
    save(figure, "reliability")


def main() -> None:
    for draw in (overview, prevalence, injection, synthesis, readback, detection, reliability):
        draw()
        print(draw.__name__)
