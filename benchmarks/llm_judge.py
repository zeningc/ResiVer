"""An open-weight language model as read-back judge.

The model sees the call, the affected records and the observed changes, and answers whether the
changes are exactly those the call should make. The score is the probability of a negative first
token.

Needs ``llama-cpp-python`` and ``qwen2.5-3b-instruct-q4_k_m.gguf`` in the data directory.
"""

from __future__ import annotations

import json
import random
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from resiver import Fault, Trace

from .environments import leaves
from .injection import CLEAN, Corpus, is_corrupted
from .paths import DATA, save_table

MODEL = DATA / "qwen2.5-3b-instruct-q4_k_m.gguf"
DOMAINS = ("telecom", "retail", "airline")
CASES, NATURAL_CASES = 16, 12

PROMPT = """<|im_start|>system
You audit database writes made by tools.<|im_end|>
<|im_start|>user
Tool call: {tool}({args})
The tool reported success.

Records before the call:
{records}

Field changes observed after the call:
{changes}

Are the observed changes exactly the changes this call should make: complete, correct in every \
value, and with no unrelated change? Answer YES or NO.<|im_end|>
<|im_start|>assistant
"""


def shorten(value: Any, limit: int) -> str:
    text = json.dumps(value, separators=(",", ":"))
    return text if len(text) <= limit else text[:limit] + "..."


def render(trace: Trace, changes: list) -> str:
    """Prompt with the parts of the state that matter for the call."""
    mentioned = {str(value) for value in leaves(trace.args)}
    records = []
    for (collection, name), record in trace.pre.items():
        if collection == "products":
            variants = record["variants"].items()
            records += [
                f"catalogue {key}: {shorten(v, 260)}" for key, v in variants if key in mentioned
            ]
        elif collection == "flights":
            dates = {date: value for date, value in record["dates"].items() if date in mentioned}
            records.append(f"flight {name}: {shorten(dates, 300)}")
        elif name in mentioned or collection in ("users", "plans", "bills"):
            limit = 800 if name in mentioned else 300
            records.append(f"{collection} {name}: {shorten(record, limit)}")
    lines = [
        f"- {'.'.join(map(str, p))}: {json.dumps(a)} -> {json.dumps(b)}" for p, a, b in changes[:30]
    ]
    return PROMPT.format(
        tool=trace.tool,
        args=shorten(trace.args, 600),
        records="\n".join(records[:8])[:1700],
        changes="\n".join(lines)[:1500] or "- (no field changed)",
    )


def sample_cases(domain: str) -> list[tuple[str, str, str, str]]:
    corpus, rng = Corpus.load(domain), random.Random(5)
    tools = corpus.by_tool()
    traces = [trace for trace in corpus.traces if trace.tool in tools]
    rng.shuffle(traces)
    natural = [trace for trace in traces if is_corrupted(trace)][:NATURAL_CASES]
    traces = [trace for trace in traces if not is_corrupted(trace)]
    cases = [(trace, CLEAN, trace.changes) for trace in traces[:CASES]]
    faults, injected = list(Fault), 0
    for trace in traces[CASES:]:
        if injected == CASES:
            break
        fault = faults[injected % len(faults)]
        changes = corpus.injector.inject(trace, fault, rng)
        if changes is not None:
            cases.append((trace, str(fault), changes))
            injected += 1
    cases += [(trace, "natural", trace.changes) for trace in natural]
    return [(domain, trace.tool, kind, render(trace, changes)) for trace, kind, changes in cases]


def main() -> None:
    import llama_cpp

    if not MODEL.exists():
        raise SystemExit(f"{MODEL} is missing")
    model = llama_cpp.Llama(str(MODEL), n_ctx=2048, n_batch=512, verbose=False)
    answers = {
        answer: [
            model.tokenize(text.encode(), add_bos=False)[0] for text in (answer, answer.title())
        ]
        for answer in ("YES", "NO")
    }
    rows = []
    for domain in DOMAINS:
        for *case, prompt in sample_cases(domain):
            model.reset()
            model.eval(model.tokenize(prompt.encode(), add_bos=False, special=True))
            pointer = llama_cpp.llama_get_logits(model._ctx.ctx)
            logits = np.ctypeslib.as_array(pointer, shape=(model.n_vocab(),))
            mass = {name: np.exp(logits[ids] - logits.max()).sum() for name, ids in answers.items()}
            rows.append((*case, mass["NO"] / (mass["NO"] + mass["YES"])))
        print(domain, flush=True)
    table = pd.DataFrame(rows, columns=["domain", "tool", "fault", "probability_faulty"])
    save_table("llm_judge", table)
    injected = table[table.fault != "natural"]
    print("AUROC", roc_auc_score(injected.fault != CLEAN, injected.probability_faulty))
