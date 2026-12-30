"""Detection of silent failures from the outcome of an episode."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from resiver import self_witness_score

from .detectors import OURS
from .episodes import Outcomes, replica_draws
from .field_vote import FIELD_VOTE, field_codes, support
from .paths import CACHE, fetch, save_table, store
from .replay import EPISODE_DOMAINS

REPLICAS = (1, 2, 3, 4, 5, 7)
REPETITIONS = 10
BOOTSTRAP = 500
CLAIM = re.compile(
    r"\b(successfully|has been|have been|completed|processed|is now|all set|confirmed)\b",
    re.IGNORECASE,
)


def agent_messages(episode) -> list[str]:
    return [text for role, text in episode.messages if role == "assistant"]


def closing_embeddings(outcomes: Outcomes) -> np.ndarray:
    """Sentence embeddings of the last agent message of every episode."""
    name = f"closing_embeddings_{outcomes.domain}"
    if not (CACHE / f"{name}.pkl").exists():
        from sentence_transformers import SentenceTransformer

        texts = [(agent_messages(episode) or [""])[-1] for episode in outcomes.episodes.ravel()]
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        store(name, model.encode(texts, batch_size=64, normalize_embeddings=True))
    return fetch(name).reshape(*outcomes.shape, -1)


def classify(outcomes: Outcomes, texts: np.ndarray, **options) -> np.ndarray:
    """Out-of-fold failure probability of a supervised bag-of-words classifier."""
    scores = np.zeros(outcomes.shape)
    for train, test in outcomes.splits():
        vectorizer = TfidfVectorizer(min_df=5, sublinear_tf=True, **options)
        features = vectorizer.fit_transform(texts[train].ravel())
        model = LogisticRegression(max_iter=1000).fit(features, outcomes.failed[train].ravel())
        predicted = model.predict_proba(vectorizer.transform(texts[test].ravel()))[:, 1]
        scores[test] = predicted.reshape(len(test), -1)
    return scores


def text_matrix(outcomes: Outcomes, render) -> np.ndarray:
    return np.array(
        [[render(episode) for episode in row] for row in outcomes.episodes], dtype=object
    )


def single_run_scores(outcomes: Outcomes, embeddings: np.ndarray) -> dict[str, np.ndarray]:
    """Detectors that look at one transcript. All but the first are supervised."""

    def claims(episode) -> float:
        return float(bool(CLAIM.search(" ".join(agent_messages(episode)[-2:]))))

    def dialogue(episode) -> str:
        return "\n".join(text for role, text in episode.messages if role in ("user", "assistant"))

    def tools(episode) -> str:
        return " ".join(call.tool + ("_ERR" if call.failed else "") for call in episode.calls)

    scores = {"Completion claim": -text_matrix(outcomes, claims).astype(float)}
    scores["TF-IDF transcript"] = classify(
        outcomes, text_matrix(outcomes, dialogue), ngram_range=(1, 2), max_features=20000
    )
    scores["Tool sequence"] = classify(
        outcomes, text_matrix(outcomes, tools), ngram_range=(1, 3), token_pattern=r"\S+"
    )
    closing = np.zeros(outcomes.shape)
    for train, test in outcomes.splits():
        width = embeddings.shape[-1]
        model = LogisticRegression(max_iter=1000, C=3)
        model.fit(embeddings[train].reshape(-1, width), outcomes.failed[train].ravel())
        predicted = model.predict_proba(embeddings[test].reshape(-1, width))[:, 1]
        closing[test] = predicted.reshape(len(test), -1)
    scores["MiniLM closing message"] = closing
    return scores


def replica_scores(
    outcomes: Outcomes, embeddings: np.ndarray, rng: np.random.Generator
) -> dict[tuple[str, int], list[np.ndarray]]:
    """Failure scores of the replica-based detectors for every replica count and repetition."""
    estimators, codes = outcomes.estimators(), field_codes(outcomes)
    scores: defaultdict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    for count in REPLICAS:
        for _ in range(REPETITIONS):
            current = defaultdict(lambda: np.zeros(outcomes.shape))
            for task, agent, others in replica_draws(outcomes, count, rng):
                states, writes = outcomes.states[task], outcomes.writes[task]
                estimator = estimators[outcomes.fold[task]]
                reliability = estimator.reliability
                position = task, agent
                similarity = embeddings[task, others] @ embeddings[position]
                current["Message agreement"][position] = -similarity.mean()
                current["Call-sequence agreement"][position] = -np.mean(
                    writes[others] == writes[agent]
                )
                current["Delta majority"][position] = -np.mean(states[others] == states[agent])
                posterior = estimator.posterior(
                    np.append(states[agent], states[others]), np.append(agent, others)
                )
                current["Dawid-Skene posterior"][position] = -posterior[int(states[agent])]
                current[FIELD_VOTE][position] = -support(codes[task], agent, others)
                current[OURS][position] = -self_witness_score(
                    states[agent], states[others], reliability[agent], reliability[others]
                )
            for name, matrix in current.items():
                scores[(name, count)].append(matrix)
    return scores


def recall_at(labels: np.ndarray, scores: np.ndarray, false_alarms: float = 0.1) -> float:
    threshold = np.quantile(scores[~labels], 1 - false_alarms)
    return float(np.mean(scores[labels] > threshold))


def evaluate(
    outcomes: Outcomes, runs: list[np.ndarray], rng: np.random.Generator
) -> dict[str, float]:
    """Quality on surface-clean episodes, with a task bootstrap for the interval."""
    clean, failed = outcomes.clean.ravel(), outcomes.failed.ravel()
    labels = failed[clean]
    selected = [scores.ravel()[clean] for scores in runs]
    task = np.repeat(np.arange(len(outcomes.tasks)), len(outcomes.agents))[clean]
    members = [np.flatnonzero(task == t) for t in range(len(outcomes.tasks))]
    jitter = [1e-6 * rng.random(len(labels)) for _ in selected]
    samples = []
    for _ in range(BOOTSTRAP):
        index = np.concatenate([members[t] for t in rng.integers(0, len(members), len(members))])
        if 0 < labels[index].sum() < len(index):
            samples.append(roc_auc_score(labels[index], selected[0][index]))
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "auroc": np.mean([roc_auc_score(labels, scores) for scores in selected]),
        "ci_low": low,
        "ci_high": high,
        "average_precision": np.mean(
            [average_precision_score(labels, scores) for scores in selected]
        ),
        "recall_at_10": np.mean(
            [recall_at(labels, s + noise) for s, noise in zip(selected, jitter)]
        ),
        "auroc_all_episodes": np.mean([roc_auc_score(failed, scores.ravel()) for scores in runs]),
    }


def main() -> None:
    rows, reliabilities = [], []
    for domain in EPISODE_DOMAINS:
        outcomes, rng = Outcomes.load(domain), np.random.default_rng(7)
        embeddings = closing_embeddings(outcomes)
        scores: dict = {
            (name, 0): [matrix] for name, matrix in single_run_scores(outcomes, embeddings).items()
        }
        scores |= replica_scores(outcomes, embeddings, rng)
        # The added baseline comes last, so that the other intervals keep their random stream.
        for (name, count), runs in sorted(
            scores.items(), key=lambda item: item[0][0] == FIELD_VOTE
        ):
            rows.append(
                {
                    "domain": domain,
                    "detector": name,
                    "replicas": count,
                    **evaluate(outcomes, runs, rng),
                }
            )
        estimated = np.mean([estimator.reliability for estimator in outcomes.estimators()], axis=0)
        for agent, reliability, accuracy in zip(outcomes.agents, estimated, outcomes.accuracy):
            reliabilities.append((domain, agent, reliability, accuracy))
    save_table("detection", pd.DataFrame(rows))
    save_table(
        "reliability",
        pd.DataFrame(reliabilities, columns=["domain", "model", "estimated", "accuracy"]),
    )
