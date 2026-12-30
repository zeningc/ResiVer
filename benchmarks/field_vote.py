"""BASTION-FieldVote: position-wise consistency voting over changed state fields.

Follows the consistency voting of BASTION. A sequence position becomes a state field and a token
becomes the value written to it, where leaving the field unchanged is a value too. The feasible
outcomes are the deltas reached by a run. Replayed trajectories carry no token probabilities, so all
votes count equally.
"""

from __future__ import annotations

import numpy as np

from resiver.consensus import delta_signature
from resiver.state import LENGTH

from .episodes import Outcomes

FIELD_VOTE = "BASTION-FieldVote"
SMOOTHING = 1e-3


def field_codes(outcomes: Outcomes) -> list[np.ndarray]:
    """Per task an agent-by-field matrix of value codes, where 0 means unchanged."""
    codes = []
    for row in outcomes.episodes:
        deltas = [
            {path: change for path, change in e.delta.items() if path[-1] != LENGTH} for e in row
        ]
        fields = sorted({path for delta in deltas for path in delta}, key=repr)
        matrix = np.zeros((len(row), len(fields)), dtype=int)
        for column, path in enumerate(fields):
            seen: dict[str, int] = {}
            for agent, delta in enumerate(deltas):
                if path in delta:
                    value = delta_signature({path: delta[path]})
                    matrix[agent, column] = seen.setdefault(value, len(seen) + 1)
        codes.append(matrix)
    return codes


def support(codes: np.ndarray, candidate: int, voters: np.ndarray) -> float:
    """Sum of log-marginals of a candidate over the fields that the candidate or a voter changed."""
    touched = (codes[candidate] != 0) | (codes[voters] != 0).any(axis=0)
    if not touched.any():
        return 0.0
    marginals = (codes[voters][:, touched] == codes[candidate, touched]).mean(axis=0)
    return float(np.log(marginals + SMOOTHING).sum())


def elect(codes: np.ndarray, agent: int, others: np.ndarray) -> int:
    """Agent whose delta has the largest support. Ties favour the verified agent."""
    voters = np.append(others, agent)
    scores = [
        support(codes, candidate, voters) + 1e-9 * (candidate == agent) for candidate in voters
    ]
    return int(voters[int(np.argmax(scores))])
