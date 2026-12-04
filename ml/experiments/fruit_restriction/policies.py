"""Detection policies for PrutasAI single-fruit mode.

Two interchangeable policies share one interface (Strategy pattern):

* UnrestrictedPolicy      - baseline, returns detector output unchanged.
* FruitRestrictedPolicy   - proposed, keeps only classes allowed for the fruit.

The disease-to-fruit mapping mirrors CROP_DISEASE_MATRIX in
app/src/core/config/cropMatrix.ts (thesis Table 3.3.6). It is passed in as data
so adding a fruit or class needs no change to the filtering code.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Protocol, Sequence

# Class order of the training dataset (dataset.yaml of disease_detector_v1).
CLASS_NAMES = (
    "Anthracnose", "Black Spot", "Fruit Rot", "Ring Spot",
    "Scab", "Stem End Rot", "Healthy",
)
_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

DEFAULT_MATRIX: Mapping[str, frozenset] = {
    "mango": frozenset(_ID[n] for n in
                       ("Anthracnose", "Scab", "Fruit Rot", "Stem End Rot", "Healthy")),
    "banana": frozenset(_ID[n] for n in ("Anthracnose", "Fruit Rot", "Healthy")),
    "papaya": frozenset(_ID[n] for n in
                        ("Anthracnose", "Black Spot", "Ring Spot", "Healthy")),
}


class InvalidInputError(ValueError):
    """Raised for an unknown fruit or an unknown class identifier."""


@dataclass(frozen=True)
class Detection:
    cls: int
    conf: float
    box: tuple  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class PolicyResult:
    kept: tuple
    removed: tuple


class DetectionPolicy(Protocol):
    name: str

    def apply(self, detections: Sequence[Detection], fruit: Optional[str]) -> PolicyResult:
        ...


class UnrestrictedPolicy:
    """Baseline: every detection is kept, the fruit is ignored."""
    name = "unrestricted"

    def apply(self, detections, fruit=None):
        return PolicyResult(kept=tuple(detections), removed=())


class FruitRestrictedPolicy:
    """Proposed: keep only detections whose class is allowed for the fruit."""
    name = "fruit_restricted"

    def __init__(self, matrix: Optional[Mapping[str, frozenset]] = None):
        self._matrix = matrix if matrix is not None else DEFAULT_MATRIX

    def apply(self, detections, fruit):
        if fruit not in self._matrix:
            raise InvalidInputError(f"unknown fruit: {fruit!r}")
        allowed = self._matrix[fruit]
        kept, removed = [], []
        for d in detections:
            if not 0 <= d.cls < len(CLASS_NAMES):
                raise InvalidInputError(f"unknown class id: {d.cls!r}")
            (kept if d.cls in allowed else removed).append(d)
        return PolicyResult(kept=tuple(kept), removed=tuple(removed))


_REGISTRY = {
    UnrestrictedPolicy.name: UnrestrictedPolicy,
    FruitRestrictedPolicy.name: FruitRestrictedPolicy,
}


def create_policy(name: str, matrix: Optional[Mapping[str, frozenset]] = None):
    """Factory: build a policy by name."""
    if name not in _REGISTRY:
        raise InvalidInputError(f"unknown policy: {name!r}")
    if name == FruitRestrictedPolicy.name:
        return FruitRestrictedPolicy(matrix)
    return _REGISTRY[name]()
