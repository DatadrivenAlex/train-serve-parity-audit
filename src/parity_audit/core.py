"""Tiny feature parity auditor for tabular Python pipelines."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Mismatch:
    row: int
    feature: str
    train_value: float | None
    serve_value: float | None
    reason: str

@dataclass(frozen=True)
class Audit:
    checked: int
    mismatches: tuple[Mismatch, ...]
    @property
    def passed(self) -> bool:
        return not self.mismatches


def audit(train_rows: Sequence[Mapping[str, float | None]],
          serve_rows: Sequence[Mapping[str, float | None]], *,
          abs_tol: float = 1e-9, rel_tol: float = 1e-7) -> Audit:
    """Compare row-aligned feature dictionaries; missing keys differ from null values."""
    if len(train_rows) != len(serve_rows):
        raise ValueError("training and serving row counts differ")
    if abs_tol < 0 or rel_tol < 0:
        raise ValueError("tolerances must be non-negative")
    out: list[Mismatch] = []
    for i, (train, serve) in enumerate(zip(train_rows, serve_rows)):
        for key in sorted(set(train) | set(serve)):
            if key not in train or key not in serve:
                out.append(Mismatch(i, key, train.get(key), serve.get(key), "missing_feature")); continue
            a, b = train[key], serve[key]
            if a is None or b is None:
                if a is not b: out.append(Mismatch(i, key, a, b, "null_mismatch"))
                continue
            if not math.isfinite(a) or not math.isfinite(b):
                if a != b: out.append(Mismatch(i, key, a, b, "non_finite_mismatch"))
                continue
            if not math.isclose(a, b, abs_tol=abs_tol, rel_tol=rel_tol):
                out.append(Mismatch(i, key, a, b, "value_mismatch"))
    return Audit(len(train_rows), tuple(out))
