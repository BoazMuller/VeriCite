"""Bootstrap confidence intervals (plan §5 item 11, §6.1, §6.3; Appendix B).

* ``bootstrap_ci``: resample citations with replacement (default 1,000 times), recompute the
  metric, take the 2.5th and 97.5th percentiles.
* ``clusters=`` (e.g. the cited article of each citation) switches to a **cluster bootstrap**:
  whole articles are resampled, which is the conservative variant because citations to the
  same article are correlated.
* ``paired_bootstrap``: the same resampled indices are used for two systems evaluated on the
  same citations, and the CI is for the difference (e.g. single call vs N = 10 votes in E4).

A metric is any function of per-citation sequences, called as ``metric(*data)``. Each element
of ``data`` is indexed per resample (NumPy arrays by fancy indexing, other sequences by list
comprehension), so ragged inputs such as retrieved-id lists work. Resamples where the metric is
NaN (e.g. no NOT_ACCURATE citation drawn) are dropped and counted in ``n_nan``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Sequence
from dataclasses import asdict, dataclass

import numpy as np

Metric = Callable[..., float]


@dataclass(frozen=True)
class BootstrapCI:
    estimate: float
    lo: float
    hi: float
    n_resamples: int
    n_nan: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PairedBootstrap:
    estimate_a: float
    estimate_b: float
    diff: float  # a - b on the full data
    lo: float
    hi: float
    share_diff_positive: float  # share of resamples with a - b > 0
    n_resamples: int
    n_nan: int = 0

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0

    def as_dict(self) -> dict:
        return asdict(self) | {"excludes_zero": self.excludes_zero}


def _take(seq, idx: np.ndarray):
    if isinstance(seq, np.ndarray):
        return seq[idx]
    return [seq[i] for i in idx]


def _length(data: Sequence[Sequence]) -> int:
    lengths = {len(d) for d in data}
    if len(lengths) != 1:
        raise ValueError("all data sequences must have the same length")
    return lengths.pop()


def resample_indices(
    n: int,
    n_resamples: int,
    rng: np.random.Generator,
    clusters: Sequence[Hashable] | None = None,
) -> Iterator[np.ndarray]:
    """Index arrays for each bootstrap resample (plain, or by whole clusters)."""
    if clusters is None:
        for _ in range(n_resamples):
            yield rng.integers(0, n, size=n)
        return
    if len(clusters) != n:
        raise ValueError("clusters must have one entry per citation")
    keys = list(dict.fromkeys(clusters))
    pos = {k: i for i, k in enumerate(keys)}
    members: list[list[int]] = [[] for _ in keys]
    for i, c in enumerate(clusters):
        members[pos[c]].append(i)
    members_arr = [np.asarray(m, dtype=int) for m in members]
    for _ in range(n_resamples):
        picks = rng.integers(0, len(keys), size=len(keys))
        yield np.concatenate([members_arr[p] for p in picks])


def _percentiles(values: list[float], alpha: float) -> tuple[float, float, int]:
    arr = np.asarray(values, dtype=float)
    n_nan = int(np.isnan(arr).sum())
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), n_nan
    lo, hi = np.percentile(arr, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), n_nan


def bootstrap_ci(
    metric: Metric,
    *data: Sequence,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: Sequence[Hashable] | None = None,
) -> BootstrapCI:
    """Percentile bootstrap CI for ``metric(*data)``; cluster bootstrap if ``clusters`` given."""
    n = _length(data)
    rng = np.random.default_rng(seed)
    stats = [
        metric(*(_take(d, idx) for d in data))
        for idx in resample_indices(n, n_resamples, rng, clusters)
    ]
    lo, hi, n_nan = _percentiles(stats, alpha)
    return BootstrapCI(float(metric(*data)), lo, hi, n_resamples, n_nan)


def paired_bootstrap(
    metric: Metric,
    data_a: Sequence[Sequence],
    data_b: Sequence[Sequence],
    *,
    metric_b: Metric | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: Sequence[Hashable] | None = None,
) -> PairedBootstrap:
    """CI for metric(A) - metric_b(B), resampling the same citations for both systems.

    ``data_a`` and ``data_b`` are tuples of per-citation sequences over the same citations in
    the same order, e.g. ``(conf_single, correct_single)`` and ``(vote_share, correct_vote)``.
    """
    metric_b = metric_b or metric
    n = _length([*data_a, *data_b])
    rng = np.random.default_rng(seed)
    diffs = []
    for idx in resample_indices(n, n_resamples, rng, clusters):
        a = metric(*(_take(d, idx) for d in data_a))
        b = metric_b(*(_take(d, idx) for d in data_b))
        diffs.append(a - b)
    lo, hi, n_nan = _percentiles(diffs, alpha)
    est_a, est_b = float(metric(*data_a)), float(metric_b(*data_b))
    valid = np.asarray(diffs, dtype=float)
    valid = valid[~np.isnan(valid)]
    share_pos = float((valid > 0).mean()) if valid.size else float("nan")
    return PairedBootstrap(est_a, est_b, est_a - est_b, lo, hi, share_pos, n_resamples, n_nan)
