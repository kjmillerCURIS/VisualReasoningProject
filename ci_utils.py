#!/usr/bin/env python3
"""
ci_utils.py

Bootstrap confidence intervals for WEIGHTED statistics.

Every table in this project reports a statistic of weighted data: a weighted accuracy, a
weighted correlation, a weighted regression slope. The weights are a property of the
design (which image, which participant, which dataset a question came from), not of the
sample, so they travel with the item and are NOT resampled away.

    THE SCHEME
    Draw the items uniformly with replacement, each keeping its original weight,
    renormalize, and recompute the weighted statistic on the resample.

An item drawn m times contributes exactly as one item of weight m * w, because every
statistic here is a function of weighted first and second moments (the renormalization
is the division by sum-of-weights that each of them already does). So a resample is a
multinomial draw of counts turned into a weight vector, and all R resamples are
evaluated at once as (R x n) arrays. That is an identity, not an approximation: it
agrees with literally duplicating the drawn rows to within 1e-16, and it is what makes
bootstrapping several hundred table cells cheap enough to do on every run.

    USAGE
    data = [(item, weight), ...]        # item is whatever the metric consumes
    lo, hi = bootstrap_ci(data, weighted_mean)                 # item = y
    lo, hi = bootstrap_ci(data, weighted_pearson)              # item = (x, y)

A metric is any callable fn(items, weights) -> float, where `items` is the (n,) or (n, k)
array of items. weighted_mean, weighted_pearson and weighted_slope have vectorized
kernels and run fast; anything else falls back to a Python loop over resamples, which is
correct but ~R times slower.

    WHAT THIS IS NOT VALID FOR
    Rank-based statistics (Spearman, Kendall). Their rank transform has to be recomputed
    on the resampled multiset, which a weight multiplier cannot express -- m copies of an
    item change its rank, not just its weight. Do not pass one.

    CLUSTERS
    groups= resamples clusters instead of individual items, keeping everything that
    shares a label together (several questions on one image, several responses on one
    question). The jackknife becomes leave-one-cluster-out, so BCa still applies.

    METHOD
    BCa by default, as scipy.stats.bootstrap gives by default; the bias-correction and
    acceleration terms are computed exactly as in scipy, with the jackknife done by
    zeroing one item's weight (identical to deleting it, for a weighted statistic).
    BCa falls back to the percentile interval where its correction is undefined.
"""

from statistics import NormalDist

import numpy as np

N_RESAMPLES = 10000
LEVEL       = 0.95
METHOD      = 'bca'
SEED        = 20261111     # fixed, so reruns reproduce every interval exactly


# ── Metrics — all have signature fn(items, weights) -> float ────────────────────

def weighted_mean(items, w):
    """Weighted mean of scalar items. For 0/1 or [0, 1] credit this is an accuracy."""
    items, w = np.asarray(items, float), np.asarray(w, float)
    return float(np.sum(w * items) / np.sum(w))


def weighted_pearson(items, w):
    """Weighted Pearson correlation; items is (n, 2) of (x, y) pairs."""
    items = np.asarray(items, float)
    return float(rowwise('pearson', items, np.asarray(w, float)[None, :])[0])


def weighted_slope(items, w):
    """Slope of weighted OLS y ~ a + b*x; items is (n, 2) of (x, y) pairs."""
    items = np.asarray(items, float)
    return float(rowwise('slope', items, np.asarray(w, float)[None, :])[0])


# the vectorized kernel each metric reduces to
_KIND = {weighted_mean: 'mean', weighted_pearson: 'pearson', weighted_slope: 'slope'}


def rowwise(kind, items, W):
    """`kind` evaluated once per row of the weight matrix W (R x n) -> (R,).

    items is (n,) for 'mean' and (n, 2) for 'pearson' / 'slope'.
    """
    sw = W.sum(1)
    if kind == 'mean':
        return (W * items[None, :]).sum(1) / sw

    x, y = items[:, 0], items[:, 1]
    mx = (W * x).sum(1) / sw
    my = (W * y).sum(1) / sw
    dx = x[None, :] - mx[:, None]
    dy = y[None, :] - my[:, None]
    cov = (W * dx * dy).sum(1) / sw
    vx  = (W * dx * dx).sum(1) / sw
    if kind == 'slope':
        good = vx > 0
        return np.where(good, cov / np.where(good, vx, 1.0), np.nan)
    vy   = (W * dy * dy).sum(1) / sw
    good = (vx > 0) & (vy > 0)
    return np.where(good, cov / np.sqrt(np.where(good, vx * vy, 1.0)), np.nan)


# ── BCa ─────────────────────────────────────────────────────────────────────────

def _bca_percentiles(vals, theta, jack, level):
    """The two percentiles BCa reads off the bootstrap distribution, or None if the
    correction degenerates (no jackknife spread, or theta outside the replicates)."""
    frac = float(np.mean(vals < theta))
    if not 0.0 < frac < 1.0:
        return None
    z0 = NormalDist().inv_cdf(frac)

    d   = jack.mean() - jack                       # theta_bar(.) - theta_(i)
    den = float(np.sum(d ** 2)) ** 1.5
    if den <= 0:
        return None
    a = float(np.sum(d ** 3)) / (6.0 * den)

    out = []
    for p in ((1 - level) / 2, (1 + level) / 2):
        zp  = NormalDist().inv_cdf(p)
        adj = z0 + (z0 + zp) / (1 - a * (z0 + zp))
        out.append(100 * NormalDist().cdf(adj))
    lo, hi = out
    return None if not (0 < lo < hi < 100) else (lo, hi)


# ── The interval ────────────────────────────────────────────────────────────────

def unpack(data):
    """[(item, weight), ...] -> (items array, weights array)."""
    items = np.array([d[0] for d in data], float)
    w     = np.array([d[1] for d in data], float)
    return items, w


def point(data, metric):
    """The statistic itself, on the data as given."""
    items, w = unpack(data)
    return metric(items, w)


def bootstrap_ci(data, metric, groups=None, n_resamples=N_RESAMPLES,
                 confidence_level=LEVEL, method=METHOD, seed=SEED):
    """(lo, hi) for `metric` under uniform resampling of items, weights retained.

    data    [(item, weight), ...]
    metric  fn(items, weights) -> float
    groups  one cluster label per item; None resamples items independently
    """
    items, w = unpack(data)
    n = len(w)
    if n < 3:
        return float('nan'), float('nan')

    groups = np.arange(n) if groups is None else np.asarray(groups)
    assert groups.size == n, f'{groups.size} cluster labels for {n} items'
    _, index = np.unique(groups, return_inverse=True)
    k = int(index.max()) + 1

    kind   = _KIND.get(metric)
    rng    = np.random.default_rng(seed)
    counts = rng.multinomial(k, np.full(k, 1.0 / k), size=n_resamples)

    def evaluate(W):
        """`metric` under every row of a weight matrix, vectorized where possible."""
        if kind is not None:
            return rowwise(kind, items, W)
        return np.array([metric(items, row) for row in W])

    vals = evaluate(w[None, :] * counts[:, index])
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return float('nan'), float('nan')

    pct = (100 * (1 - confidence_level) / 2, 100 * (1 + confidence_level) / 2)
    if method == 'bca':
        # leave-one-cluster-out: deleting items == zeroing their weight, exactly
        jack = evaluate(w[None, :] * (1.0 - np.eye(k)[:, index]))
        jack = jack[np.isfinite(jack)]
        adj  = (_bca_percentiles(vals, metric(items, w), jack, confidence_level)
                if jack.size > 2 else None)
        if adj is not None:
            pct = adj
    lo, hi = np.percentile(vals, list(pct))
    return float(lo), float(hi)


def note(level=LEVEL, n_resamples=N_RESAMPLES, method=METHOD, unit='question'):
    """The sentence a caption uses to describe these intervals."""
    name = 'BCa' if method == 'bca' else 'percentile'
    return (f' Brackets are {100 * level:.0f}\\% {name} bootstrap intervals from '
            f'{n_resamples} resamples of {unit}s, each resampled {unit} keeping its '
            f'original weight.')
