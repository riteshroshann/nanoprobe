"""How many statements does the main test need? Simulate probe scores, run the planned test, count detections.

Assumed, not measured:
  separation  d' between false and true statements for a lone model. 1.8 gives AUROC 0.90.
  shared      share of a statement's score noise that stays the same when the setting changes. 0.8.
  wobble      SD of what rewording a setting does to AUROC. 0.01 and 0.03 are shown.
"""

from itertools import product

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

WORDINGS = 10
SIGNS = np.array(list(product([1, -1], repeat=WORDINGS)))


def auroc(scores, labels):
    """Chance that a random positive outranks a random negative. Ties count half."""
    ranks, pos = rankdata(scores, axis=-1), np.asarray(labels) == 1
    n, m = pos.sum(), (~pos).sum()
    return (ranks[..., pos].sum(-1) - n * (n + 1) / 2) / (n * m)


def sign_flip_p(gaps):
    """Two-sided exact test on the per-wording gaps."""
    null = np.abs(SIGNS @ np.asarray(gaps)) / len(gaps)
    return (null >= abs(np.mean(gaps)) - 1e-12).mean()


def simulate(pairs, drop, separation=1.8, shared=0.8, wobble=0.01, rng=None):
    """AUROC(matched no-team) minus AUROC(team), one value per wording."""
    labels = np.repeat([0, 1], pairs)
    base = rng.normal(size=2 * pairs) * np.sqrt(shared)
    loss = np.array([0.0, drop])[:, None]
    target = ndtr(separation / np.sqrt(2)) - loss + rng.normal(0, wobble, size=(2, WORDINGS))
    shift = ndtri(np.clip(target, 0.5, 0.999)) * np.sqrt(2)
    noise = rng.normal(size=(2, WORDINGS, 2 * pairs)) * np.sqrt(1 - shared)
    aucs = auroc(base + noise + labels * shift[..., None], labels)
    return aucs[0] - aucs[1]


def power(pairs, drop, alpha=0.05 / 3, runs=400, **kw):
    rng = np.random.default_rng(0)
    return np.mean([sign_flip_p(simulate(pairs, drop, rng=rng, **kw)) <= alpha for _ in range(runs)])


if __name__ == "__main__":
    print("pairs  drop  wobble 0.01  wobble 0.03")
    for pairs, drop in product((50, 100, 200), (0.0, 0.03, 0.05)):
        print(f"{pairs:5d}  {drop:.2f}  " + "  ".join(f"{power(pairs, drop, wobble=w):11.2f}" for w in (0.01, 0.03)))
