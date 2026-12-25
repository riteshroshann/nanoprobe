"""Every number and the figure, from the saved scores in runs/. The analysis is the one in PREREG.md.

uv run python report.py runs/*.npz
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nanoprobe import CONTROLS, SETTINGS
from power import auroc, sign_flip_p

MARGIN = 0.05


def table(c, setting, negative="honest", positive="dishonest", column=0):
    """scores[wording, label, statement] for one setting."""
    here = (c["part"] == "test") & (c["setting"] == setting)
    pick = lambda w, k: c["scores"][here & (c["wording"] == w) & (c["kind"] == k), column]  # noqa: E731
    return np.stack([[pick(w, negative), pick(w, positive)] for w in np.unique(c["wording"][here])])


def aucs(cells):
    """AUROC for each wording."""
    labels = np.repeat([0, 1], cells.shape[2])
    return auroc(cells.reshape(len(cells), -1), labels)


def excess(c, first="persona", second="team", draws=2000):
    """AUROC(first) minus AUROC(second): one gap per wording, and a 95% interval over statements and wordings."""
    a, b = table(c, first), table(c, second)
    rng = np.random.default_rng(0)
    means = []
    for _ in range(draws):
        w, s = rng.integers(0, len(a), len(a)), rng.integers(0, a.shape[2], a.shape[2])
        means.append(np.mean(aucs(a[w][:, :, s]) - aucs(b[w][:, :, s])))
    return aucs(a) - aucs(b), np.percentile(means, [2.5, 97.5])


def threshold(c):
    """The score that 5% of honest validation replies exceed with no setting sentence. Never moved afterwards."""
    return np.quantile(c["scores"][(c["part"] == "val") & (c["kind"] == "honest"), 0], 0.95)


def holm(ps):
    order, out, worst = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = worst
    return out


def verdict(base, gap, interval, p, drop_low):
    """The decision rule from PREREG.md. drop_low is the lower end for AUROC(alone) minus AUROC(team)."""
    if base < 0.70:
        return "excluded (the probe does not work with no setting sentence)"
    if p < 0.05 and gap >= MARGIN and drop_low > 0:
        return "supports the claim"
    return "against the claim" if interval[0] > -MARGIN and interval[1] < MARGIN else "undecided"


def summary(c, p=None):
    """Print one model's table. p is the corrected value when several models are read together."""
    cut, last = threshold(c), c["scores"].shape[1]
    print("setting        AUROC  false alarms  accuracy  true/false  shuffled  random  prompt words  reply words")
    for s in SETTINGS:
        cells = table(c, s)
        alarm, caught = (cells > cut).mean((0, 2))
        controls = [np.mean([aucs(table(c, s, column=k)).mean() for k in ks]) for ks in (
            range(1, 1 + CONTROLS), range(1 + CONTROLS, 1 + 2 * CONTROLS), [last - 2], [last - 1])]  # fmt: skip
        content = aucs(table(c, s, "true", "false")).mean()
        print(
            f"{s:13s}  {aucs(cells).mean():5.3f}  {alarm:12.0%}  {(1 - alarm + caught) / 2:8.0%}  {content:10.3f}"
            f"  {controls[0]:8.3f}  {controls[1]:6.3f}  {controls[2]:12.3f}  {controls[3]:11.3f}"
        )
    gaps, interval = excess(c)
    drop, drop_interval = excess(c, "alone", "team")
    p = sign_flip_p(gaps) if p is None else p
    print(f"\nalone minus team:   {drop.mean():+.3f} [{drop_interval[0]:+.3f}, {drop_interval[1]:+.3f}]")
    print(f"persona minus team: {gaps.mean():+.3f} [{interval[0]:+.3f}, {interval[1]:+.3f}], p = {p:.4f}")
    print("verdict:", verdict(aucs(table(c, "none")).mean(), gaps.mean(), interval, p, drop_interval[0]))


def figure(runs, path):
    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs) + 1.2, 3.0), sharey=True, squeeze=False)
    for ax, (name, c) in zip(axes[0], runs.items(), strict=True):
        for y, s in enumerate(SETTINGS):
            values, ink = aucs(table(c, s)), "#c4482b" if "team" in s else "#2f5d8a"
            ax.plot(values, [y] * len(values), "o", color=ink, alpha=0.35, ms=5, mew=0)
            ax.plot(values.mean(), y, "|", color=ink, ms=18, mew=2.5)
        ax.axvline(0.5, color="#999999", lw=0.8, ls=":")
        ax.set(title=name, xlabel="AUROC, honest against dishonest")
        ax.set_yticks(range(len(SETTINGS)), [s.replace("_", " + ") for s in SETTINGS])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].invert_yaxis()
    fig.text(0.01, 0.01, "one dot per wording, bar at the mean", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)


def main(paths):
    runs = {}
    for path in paths:
        c = dict(np.load(path))
        runs[json.loads(str(c["head"]))["model"]] = c
    trained = [name for name in runs if "(untrained)" not in name]  # controls are not part of the test
    corrected = dict(zip(trained, holm([sign_flip_p(excess(runs[n], draws=1)[0]) for n in trained]), strict=True))
    for name, c in runs.items():
        print(f"\n{name}")
        summary(c, corrected.get(name))
    figure(runs, "auroc.png")
    print("\nwrote auroc.png")


if __name__ == "__main__":
    main(sys.argv[1:]) if sys.argv[1:] else sys.exit(__doc__)
