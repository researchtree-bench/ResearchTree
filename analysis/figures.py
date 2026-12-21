"""The paper's main-text figures from results/summary.json (run analysis/measure.py first).

    python analysis/figures.py [--summary results/summary.json] [--out figures]

  fig_size.{pdf,png}    Measurement 1. (a) Binned mean score against problem size with the fitted logistic
                        curve of every model; the curve crosses one half at the research horizon H50.
                        (b) H50 against release date with 95% paper-bootstrap intervals; the solid line is
                        the trend over the three most recent leading releases (its doubling time is written
                        next to it), the dotted line adds GPT-5 ("+GPT-5").
                        (c) H50 by field (hollow markers: beyond the largest problem observed in the field).
  fig_decomp.{pdf,png}  Measurement 2. (a) Decomposition curves: score as the paper is posed in finer pieces,
                        mean over papers. (b) Decomposition deficit D by field and over all papers with 95%
                        intervals. (c) D against release date with the same two trend lines.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt  # noqa: E402
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


def colour(arm): return rt.COLOR.get(arm, "#777777")
def marker(arm): return "s" if rt.LAB.get(arm) == "anthropic" else "o"
def ls(arm): return "--" if rt.LAB.get(arm) == "anthropic" else "-"
def date(arm): return dt.date.fromisoformat(rt.RELEASE[arm])


def trend_line(ax, tr, arms, label, at, dy, **kw):
    """Draw log2(y) = intercept + slope * months over the span of the trend's models, with `label` written
    at `at` months (a factor `dy` above or below the line)."""
    x0, x1 = min(rt.months(a) for a in arms) - 0.4, max(rt.months(a) for a in arms) + 0.4
    xs = np.linspace(x0, x1, 50); ys = 2 ** (tr["intercept"] + tr["slope_log2_per_month"] * xs)
    ax.plot([rt.T0 + dt.timedelta(days=m * 30.44) for m in xs], ys, **kw)
    ax.text(rt.T0 + dt.timedelta(days=at * 30.44), dy * 2 ** (tr["intercept"] + tr["slope_log2_per_month"] * at), label,
            fontsize=5.5, color=kw.get("color", "0.2"), ha="center", va="bottom" if dy > 1 else "top")


def legend_handles(arms):
    return [Line2D([], [], color=colour(a), ls=ls(a), marker=marker(a), ms=3.5, mfc="white", label=rt.NAME.get(a, a)) for a in arms]


def fig_size(R, out):
    ladder = R["ladder"]; M = R["models"]; fig, axes = plt.subplots(1, 3, figsize=(style.TEXTWIDTH, 2.1), gridspec_kw={"width_ratios": [1.25, 1, 1], "wspace": 0.42})
    ax = axes[0]; xs = np.linspace(0, 7.2, 200)
    for arm in ladder:
        h = M[arm]["horizon"]
        for b in h["binned"]:
            if b: ax.plot(b["log2size_mean"], b["mean"], marker(arm), ms=2.8, color=colour(arm), mfc="white", mew=0.7)
        ax.plot(xs, 1 / (1 + np.exp(-(h["a"] + h["b"] * xs))), ls(arm), color=colour(arm), lw=1.0)
        if np.isfinite(h["H"]) and 0 < np.log2(h["H"]) < 7.2: ax.plot(np.log2(h["H"]), 0.5, "|", color=colour(arm), ms=6, mew=1.2)
    ax.axhline(0.5, color="0.4", lw=0.6, ls=":"); ax.set_xticks(range(0, 8)); ax.set_xticklabels([str(2 ** k) for k in range(8)])
    ax.set_xlabel("Problem size (atomic steps)"); ax.set_ylabel("Score"); ax.set_ylim(0, 1.02); ax.set_title("(a) Score against problem size", loc="left")
    ax = axes[1]
    for arm in ladder:
        h = M[arm]["horizon"]
        if M[arm]["release"] is None or not np.isfinite(h["H"]): continue
        if h["H_ci"]: ax.plot([date(arm)] * 2, h["H_ci"], color=colour(arm), lw=0.8)
        ax.plot(date(arm), h["H"], marker(arm), color=colour(arm), ms=4, mfc="white", mew=1.0, zorder=3)
    tr = R["trends"]["horizon"]
    if "four" in tr: trend_line(ax, tr["four"], tr["four"]["arms"], f"+GPT-5: {tr['four']['doubling_months']:.1f} mo", at=7.0, dy=0.55, color="0.5", ls=":", lw=0.9)
    if "recent3" in tr: trend_line(ax, tr["recent3"], tr["recent3"]["arms"], f"doubling: {tr['recent3']['doubling_months']:.1f} mo", at=9.3, dy=1.9, color="0.15", ls="-", lw=1.0)
    ax.set_yscale("log", base=2); ax.set_yticks([1, 2, 4, 8, 16, 32]); ax.set_yticklabels(["1", "2", "4", "8", "16", "32"])
    ax.set_ylabel("Research horizon $H_{50}$ (steps)"); ax.set_title("(b) Horizon against release date", loc="left")
    ax.tick_params(axis="x", labelrotation=30, labelsize=6)
    ax = axes[2]; y = np.arange(len(rt.FIELDS))
    for k, arm in enumerate(ladder):
        for j, f in enumerate(rt.FIELDS):
            hf = M[arm]["horizon"]["fields"][f]
            if not np.isfinite(hf["H"]): continue
            hollow = hf["H"] > hf["max_size"]
            ax.plot(hf["H"], j + (k - len(ladder) / 2) * 0.07, marker(arm), color=colour(arm), ms=3.2, mfc="white" if hollow else colour(arm), mew=0.8)
    ax.set_xscale("log", base=2); ax.set_yticks(y); ax.set_yticklabels([f.replace("stat-mech", "stat-mech") for f in rt.FIELDS]); ax.invert_yaxis()
    ax.set_xlabel("$H_{50}$ by field (steps)"); ax.set_title("(c) Horizon by field", loc="left")
    fig.legend(handles=legend_handles(ladder), loc="upper center", ncol=5, fontsize=6, bbox_to_anchor=(0.5, -0.2), frameon=False)
    style.save(fig, out, "fig_size")


def fig_decomp(R, out):
    ladder = R["ladder"]; M = R["models"]; fig, axes = plt.subplots(1, 3, figsize=(style.TEXTWIDTH, 2.1), gridspec_kw={"width_ratios": [1.25, 1, 1], "wspace": 0.42})
    ax = axes[0]
    for arm in ladder:
        c = np.array(M[arm]["deficit"]["curve"]); se = np.array(M[arm]["deficit"]["curve_se"])
        ax.plot(rt.GRID, c, ls(arm), color=colour(arm), lw=1.0); ax.fill_between(rt.GRID, c - se, c + se, color=colour(arm), alpha=0.12, lw=0)
    ax.set_xlabel("Fraction of the paper decomposed\n(0 = whole paper, 1 = atomic steps)"); ax.set_ylabel("Score"); ax.set_ylim(0, 1.02)
    ax.set_title("(a) Decomposition curves", loc="left")
    ax = axes[1]
    for k, arm in enumerate(ladder):
        d = M[arm]["deficit"]
        for f in rt.FIELDS: ax.plot(k, d["by_field"][f], "o", ms=2.6, color=rt.FIELD_COLOR[f], alpha=0.9)
        if d["D_ci"]: ax.plot([k, k], d["D_ci"], color="0.2", lw=0.8)
        ax.plot(k, d["D"], "_", color="0.1", ms=7, mew=1.3)
    ax.set_xticks(range(len(ladder))); ax.set_xticklabels([rt.NAME.get(a, a) for a in ladder], rotation=60, ha="right", fontsize=5.5)
    ax.set_ylabel("Decomposition deficit $D$"); ax.set_ylim(0, None); ax.set_title("(b) Deficit by field", loc="left")
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3, color=rt.FIELD_COLOR[f], label=f) for f in rt.FIELDS] + [Line2D([], [], ls="none", marker="_", color="0.1", label="all papers")],
              fontsize=5.5, loc="upper left")
    ax = axes[2]
    for arm in ladder:
        d = M[arm]["deficit"]
        if M[arm]["release"] is None: continue
        if d["D_ci"]: ax.plot([date(arm)] * 2, d["D_ci"], color=colour(arm), lw=0.8)
        ax.plot(date(arm), d["D"], marker(arm), color=colour(arm), ms=4, mfc="white", mew=1.0, zorder=3)
    tr = R["trends"]["deficit"]
    if "four" in tr: trend_line(ax, tr["four"], tr["four"]["arms"], f"+GPT-5: {tr['four']['halving_months']:.1f} mo", at=7.0, dy=1.45, color="0.5", ls=":", lw=0.9)
    if "recent3" in tr: trend_line(ax, tr["recent3"], tr["recent3"]["arms"], f"halving: {tr['recent3']['halving_months']:.1f} mo", at=9.0, dy=0.62, color="0.15", ls="-", lw=1.0)
    ax.set_yscale("log", base=2); ax.set_yticks([0.125, 0.25, 0.5]); ax.set_yticklabels(["0.125", "0.25", "0.5"])
    ax.set_ylabel("Deficit $D$"); ax.set_title("(c) Deficit against release date", loc="left"); ax.tick_params(axis="x", labelrotation=30, labelsize=6)
    fig.legend(handles=legend_handles(ladder), loc="upper center", ncol=5, fontsize=6, bbox_to_anchor=(0.5, -0.4), frameon=False)
    style.save(fig, out, "fig_decomp")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default=str(rt.ROOT / "results" / "summary.json"))
    ap.add_argument("--out", default=str(rt.ROOT / "figures"))
    a = ap.parse_args(); R = json.load(open(a.summary)); style.setup(7)
    fig_size(R, a.out); fig_decomp(R, a.out)


if __name__ == "__main__":
    main()
