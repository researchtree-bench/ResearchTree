"""Shared loaders and definitions for the ResearchTree analyses.

Everything here reads the released files only:
  data/manifest.json        the 40 papers (id, category, title, tree path)
  data/trees/<cat>/*.json   the problem trees (weights are read from them)
  data/node_scores.csv      the weighted node score s(n) of every model on every node

Definitions follow Section 3 of the paper (Scores and measurements) and Appendix A (The algorithms,
step by step). Node scores s(n) use the importance weights as built; the step score R_full and the
cut scores R(F) of the decomposition curve rescale each sibling group's weights to sum to one.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MANIFEST = DATA / "manifest.json"
SCORES = DATA / "node_scores.csv"

FIELDS = ["stat-mech", "hep-th", "cs.CC", "math.CO"]
FIELD_LABEL = {"stat-mech": "Statistical mechanics", "hep-th": "High-energy theory",
               "cs.CC": "Computational complexity", "math.CO": "Combinatorics"}
FIELD_COLOR = {"stat-mech": "#b5572b", "hep-th": "#d9a13b", "cs.CC": "#3a78b5", "math.CO": "#5a4a9e"}

# arm (as in node_scores.csv), display name, colour, lab, tier at release, public release date.
# Release dates: GPT-5 / mini / nano 2025-08-07, Haiku 4.5 2025-10-15, Sonnet 5 2026-06-30,
# GPT-5.6 Sol / Terra / Luna 2026-07-09, GPT-6 Astra 2026-09-03, Opus 5.5 2026-09-22.
MODELS = [
    ("opus", "Opus 5.5", "#7f1d0f", "anthropic", "frontier", "2026-09-22"),
    ("gpt-6-astra", "GPT-6 Astra", "#3b1f6b", "openai", "frontier", "2026-09-03"),
    ("gpt-5.6-sol", "GPT-5.6 Sol", "#1b4f8a", "openai", "frontier", "2026-07-09"),
    ("sonnet", "Sonnet 5", "#c2572b", "anthropic", "mid", "2026-06-30"),
    ("gpt-5.6-terra", "GPT-5.6 Terra", "#3a8fd1", "openai", "mid", "2026-07-09"),
    ("gpt-5.6-luna", "GPT-5.6 Luna", "#8cc3ea", "openai", "small", "2026-07-09"),
    ("gpt-5-mini", "GPT-5 mini", "#6fb58a", "openai", "mid", "2025-08-07"),
    ("gpt-5", "GPT-5", "#2e7d4f", "openai", "frontier", "2025-08-07"),
    ("haiku", "Haiku 4.5", "#e9a07a", "anthropic", "small", "2025-10-15"),
    ("gpt-5-nano", "GPT-5 nano", "#b9dcc2", "openai", "small", "2025-08-07"),
]
ORDER = [m[0] for m in MODELS]          # analysis order (the paper bootstraps draw in this order)
# display order of tables and legends: Table 1's ladder, i.e. descending whole-paper score
LADDER = ["opus", "gpt-6-astra", "gpt-5.6-sol", "sonnet", "gpt-5.6-luna", "gpt-5.6-terra", "gpt-5", "gpt-5-mini", "haiku", "gpt-5-nano"]
NAME = {m[0]: m[1] for m in MODELS}
COLOR = {m[0]: m[2] for m in MODELS}
LAB = {m[0]: m[3] for m in MODELS}
TIER = {m[0]: m[4] for m in MODELS}
RELEASE = {m[0]: m[5] for m in MODELS}
JUDGE = "sonnet"                        # the judge model, reference row of Table 1
RECENT3 = ["gpt-5.6-sol", "gpt-6-astra", "opus"]   # the three most recent leading releases (hero figure)
FOUR = ["gpt-5", "gpt-5.6-sol", "gpt-6-astra", "opus"]  # adds GPT-5 (dotted line of the hero figure)
T0 = dt.date(2025, 8, 7)                # GPT-5's release: origin of the month axis
GRID = np.linspace(0, 1, 41)            # the decomposition-curve grid in x = (|F| - 1) / (N - 1)
SIZE_BINS = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 1e9)]


def months(arm: str) -> float:
    return (dt.date.fromisoformat(RELEASE[arm]) - T0).days / 30.44


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    return json.load(open(path))


def field_of(category: str) -> str:
    return category.replace("cond-mat.stat-mech", "stat-mech")


def load_scores(paths=(SCORES,)) -> list[dict]:
    """Rows of node_scores.csv (one or more files), with numeric fields converted."""
    rows = []
    for path in paths:
        for r in csv.DictReader(open(path)):
            rows.append({"paper": r["paper"], "arm": r["arm"], "path": r["path"], "score": float(r["score"]),
                         "size": float(r["size"]), "depth": int(r["depth"]), "height": int(r["height"])})
    return rows


def load_tree(tree_path: Path | str) -> dict:
    return json.load(open(ROOT / tree_path if not Path(tree_path).is_absolute() else tree_path))


def slug(path: str) -> str:
    return "root" if path == "" else path.replace("/", "_")


def tree_structure(tree: dict) -> dict:
    """Index a tree by node path ('' = root, '2/0' = first child of the third child of the root).

    Returns {"children": {path: [child paths]}, "parent": {path: parent path}, "weight": {path: weight
    as built}, "pw": {path: product of weights from the root with each sibling group rescaled to
    sum to one}, "leaves": [leaf paths], "depth": {path: depth}}.
    """
    children, parent, weight, depth = {}, {}, {}, {}

    def walk(node, path):
        weight[path] = float(node.get("weight", 1.0)); depth[path] = int(node.get("depth", 0))
        kids = node.get("children", [])
        children[path] = [(path + "/" if path else "") + str(i) for i in range(len(kids))]
        for i, c in enumerate(kids):
            parent[children[path][i]] = path; walk(c, children[path][i])

    walk(tree["root"], "")
    pw = {"": 1.0}

    def fill(path):
        kids = children[path]; tot = sum(weight[k] for k in kids)
        for k in kids:
            pw[k] = pw[path] * (weight[k] / tot if tot > 0 else 1.0 / len(kids)); fill(k)

    fill("")
    leaves = [p for p in children if not children[p]]
    return {"children": children, "parent": parent, "weight": weight, "pw": pw, "leaves": leaves, "depth": depth}


def load_trees(manifest: list[dict] | None = None) -> dict[str, dict]:
    """{paper id: tree_structure(tree)} for every paper of the manifest."""
    manifest = manifest or load_manifest()
    return {m["id"]: tree_structure(load_tree(m["tree_path"])) for m in manifest}


# ----------------------------------------------------------------------------- Measurement 1: horizon
def _nll(t, x, y):
    z = t[0] + t[1] * x; p = np.clip(1 / (1 + np.exp(-z)), 1e-12, 1 - 1e-12)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Maximise sum y log p + (1 - y) log(1 - p) with p = sigmoid(a + b x), nodes equally weighted.

    Works for fractional y in [0, 1] (the research horizon) and binary y (the thresholded variant). The
    log-likelihood is concave, so Newton's method with step halving converges in a few iterations; it
    returns the same optimum as the paper's L-BFGS-B fit (to about 1e-4 in the horizon), 6x faster.
    """
    X = np.column_stack([np.ones_like(x), x]); t = np.array([2.0, -0.7]); f = _nll(t, x, y)
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ t))); g = X.T @ (p - y); w = p * (1 - p)
        try:
            step = np.linalg.solve((X * w[:, None]).T @ X, g)
        except np.linalg.LinAlgError:
            break
        for _ in range(30):                                 # step halving keeps the likelihood increasing
            tn = t - step; fn = _nll(tn, x, y)
            if fn <= f: break
            step = step / 2
        else:
            break
        done = np.abs(tn - t).max() < 1e-9; t, f = tn, fn
        if done: return t
    from scipy.optimize import minimize                      # not converged: the paper's optimiser

    def nll_grad(t):
        z = t[0] + t[1] * x; p = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9); g = p - y
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)), np.array([g.sum(), (g * x).sum()])

    return minimize(nll_grad, t, jac=True, method="L-BFGS-B").x


def horizon(t: np.ndarray) -> float:
    """Problem size at which the fitted expected score is one half: 2^(-a/b)."""
    return float(2 ** (-t[0] / t[1])) if t[1] < 0 else float("inf")


# ------------------------------------------------------------------- Measurement 2: decomposition curve
def decomposition_curve(struct: dict, score: dict[str, float], seeds=range(10)) -> np.ndarray:
    """Mean decomposition curve of one (paper, model) on GRID: deepest-first merges, random tie-breaks.

    A cut F covers every leaf exactly once; R(F) = sum over F of pw(n) s(n). Starting from all leaves,
    each step replaces one complete sibling group, chosen among the deepest collapsible groups, by its
    parent. One curve per seed, interpolated linearly in x = (|F| - 1) / (N - 1), then averaged.
    """
    children, parent, pw, leaves = struct["children"], struct["parent"], struct["pw"], struct["leaves"]
    n_kids = {p: len(k) for p, k in children.items() if k}
    depth_of = {p: (0 if p == "" else p.count("/") + 1) for p in children}
    N = len(leaves); curves = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        present = {p: 0 for p in n_kids}
        for leaf in leaves: present[parent[leaf]] += 1
        ready = {p for p, c in present.items() if c == n_kids[p]}      # parents whose children are all in F
        size = N; R = sum(pw[leaf] * score[leaf] for leaf in leaves); traj = [(size, R)]
        while size > 1:
            dmax = max(depth_of[g] for g in ready)
            groups = sorted((g for g in ready if depth_of[g] == dmax), key=slug)
            g = groups[rng.integers(len(groups))]
            R += pw[g] * score[g] - sum(pw[c] * score[c] for c in children[g]); size -= n_kids[g] - 1
            ready.discard(g)
            if g != "":
                present[parent[g]] += 1
                if present[parent[g]] == n_kids[parent[g]]: ready.add(parent[g])
            traj.append((size, R))
        x = np.array([(s - 1) / (N - 1) for s, _ in traj]); y = np.array([r for _, r in traj]); o = np.argsort(x, kind="stable")
        curves.append(np.interp(GRID, x[o], y[o]))
    return np.mean(curves, axis=0)


def deficit(curve: np.ndarray) -> float:
    """Decomposition deficit D = 1 - integral of R(x) dx over [0, 1] (trapezoid rule on GRID)."""
    return float(1 - np.trapezoid(curve, GRID))


def step_score(struct: dict, score: dict[str, float]) -> float:
    """R_full: the leaves' scores on their own problems, weighted by the rescaled path weights."""
    return float(sum(struct["pw"][leaf] * score[leaf] for leaf in struct["leaves"]))
