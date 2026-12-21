"""The released files agree with each other and with the paper's headline numbers."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import rt  # noqa: E402


def test_manifest_trees_and_scores_agree():
    man = rt.load_manifest(); assert len(man) == 40
    trees = rt.load_trees(man)
    assert sum(len(t["children"]) for t in trees.values()) == 2065          # problems
    assert sum(len(t["leaves"]) for t in trees.values()) == 1412            # atomic steps
    rows = rt.load_scores(); assert len(rows) == 20650 and len({r["arm"] for r in rows}) == 10
    by = {}
    for r in rows: by.setdefault((r["paper"], r["arm"]), {})[r["path"]] = r
    for m in man:
        t = trees[m["id"]]; assert (len(t["children"]), len(t["leaves"])) == (m["nodes"], m["leaves"])
        for arm in rt.ORDER:
            d = by[(m["id"], arm)]; assert set(d) == set(t["children"])
            assert int(d[""]["size"]) == len(t["leaves"])


def test_headline_numbers():
    """Opus 5.5: whole-paper score 0.60, step score 0.97, horizon 32.2 steps, deficit 0.12 (Table 1 of the paper)."""
    man = rt.load_manifest(); papers = sorted(m["id"] for m in man); trees = rt.load_trees(man)
    S = {}
    for r in rt.load_scores():
        if r["arm"] == "opus": S.setdefault(r["paper"], {})[r["path"]] = r["score"]
    assert round(np.mean([S[p][""] for p in papers]), 2) == 0.60
    assert round(np.mean([rt.step_score(trees[p], S[p]) for p in papers]), 2) == 0.97
    xs, ys = [], []
    for p in papers:
        st = trees[p]
        for path in st["children"]:
            n = sum(1 for leaf in st["leaves"] if leaf == path or leaf.startswith(path + "/")) if path else len(st["leaves"])
            xs.append(np.log2(n)); ys.append(S[p][path])
    assert abs(rt.horizon(rt.fit_logistic(np.array(xs), np.array(ys))) - 32.2) < 0.15
    D = np.mean([rt.deficit(rt.decomposition_curve(trees[p], S[p])) for p in papers])
    assert round(D, 2) == 0.12
