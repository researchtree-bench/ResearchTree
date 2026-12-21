"""Table 1 and the two measurements of the paper, recomputed from the released node scores.

    python analysis/measure.py [--scores data/node_scores.csv [more.csv ...]] [--boot 1000] [--out results]

Per model, over the 40 papers:
  whole-paper score R_root and step score R_full (Section 3.3; paper bootstrap of 10,000 draws for the
      interval of R_root and for the paired difference from the judge model, Sonnet 5);
  research horizon H50: the fractional logistic fit E[s(n)] = sigmoid(a + b log2 size) over all nodes of all
      papers, H50 = 2^(-a/b), with a paper bootstrap (--boot draws, 1,000 in the paper) overall and in each
      field, and the thresholded variant H^0.7_50 as a point estimate;
  decomposition deficit D: deepest-first merge orders (ten seeds) give the decomposition curve of every
      (paper, model); D = 1 - integral of the curve, averaged over papers, with a paper bootstrap
      (--boot-deficit draws, 2,000 in the paper) that also gives the release trends.
Release trends: doubling time of H50 and halving time of D across the three most recent leading releases
(GPT-5.6 Sol, GPT-6 Astra, Opus 5.5) and across the four flagship releases that add GPT-5.

To place a new model on the ladder, pass its node scores (written by `python -m researchtree.runs score`)
after the released file; its rows must cover every node of every one of the 40 trees.
Writes <out>/summary.json (every number) and <out>/ladder.md (Table 1).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt  # noqa: E402


def ci(v, lo=2.5, hi=97.5):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))] if len(v) else [float("nan"), float("nan")]


def trend(vals: dict[str, float], arms: list[str]):
    """OLS of log2(value) on months since GPT-5's release; returns slope, intercept, R^2."""
    x = np.array([rt.months(a) for a in arms]); y = np.log2([vals[a] for a in arms])
    b, c = np.polyfit(x, y, 1)
    return float(b), float(c), float(1 - np.sum((y - (c + b * x)) ** 2) / np.sum((y - y.mean()) ** 2))


_XY = None


def _init_pool(xy):
    global _XY
    _XY = xy


def _fit_one(draw):
    arm, _, pick = draw
    x = np.concatenate([_XY[(arm, p)][0] for p in pick]); y = np.concatenate([_XY[(arm, p)][1] for p in pick])
    t = rt.fit_logistic(x, y); return rt.horizon(t), float(t[1])


def _fit_draws(xy, draws, jobs):
    """(horizon, slope) of the logistic fit for every bootstrap draw, in order; in parallel when jobs > 1."""
    if not draws: return []
    if jobs <= 1:
        _init_pool(xy); return [_fit_one(d) for d in draws]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init_pool, initargs=(xy,)) as ex:
        return list(ex.map(_fit_one, draws, chunksize=max(1, len(draws) // (jobs * 8))))


def binned(nodes):
    """Equal-paper mean score and mean log2 size in each size bin; nodes = [(paper, size, score)]."""
    out = []
    for lo, hi in rt.SIZE_BINS:
        per = {}
        for p, s, v in nodes:
            if lo <= s <= hi: per.setdefault(p, []).append(v)
        if not per: out.append(None); continue
        sizes = [s for p, s, v in nodes if lo <= s <= hi]
        out.append({"bin": f"{lo}-{hi if hi < 1e8 else 'inf'}", "mean": float(np.mean([np.mean(v) for v in per.values()])),
                    "papers": len(per), "nodes": len(sizes), "log2size_mean": float(np.mean(np.log2(sizes)))})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", default=[str(rt.SCORES)], help="node score files (data/node_scores.csv format)")
    ap.add_argument("--boot", type=int, default=1000, help="paper-bootstrap draws for the horizon (0 = no intervals)")
    ap.add_argument("--boot-deficit", type=int, default=2000, help="paper-bootstrap draws for the deficit and its trend")
    ap.add_argument("--boot-scores", type=int, default=10000, help="paper-bootstrap draws for R_root and the paired differences")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="processes for the horizon bootstrap")
    ap.add_argument("--out", default=str(rt.ROOT / "results"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    man = rt.load_manifest(); papers = sorted(m["id"] for m in man); N = len(papers)
    field = {m["id"]: rt.field_of(m["category"]) for m in man}
    trees = rt.load_trees(man)
    rows = rt.load_scores(a.scores)
    seen = {r["arm"] for r in rows}
    arms = [x for x in rt.ORDER if x in seen] + sorted(seen - set(rt.ORDER))
    S: dict[tuple[str, str], dict[str, float]] = {}
    for r in rows: S.setdefault((r["paper"], r["arm"]), {})[r["path"]] = r["score"]
    for arm in arms:
        for p in papers:
            d = S.get((p, arm))
            if d is None or set(d) != set(trees[p]["children"]):
                raise SystemExit(f"{arm}: node scores do not cover every node of paper {p}; every model must answer all 40 trees")
    name = lambda arm: rt.NAME.get(arm, arm)
    print(f"{N} papers, {len(arms)} models: {', '.join(name(x) for x in arms)}")

    # ---------------------------------------------------------- whole-paper and step scores (Section 3.3)
    rng = np.random.default_rng(0); IDX = rng.integers(0, N, (a.boot_scores, N))
    root = {arm: np.array([S[(p, arm)][""] for p in papers]) for arm in arms}
    full = {arm: np.array([rt.step_score(trees[p], S[(p, arm)]) for p in papers]) for arm in arms}
    models = {}
    for arm in arms:
        d = root[arm] - root[rt.JUDGE] if rt.JUDGE in arms else None
        models[arm] = {"name": name(arm), "release": rt.RELEASE.get(arm), "tier": rt.TIER.get(arm), "lab": rt.LAB.get(arm),
                       "R_root": float(root[arm].mean()), "R_root_ci": ci(root[arm][IDX].mean(1)), "R_full": float(full[arm].mean()),
                       "R_root_by_field": {f: float(np.mean([root[arm][i] for i, p in enumerate(papers) if field[p] == f])) for f in rt.FIELDS},
                       "d_vs_judge": None if d is None else {"mean": float(d.mean()), "ci": ci(d[IDX].mean(1)), "wins": int((d > 0).sum()), "n": N}}

    # ----------------------------------------------------------------- Measurement 1: the research horizon
    # problem size = number of atomic steps (leaves) beneath each node, once per tree
    size_of = {}
    for p in papers:
        st = trees[p]; sz = {}

        def count(path):
            kids = st["children"][path]; sz[path] = 1 if not kids else sum(count(k) for k in kids); return sz[path]

        count(""); size_of[p] = sz

    # per (model, paper): the nodes' log2 size and score, so that a bootstrap draw is a concatenation
    XY = {(arm, p): (np.array([np.log2(size_of[p][path]) for path in trees[p]["children"]]), np.array([S[(p, arm)][path] for path in trees[p]["children"]]))
          for arm in arms for p in papers}

    def xy(arm, paper_list):
        return np.concatenate([XY[(arm, p)][0] for p in paper_list]), np.concatenate([XY[(arm, p)][1] for p in paper_list])

    # the paper's draws: one generator, models in analysis order, B draws of all papers then B draws within each field
    rng = np.random.default_rng(20260925); draws = []
    for arm in arms:
        draws += [(arm, None, list(rng.choice(papers, N))) for _ in range(a.boot)]
        for f in rt.FIELDS:
            pf = [p for p in papers if field[p] == f]; draws += [(arm, f, list(rng.choice(pf, len(pf)))) for _ in range(a.boot)]
    fits = _fit_draws(XY, draws, a.jobs)
    for arm in arms:
        x, y = xy(arm, papers); t = rt.fit_logistic(x, y); tb = rt.fit_logistic(x, (y >= 0.7).astype(float))
        bs = np.array([r for (am, f, _), r in zip(draws, fits) if am == arm and f is None]).reshape(-1, 2)
        ent = {"a": float(t[0]), "b": float(t[1]), "H": rt.horizon(t), "H_ci": ci(bs[:, 0]) if len(bs) else None,
               "b_ci": ci(bs[:, 1]) if len(bs) else None, "H07": rt.horizon(tb), "fields": {}}
        for f in rt.FIELDS:
            pf = [p for p in papers if field[p] == f]; xf, yf = xy(arm, pf); tf = rt.fit_logistic(xf, yf)
            bf = np.array([r for (am, ff, _), r in zip(draws, fits) if am == arm and ff == f]).reshape(-1, 2)
            ent["fields"][f] = {"a": float(tf[0]), "b": float(tf[1]), "H": rt.horizon(tf), "H_ci": ci(bf[:, 0]) if len(bf) else None,
                                "n_inf": int((~np.isfinite(bf[:, 0])).sum()) if len(bf) else None,
                                "max_size": int(max(size_of[p][""] for p in pf)), "binned": binned([(p, size_of[p][path], S[(p, arm)][path]) for p in pf for path in trees[p]["children"]])}
        ent["binned"] = binned([(p, size_of[p][path], S[(p, arm)][path]) for p in papers for path in trees[p]["children"]])
        models[arm]["horizon"] = ent
        print(f"  {name(arm):14s} R_root {models[arm]['R_root']:.3f}  R_full {models[arm]['R_full']:.3f}  H50 {ent['H']:.2f}"
              + (f" [{ent['H_ci'][0]:.1f}, {ent['H_ci'][1]:.1f}]" if ent["H_ci"] else ""), flush=True)

    # horizon trends: OLS of log2 H50 on release month; paired paper bootstrap (same papers for every model) for the doubling time
    trends = {"horizon": {}, "deficit": {}}
    H = {arm: models[arm]["horizon"]["H"] for arm in arms}
    rng = np.random.default_rng(1); picks = [[papers[i] for i in rng.integers(0, N, N)] for _ in range(a.boot)]
    tr_arms = sorted({t for key, tarms in (("recent3", rt.RECENT3), ("four", rt.FOUR)) if all(t in arms for t in tarms) for t in tarms})
    tr_draws = [(arm, None, pick) for pick in picks for arm in tr_arms]; tr_fits = _fit_draws(XY, tr_draws, a.jobs)
    hb_by_pick = [{arm: tr_fits[k * len(tr_arms) + j][0] for j, arm in enumerate(tr_arms)} for k in range(len(picks))]
    for key, tarms in (("recent3", rt.RECENT3), ("four", rt.FOUR)):
        if not all(t in arms for t in tarms): continue
        b, c, r2 = trend(H, tarms); dbl = []
        for hb in hb_by_pick:
            if all(np.isfinite(hb[t]) for t in tarms):
                sb = trend(hb, tarms)[0]
                if sb > 0: dbl.append(1 / sb)
        trends["horizon"][key] = {"arms": tarms, "doubling_months": 1 / b, "doubling_ci": ci(dbl) if dbl else None, "slope_log2_per_month": b,
                                  "intercept": c, "r2": r2, "draws": len(dbl)}

    # --------------------------------------------------------- Measurement 2: decomposition curve and deficit
    curves = {(p, arm): rt.decomposition_curve(trees[p], S[(p, arm)]) for arm in arms for p in papers}
    D = {arm: np.array([rt.deficit(curves[(p, arm)]) for p in papers]) for arm in arms}
    rng = np.random.default_rng(0); boots = {arm: [] for arm in arms}; slopes = {"recent3": [], "four": []}
    for _ in range(a.boot_deficit):
        i = rng.integers(0, N, N); m = {arm: float(D[arm][i].mean()) for arm in arms}
        for arm in arms: boots[arm].append(m[arm])
        for key, tarms in (("recent3", rt.RECENT3), ("four", rt.FOUR)):
            if all(t in arms for t in tarms): slopes[key].append(trend(m, tarms)[0])
    for arm in arms:
        models[arm]["deficit"] = {"D": float(D[arm].mean()), "D_ci": ci(boots[arm]) if boots[arm] else None,
                                  "by_field": {f: float(np.mean([D[arm][i] for i, p in enumerate(papers) if field[p] == f])) for f in rt.FIELDS},
                                  "curve": np.mean([curves[(p, arm)] for p in papers], axis=0).tolist(),
                                  "curve_se": (np.std([curves[(p, arm)] for p in papers], axis=0, ddof=1) / np.sqrt(N)).tolist(),
                                  "curve_by_field": {f: np.mean([curves[(p, arm)] for p in papers if field[p] == f], axis=0).tolist() for f in rt.FIELDS}}
        print(f"  {name(arm):14s} D {D[arm].mean():.3f}" + (f" [{models[arm]['deficit']['D_ci'][0]:.3f}, {models[arm]['deficit']['D_ci'][1]:.3f}]" if boots[arm] else ""))
    Dm = {arm: float(D[arm].mean()) for arm in arms}
    for key, tarms in (("recent3", rt.RECENT3), ("four", rt.FOUR)):
        if not all(t in arms for t in tarms): continue
        b, c, r2 = trend(Dm, tarms); sl = np.array(slopes[key]); half = -1 / sl[sl < 0] if len(sl) else np.array([])
        trends["deficit"][key] = {"arms": tarms, "halving_months": -1 / b, "halving_ci": ci(half) if len(half) else None,
                                  "slope_log2_per_month": b, "intercept": c, "r2": r2, "draws": int(len(half))}

    # ------------------------------------------------------------------------------------------ outputs
    ladder = [x for x in rt.LADDER if x in arms] + sorted([x for x in arms if x not in rt.LADDER], key=lambda x: -models[x]["R_root"])
    res = {"papers": N, "arms": arms, "ladder": ladder, "models": models, "trends": trends,
           "settings": {"scores": a.scores, "boot": a.boot, "boot_deficit": a.boot_deficit, "boot_scores": a.boot_scores, "grid_points": len(rt.GRID),
                        "orders": 10, "judge": rt.JUDGE}}
    json.dump(res, open(out / "summary.json", "w"), indent=1)
    L = [f"| Model | Released | $R_\\mathrm{{root}}$ | $R_\\mathrm{{full}}$ | $H_{{50}}$ [95% CI] | $D$ [95% CI] | $\\Delta$ vs {name(rt.JUDGE)} [95% CI] |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ladder:
        m = models[arm]; h = m["horizon"]; d = m["deficit"]; dv = m["d_vs_judge"]
        hs = f"{h['H']:.1f}" + (f" [{h['H_ci'][0]:.1f}, {h['H_ci'][1]:.1f}]" if h["H_ci"] else "")
        ds = f"{d['D']:.2f}" + (f" [{d['D_ci'][0]:.2f}, {d['D_ci'][1]:.2f}]" if d["D_ci"] else "")
        dvs = "reference" if arm == rt.JUDGE else ("" if dv is None else f"{dv['mean']:+.2f} [{dv['ci'][0]:+.2f}, {dv['ci'][1]:+.2f}]")
        L.append(f"| {m['name']} | {(m['release'] or '')[:7]} | {m['R_root']:.2f} | {m['R_full']:.2f} | {hs} | {ds} | {dvs} |")
    L.append("")
    for key, label in (("recent3", "three most recent leading releases"), ("four", "four flagship releases")):
        th, td = trends["horizon"].get(key), trends["deficit"].get(key)
        if th: L.append(f"Horizon doubling time, {label} ({', '.join(name(x) for x in th['arms'])}): {th['doubling_months']:.1f} months"
                        + (f" [{th['doubling_ci'][0]:.1f}, {th['doubling_ci'][1]:.1f}]" if th["doubling_ci"] else "") + f", R^2 {th['r2']:.2f}.  ")
        if td: L.append(f"Deficit halving time, {label}: {td['halving_months']:.1f} months"
                        + (f" [{td['halving_ci'][0]:.1f}, {td['halving_ci'][1]:.1f}]" if td["halving_ci"] else "") + f", R^2 {td['r2']:.2f}.  ")
    open(out / "ladder.md", "w").write("\n".join(L) + "\n"); print("\n".join(L)); print(f"wrote {out / 'summary.json'} and {out / 'ladder.md'}")


if __name__ == "__main__":
    main()
