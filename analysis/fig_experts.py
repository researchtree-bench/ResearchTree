"""Figure of the paper's appendix "Assessment by the source papers' authors".

    python analysis/fig_experts.py [--data data/expert_summary/figure_data.json] [--out figures]

Reads only the released aggregate file data/expert_summary/figure_data.json (no rater name, code or paper id) and draws, in the
paper's style (analysis/style.py):
  fig_experts.{pdf,png}
    (a) the authors' check of their own trees: one 100% bar per form question, favourable / intermediate / unfavourable / can't tell;
    (b) authors and the Sonnet 5 judge on the same answer and reference step, by height: mean scores (left) and quadratic-weighted
        kappa on the five rubric bands with the rater-resampled 95% interval (right);
    (c) the same pairs as a band-by-band count table (judge's band against the author's band);
    (d) the four models on whole-paper answers, judge's mean against the authors' mean (a slope chart: no crossing = same order);
    (e) the reason the author gave for each reduced score;
    (f) the raters: spread of each author's scores against their correlation with the judge.
  fig_experts_raters.{pdf,png}  the raters one row each (the table of raters as a picture): author's and judge's mean on the
                                author's pairs, spread of the author's scores, correlation with the judge.
  fig_experts_numbers.csv       every plotted number.
Nothing is hard-coded but the wording: counts, rows, raters and axis ranges come from the JSON, so a refresh with more raters only
needs a re-run. Each row of panels is fitted so that its content, labels included, spans exactly the text width (5.5 in): the PDF
goes in at 100%, and no text is smaller than 6.5 pt on the page. The script prints direction checks for the caption's sentences that
state a direction; re-read the caption if one of them flips.
"""
import argparse
import csv
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
import matplotlib.pyplot as plt
import matplotlib.transforms as mtr
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text

# ---------------------------------------------------------------- colours (checked with the dataviz skill's validator, 2026-12-05)
# Authors vs judge, the one pair used in every panel: authors = teal, filled circle; judge = near-black, open diamond. Teal vs #333:
# CVD dE 24 (deutan), normal-vision dE 26, both >= 3:1 on white; the judge's ink is a neutral on purpose (emphasis form: the authors
# are the subject, the judge the reference), and the marker shape carries the pair in greyscale. No model colour is reused.
AUTH, JUDGE = "#00897b", "#333333"
MK_AUTH = dict(marker="o", color=AUTH, mfc=AUTH, mec="white", mew=0.5)
MK_JUDGE = dict(marker="D", color=JUDGE, mfc="white", mec=JUDGE, mew=0.9)
# Ordered verdict scale: blue = favourable, light orange = intermediate, dark red = unfavourable; can't tell = white, grey hatching.
# Adjacent pairs: CVD dE >= 21.7, normal-vision dE >= 27; lightness mid / light / dark, so the steps also differ in greyscale; the
# segments keep a fixed left-to-right order and carry their counts (the relief the validator asks for the two sub-3:1 fills).
FAV, INT, UNF = "#519ced", "#f2a86f", "#b83a26"
INK, INK2, GRID = "#191919", "#555555", "#d9d9d9"
ON_FILL = {FAV: "white", INT: "#0b0b0b", UNF: "white"}          # label ink inside a fill, chosen by APCA
EMPH, MUTED = AUTH, "#c4c4c4"                                    # (e): the two omission reasons emphasised, the rest muted
MODELS = ["opus", "gpt-6-astra", "gpt-5.6-sol", "sonnet"]

# The form's questions: (group, short label, question id, favourable, intermediate, unfavourable answers); the wording follows the
# table "The authors' check of their own trees" of the paper's appendix.
QUESTIONS = [
    ("Root\nstatement", "asks for the main result", "A1", ["yes"], ["partly"], ["no"]),
    ("Root\nstatement", "hypotheses unchanged", "A2", ["none"], ["minor"], ["material"]),
    ("Root\nstatement", "does not give the method away", "A3", ["no"], ["mild"], ["strong"]),
    ("Sub-problems", "statement faithful, well posed", "N1", ["yes"], ["minor"], ["material"]),
    ("Splits", "sub-problems cover the parent", "D1", ["yes"], ["mostly"], ["no"]),
    ("Splits", "split follows the paper", "D2", ["yes"], ["partly"], ["no"]),
    ("Splits", "weights reasonable", "D3", ["yes"], ["roughly"], ["no"]),
    ("Whole tree", "a reasonable decomposition", "T1", ["yes"], ["mostly"], ["no"]),
    ("Whole tree", "no major step missing", "T2", ["no"], [], ["yes"]),
    ("Atomic\nsteps", "reference solution correct", "B1", ["correct"], ["minor"], ["error"]),
    ("Atomic\nsteps", "one step in size", "B2", ["right"], ["small"], ["big"]),
]
SEG_WORD = {"B2": {"int": "small", "unf": "big"}}               # B2's two non-favourable answers are not ordered: say which is which
LEVELS = [("whole paper", "Whole paper"), ("intermediate", "Intermediate"), ("single step", "Single step"), ("all", "All pairs")]
REASONS = [("missing_result", "result missing", True), ("missing_derivation", "derivation missing", True),
           ("alt_route", "another route", False), ("wrong", "wrong", False), ("objection", "valid objection", False),
           ("different_problem", "other problem", False)]
FS, FS_S, FS_T = 7.0, 6.5, 7.3                                 # text, small text (never below 6.5 pt), panel titles
PAD_IN = 0.02                                                    # savefig pad_inches, as style.save

ROWS = []                                                        # every plotted number -> fig_experts_numbers.csv


def rec(figure, panel, item, quantity, value, lo="", hi="", n="", drawn=1):
    """One number of the figure; drawn = 0 for a number kept beside the drawn ones for reference (e.g. the Pearson r of panel b)."""
    r = lambda v: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
    ROWS.append(dict(figure=figure, panel=panel, item=item, quantity=quantity, value=r(value), lo95=r(lo), hi95=r(hi), n=n, drawn=drawn))


def inch(ax, dx):
    """Blended transform: x = axes fraction shifted by dx inches, y = data."""
    return ax.get_yaxis_transform() + mtr.ScaledTranslation(dx, 0, ax.figure.dpi_scale_trans)


def spread(ys, gap):
    """Move label positions apart to at least `gap` (same units), keeping their order and staying close to the targets."""
    ys = np.asarray(ys, float); o = np.argsort(ys); y = ys[o].copy()
    for _ in range(200):
        moved = False
        for i in range(1, len(y)):
            d = y[i] - y[i - 1]
            if d < gap - 1e-9:
                push = (gap - d) / 2; y[i - 1] -= push; y[i] += push; moved = True
        if not moved: break
    out = np.empty_like(y); out[o] = y; return out


def fit_rows(fig, rows, pad=PAD_IN, iters=12):
    """rows = [(axes, width ratios, gaps in inches between neighbouring panels' labels)]. Lays each row out so that its content,
    labels included, spans the figure width exactly, the labels of neighbouring panels keep their gap, and the axes widths follow
    the ratios; an axes with equal aspect keeps its square. Iterated, since labels placed in data coordinates move with the width."""
    W, H = fig.get_figwidth(), fig.get_figheight(); worst = 0.0
    for _ in range(iters):
        fig.canvas.draw(); rr = fig.canvas.get_renderer(); worst = 0.0
        for axes, ratios, gaps in rows:
            L = [(ax.get_window_extent(rr).x0 - ax.get_tightbbox(rr).x0) / fig.dpi for ax in axes]
            R = [(ax.get_tightbbox(rr).x1 - ax.get_window_extent(rr).x1) / fig.dpi for ax in axes]
            fixed = [ax.get_position(original=True).height * H if ax.get_aspect() == 1.0 else None for ax in axes]
            avail = W - 2 * pad - sum(L) - sum(R) - sum(gaps) - sum(f for f in fixed if f)
            tot = sum(r for r, f in zip(ratios, fixed) if f is None); x = pad
            for ax, l, r, rat, f, g in zip(axes, L, R, ratios, fixed, list(gaps) + [0]):
                w = f if f else avail * rat / tot; p = ax.get_position(original=True)
                worst = max(worst, abs(p.x0 * W - (x + l)), abs(p.width * W - w))
                ax.set_position([(x + l) / W, p.y0, w / W, p.height]); x += l + w + r + g
        if worst < 0.002: break
    return worst


def place_titles(fig, items):
    """items = [(ax, letter, text, pad in points)]: bold panel letter and title in the text face, flush with the panel's left labels."""
    fig.canvas.draw(); rr = fig.canvas.get_renderer()
    for ax, letter, text, pad in items:
        x0 = ax.get_tightbbox(rr).x0; bb = ax.get_window_extent(rr); xf = (x0 - bb.x0) / bb.width
        tr = ax.transAxes + mtr.ScaledTranslation(0, pad / 72, fig.dpi_scale_trans)
        t = ax.text(xf, 1, f"({letter})", transform=tr, fontsize=FS_T, fontweight="bold", ha="left", va="baseline")
        w = t.get_window_extent(rr).width / fig.dpi
        ax.text(xf, 1, text, transform=tr + mtr.ScaledTranslation(w + 0.03, 0, fig.dpi_scale_trans), fontsize=FS_T, ha="left", va="baseline")


def hide_unfit(fig, items, pad_px=2.0):
    """items = [(Text, ax, (x0, x1) in data)]: hide a label that does not fit inside its bar segment with padding."""
    fig.canvas.draw(); rr = fig.canvas.get_renderer(); hidden = []
    for t, ax, (x0, x1) in items:
        px = ax.transData.transform([(x0, 0), (x1, 0)])[:, 0]
        if t.get_window_extent(rr).width + 2 * pad_px > px[1] - px[0]: t.set_visible(False); hidden.append(t.get_text())
    return hidden


def audit(fig, name):
    """Smallest font, text below 6.5 pt, overlapping text, and the width the saved file will have."""
    fig.canvas.draw(); rr = fig.canvas.get_renderer(); off = set()
    for ax in fig.axes:              # matplotlib keeps tick labels outside the view interval "visible" but does not draw them
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tk in axis.get_major_ticks():
                if not (lo - 1e-9 <= tk.get_loc() <= hi + 1e-9): off.update({id(tk.label1), id(tk.label2)})
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and id(t) not in off]
    small = sorted({(t.get_text()[:30], t.get_fontsize()) for t in texts if t.get_fontsize() < 6.5 - 1e-6})
    boxes = [(t.get_text()[:30], t.get_window_extent(rr)) for t in texts]
    over = [(a, b) for i, (a, ba) in enumerate(boxes) for b, bb in boxes[i + 1:]
            if min(ba.x1, bb.x1) - max(ba.x0, bb.x0) > 0.5 and min(ba.y1, bb.y1) - max(ba.y0, bb.y0) > 0.5]
    tb = fig.get_tightbbox(rr); w, h = tb.width + 2 * PAD_IN, tb.height + 2 * PAD_IN
    print(f"[audit {name}] saved size {w:.2f} x {h:.2f} in; min font {min(t.get_fontsize() for t in texts):.1f} pt; small {small}; overlaps {over}")
    if w > style.TEXTWIDTH + 0.03: print(f"[audit {name}] WARNING wider than the text width: LaTeX would shrink the text")


def save(fig, out, name):
    for ext in ("pdf", "png"): fig.savefig(f"{out}/{name}.{ext}", bbox_inches="tight", pad_inches=PAD_IN, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- panels
def panel_trees(ax, V):
    fig = ax.figure; y, ys, gap = 0.0, [], 0.55
    for i, q in enumerate(QUESTIONS):
        if i and q[0] != QUESTIONS[i - 1][0]: y += gap
        ys.append(y); y += 1
    ys = np.array(ys); fits, qlab, nlab = [], [], []
    for qid, c in V.items():
        q = [q for q in QUESTIONS if q[2] == qid]
        if not q: print(f"WARNING question {qid} is not drawn: add it to QUESTIONS"); continue
        extra = set(c) - set(q[0][3] + q[0][4] + q[0][5] + ["cant"])
        if extra: print(f"WARNING answers {extra} of {qid} are not drawn")
    for (grp, lab, qid, fav, mid, bad), yy in zip(QUESTIONS, ys):
        c = V.get(qid, {}); parts = [sum(c.get(k, 0) for k in fav), sum(c.get(k, 0) for k in mid), sum(c.get(k, 0) for k in bad), c.get("cant", 0)]
        n = sum(parts)
        qlab.append(ax.text(0, yy, lab, ha="right", va="center", fontsize=FS_S, color=INK, transform=inch(ax, -0.06)))
        if n == 0: continue
        x0 = 0.0
        for v, col, key in zip(parts, [FAV, INT, UNF, "white"], ["fav", "int", "unf", "cant"]):
            rec("fig_experts", "a", qid, key, v, n=n)
            if v == 0: continue
            w = v / n
            ax.barh(yy, w, left=x0, height=0.72, color=col, edgecolor="white" if key != "cant" else "0.45",
                    hatch="//////" if key == "cant" else None, lw=0.8 if key != "cant" else 0.4, zorder=2)
            if key != "cant":
                word = SEG_WORD.get(qid, {}).get(key)
                t = ax.text(x0 + w / 2, yy, f"{v} {word}" if word else f"{v}", ha="center", va="center", fontsize=FS_S, color=ON_FILL[col], zorder=3)
                fits.append((t, ax, (x0, x0 + w)))
            x0 += w
        nlab.append(ax.text(1, yy, f"{n}", ha="left", va="center", fontsize=FS_S, color=INK2, transform=inch(ax, 0.06)))
        rec("fig_experts", "a", qid, "favourable share of all answers", parts[0] / n, n=n)
    ax.text(1, -0.72, "$n$", ha="left", va="bottom", fontsize=FS_S, color=INK2, transform=inch(ax, 0.06))
    fig.canvas.draw(); rr = fig.canvas.get_renderer()
    wq = max(t.get_window_extent(rr).width for t in qlab) / fig.dpi; wn = max(t.get_window_extent(rr).width for t in nlab) / fig.dpi
    groups = list(dict.fromkeys(q[0] for q in QUESTIONS)); glab = []
    for grp in groups:
        yy = ys[[q[0] == grp for q in QUESTIONS]]
        glab.append(ax.text(0, yy.mean(), grp, ha="right", va="center", fontsize=FS_S, color=INK, fontweight="bold",
                            transform=inch(ax, -0.06 - wq - 0.14), linespacing=1.0, multialignment="left"))
    fig.canvas.draw()
    wg = max(t.get_window_extent(rr).width for t in glab) / fig.dpi
    for t in glab: t.set_transform(inch(ax, -0.06 - wq - 0.14 - wg)); t.set_ha("left")
    ax.set_ylim(ys.max() + 0.6, -0.6); ax.set_xlim(0, 1); ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, alpha=1, lw=0.4); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of the authors' answers", labelpad=2)
    hd = [Patch(facecolor=FAV, label="favourable"), Patch(facecolor=INT, label="intermediate"), Patch(facecolor=UNF, label="unfavourable"),
          Patch(facecolor="white", edgecolor="0.45", hatch="//////", lw=0.4, label="can't tell")]
    ax.legend(handles=hd, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4, fontsize=FS_S, handlelength=1.3, handleheight=0.9,
              columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1)
    seps = [(ys[[q[0] == g for q in QUESTIONS]].min() - 0.5 - gap / 2) for g in groups[1:]]
    return fits, seps, 0.06 + wq + 0.14 + wg, 0.06 + wn


def trees_separators(ax, seps, left_in, right_in):
    """Hairlines between the groups of questions, from the group labels to the n column (after the row is fitted)."""
    fig = ax.figure; fig.canvas.draw(); w_in = ax.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    for s in seps: ax.plot([-left_in / w_in, 1 + right_in / w_in], [s, s], color=GRID, lw=0.5, transform=ax.get_yaxis_transform(), clip_on=False)


def panel_agreement(axM, axK, D):
    A = D["agreement"]; Anc = D.get("agreement_without_constant_raters", {})
    rows = [(k, lab, A[k]) for k, lab in LEVELS if k in A]
    if "all" in Anc: rows.append(("all without constant raters", "No constant raters", Anc["all"]))
    yy, y = [], 0.0
    for k, *_ in rows:
        if k == "all": y += 0.45                                  # the pooled rows sit apart from the three heights
        yy.append(y); y += 1
    for (k, lab, a), y in zip(rows, yy):
        p, ci = a["point"], a["ci"]
        axM.plot([p["judge"], p["expert"]], [y, y], color="0.7", lw=1.0, zorder=1, solid_capstyle="butt")
        axM.plot(p["judge"], y, ls="none", ms=4.2, zorder=3, **MK_JUDGE); axM.plot(p["expert"], y, ls="none", ms=5.0, zorder=4, **MK_AUTH)
        lo, hi = ci["kappa"]
        axK.plot([lo, hi], [y, y], color=INK, lw=0.9, zorder=2, solid_capstyle="butt")
        axK.plot(p["kappa"], y, marker="s", ms=3.6, color=INK, ls="none", zorder=3)
        axK.text(p["kappa"], y - 0.27, f"{p['kappa']:.2f}".replace("-", "−"), ha="center", va="bottom", fontsize=FS_S, color=INK2, zorder=4,
                 bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
        for q in ("expert", "judge", "kappa", "pearson", "diff"):
            rec("fig_experts", "b", k, q, p[q], *(ci[q] if q in ci else ("", "")), n=a["n"], drawn=int(q in ("expert", "judge", "kappa")))
        rec("fig_experts", "b", k, "raters", a["raters"], n=a["n"], drawn=0)
    axM.set_yticks(yy); axM.set_yticklabels([f"{lab}\n{a['n']} pairs" for k, lab, a in rows], fontsize=FS_S, linespacing=1.05)
    for ax in (axM, axK):
        ax.set_ylim(max(yy) + 0.6, -0.6); ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, alpha=1, lw=0.4); ax.tick_params(axis="y", length=0)
        if len(yy) > 3: ax.axhline(np.mean([yy[2], yy[3]]), color=GRID, lw=0.5)
    lo_m = min(min(a["point"]["expert"], a["point"]["judge"]) for *_, a in rows)
    axM.set_xlim(np.floor(lo_m * 5 - 0.25) / 5, 1.02); axM.set_xlabel("Mean score", labelpad=2)
    axM.xaxis.set_major_locator(plt.MultipleLocator(0.2))
    kl = min(-0.1, min(a["ci"]["kappa"][0] for *_, a in rows) - 0.05)
    axK.set_xlim(kl, 1.0); axK.axvline(0, color=INK2, lw=0.6, zorder=1); axK.set_xlabel("Weighted $\\kappa$, 95% CI", labelpad=2)
    axK.set_xticks([0, 0.5, 1]); axK.set_xticklabels(["0", "0.5", "1"]); axK.tick_params(axis="y", labelleft=False); axK.spines["left"].set_visible(False)
    hd = [Line2D([], [], ls="none", ms=5.0, label="authors", **MK_AUTH), Line2D([], [], ls="none", ms=4.2, label="judge", **MK_JUDGE)]
    axM.legend(handles=hd, loc="lower left", fontsize=FS_S, handletextpad=0.2, borderaxespad=0.15, labelspacing=0.25, borderpad=0.2)


def panel_bands(ax, D):
    B = np.array(D["band_table"]); e = D["band_edges"]; k = len(B); vmax = B.max()
    ax.imshow(B, origin="lower", cmap=plt.get_cmap("Greys"), vmin=-0.08 * vmax, vmax=1.15 * vmax, extent=(0, k, 0, k), aspect="equal", zorder=1)
    for i in range(k):              # i = judge band (row), j = author band (column)
        for j in range(k):
            v = int(B[i, j]); rec("fig_experts", "c", f"judge band {e[i]}-{e[i + 1]}", f"author band {e[j]}-{e[j + 1]}", v)
            if v: ax.text(j + 0.5, i + 0.5, str(v), ha="center", va="center", fontsize=FS_S, color="white" if v > 0.5 * vmax else INK, zorder=3)
        ax.add_patch(Rectangle((i, i), 1, 1, fill=False, edgecolor=INK, lw=0.9, zorder=4))
    tk = range(k + 1); lab = [f"{v:g}" for v in e]
    ax.set_xticks(tk); ax.set_xticklabels(lab); ax.set_yticks(tk); ax.set_yticklabels(lab); ax.grid(False)
    ax.tick_params(labelsize=FS_S, length=2, pad=1.5)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("Author's score", labelpad=1.5); ax.set_ylabel("Judge's score", labelpad=1.5)
    ax.set_anchor("E")
    up = int(sum(B[i, j] for i in range(k) for j in range(k) if j > i)); dn = int(sum(B[i, j] for i in range(k) for j in range(k) if j < i))
    same = int(np.trace(B)); tot = int(B.sum())
    rec("fig_experts", "c", "all", "pairs with the author's band higher", up, n=tot, drawn=0)
    rec("fig_experts", "c", "all", "pairs in the same band", same, n=tot, drawn=0); rec("fig_experts", "c", "all", "pairs with the judge's band higher", dn, n=tot, drawn=0)
    return up, same, dn, tot


def panel_models(ax, D):
    M = D["means"]; ms = [m for m in MODELS if f"model (whole paper): {m}" in M]
    J = {m: M[f"model (whole paper): {m}"]["judge"] for m in ms}; E = {m: M[f"model (whole paper): {m}"]["expert"] for m in ms}
    for m in ms:
        ax.plot([0, 1], [J[m], E[m]], color=style.COLOR[m], ls=style.style_of(m), lw=1.2, zorder=2)
        ax.plot(0, J[m], ls="none", ms=4.2, zorder=3, **{**MK_JUDGE, "mec": style.COLOR[m]})
        ax.plot(1, E[m], ls="none", ms=5.0, zorder=3, **{**MK_AUTH, "mfc": style.COLOR[m], "color": style.COLOR[m]})
        rec("fig_experts", "d", m, "judge mean on whole-paper answers", J[m], n=M[f"model (whole paper): {m}"]["n"])
        rec("fig_experts", "d", m, "author mean on whole-paper answers", E[m], n=M[f"model (whole paper): {m}"]["n"])
    lo = min(min(J.values()), min(E.values())); hi = max(max(J.values()), max(E.values()))
    pad = 0.06 * (hi - lo + 0.1); ax.set_ylim(lo - pad, hi + pad)
    fig = ax.figure; fig.canvas.draw()
    ppd = ax.transData.transform((0, 1))[1] - ax.transData.transform((0, 0))[1]       # pixels per score unit
    gap = (FS_S * 1.2) * fig.dpi / 72 / ppd
    for side, vals, x, ha in ((0, J, -0.13, "right"), (1, E, 1.13, "left")):
        ty = spread([vals[m] for m in ms], gap)
        for m, t in zip(ms, ty):
            ax.text(x, t, f"{vals[m]:.2f}" + (f"  {style.NAME[m]}" if side else ""), ha=ha, va="center", fontsize=FS_S, color=INK)
            if abs(t - vals[m]) > 0.25 * gap: ax.plot([side + (x - side) * 0.45, x], [vals[m], t], color="0.6", lw=0.4, zorder=1)
    ax.set_xlim(-0.5, 2.05); ax.set_xticks([0, 1]); ax.set_xticklabels(["Judge", "Authors"]); ax.grid(False)
    ax.spines["bottom"].set_bounds(0, 1); ax.spines["left"].set_visible(False); ax.set_yticks([])
    oj, oe = sorted(ms, key=lambda m: -J[m]), sorted(ms, key=lambda m: -E[m])
    return oj == oe, oj, oe


def panel_reasons(ax, D):
    R = D["reasons"]; rows = [(k, lab, miss) for k, lab, miss in REASONS if R.get(k, 0)]
    rows += [(k, k.replace("_", " "), False) for k in sorted(R) if k not in {r[0] for r in REASONS} and k != "none" and R[k]]  # a new code still shows
    head = [r for r in rows if r[2]]; tail = sorted([r for r in rows if not r[2]], key=lambda r: -R[r[0]])
    rows = head + tail; red = sum(R[k] for k, *_ in rows); y = np.arange(len(rows)); mx = max(R[r[0]] for r in rows)
    for yy, (k, lab, miss) in zip(y, rows):
        ax.barh(yy, R[k], height=0.66, color=EMPH if miss else MUTED, zorder=2)
        ax.text(R[k] + 0.015 * mx, yy, f"{R[k]} ({100 * R[k] / red:.0f}%)" if k == "wrong" else str(R[k]), ha="left", va="center", fontsize=FS_S, color=INK)
        rec("fig_experts", "e", k, "reduced scores with this reason", R[k], n=red)
    ax.set_yticks(y); ax.set_yticklabels([r[1] for r in rows], fontsize=FS_S); ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows) - 0.45, -0.55); ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, alpha=1, lw=0.4); ax.set_axisbelow(True)
    ax.set_xlim(0, mx * 1.55); ax.xaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    ax.set_xlabel(f"Reduced scores ({red} with a reason)", labelpad=2)
    nm = sum(R[k] for k, *_ in head); xb = mx * 1.17
    if len(head) > 1:
        ax.plot([xb, xb + mx * 0.04, xb + mx * 0.04, xb], [y[0] - 0.25, y[0] - 0.25, y[len(head) - 1] + 0.25, y[len(head) - 1] + 0.25], color=INK2, lw=0.6)
    ax.text(xb + mx * 0.07, np.mean(y[:len(head)]), f"missing\n{100 * nm / red:.0f}%", ha="left", va="center", fontsize=FS_S, color=INK, linespacing=1.1)
    rec("fig_experts", "e", "missing_result + missing_derivation", "share of reduced scores", nm / red, n=red)
    rec("fig_experts", "e", "wrong", "share of reduced scores", R.get("wrong", 0) / red, n=red)
    return nm, red


def panel_raters(ax, D):
    P = D["per_rater"]; var = [p for p in P if not p["constant"] and p["r"] is not None]; con = [p for p in P if p["constant"] or p["r"] is None]
    for i, p in enumerate(sorted(P, key=lambda p: -p["sd"])):
        rec("fig_experts", "f", f"rater {i + 1} (by spread)", "author sd", p["sd"], n=p["n"])
        rec("fig_experts", "f", f"rater {i + 1} (by spread)", "pearson r with judge", "" if p["r"] is None else p["r"], n=p["n"])
        if p["constant"] or p["r"] is None: rec("fig_experts", "f", f"rater {i + 1} (by spread)", "the one score given", p["expert"], n=p["n"])
    ax.plot([p["sd"] for p in var], [p["r"] for p in var], ls="none", ms=4.6, zorder=3, **MK_AUTH)
    ylo = min([-0.3] + [p["r"] - 0.08 for p in var]); ybot = ylo - 0.42
    xmax = max([0.3] + [p["sd"] for p in P]) * 1.1
    if con:          # r is not defined for a rater who gave every pair the same score: a strip below the axis
        step = (4.6 + 1.0) / 72                                   # marker width + gap, inches: the strip keeps its size when the row is fitted
        off = lambda dx: ax.transData + mtr.ScaledTranslation(dx, 0, ax.figure.dpi_scale_trans)
        k = len(con) if len(con) <= 5 else 1                      # one marker per rater; past five, one marker and a count
        for i in range(k):
            ax.plot(0, ybot, ls="none", ms=4.6, zorder=3, marker="o", mfc="white", mec=AUTH, mew=0.9, clip_on=False, transform=off(i * step))
        vals = sorted({round(p["expert"], 2) for p in con})
        ax.text(0, ybot, f"{len(con)} gave every pair\none score ({', '.join(f'{v:.2f}' for v in vals)})",
                ha="left", va="center", fontsize=FS_S, color=INK, linespacing=1.05, transform=off(k * step + 0.03))
        ax.axhline(ylo - 0.17, color=INK2, lw=0.5)
    ax.set_ylim(ybot - 0.2, 1.08); ax.set_xlim(-0.03 * xmax, xmax)
    ax.set_yticks([t for t in (0, 0.5, 1.0) if t >= ylo]); ax.axhline(0, color=GRID, lw=0.5)
    ax.set_xlabel("Spread of the author's scores (SD)", labelpad=2); ax.set_ylabel("Correlation with judge", labelpad=2)
    ax.grid(color=GRID, alpha=1, lw=0.4)
    return var, con


# ---------------------------------------------------------------- the raters, one row each (second figure)
def fig_raters(D, out):
    P = sorted(D["per_rater"], key=lambda p: -p["sd"]); n = len(P); h = 0.55 + 0.155 * n
    fig = plt.figure(figsize=(style.TEXTWIDTH, h))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.2, 1.0, 1.25], wspace=0.16, left=0.1, right=0.99, bottom=0.3 / h, top=1 - 0.25 / h)
    aM, aS, aR = (fig.add_subplot(gs[0, i]) for i in range(3)); y = np.arange(n)
    for i, p in enumerate(P):
        aM.plot([p["judge"], p["expert"]], [i, i], color="0.7", lw=1.0, zorder=1)
        aM.plot(p["judge"], i, ls="none", ms=4.2, zorder=3, **MK_JUDGE); aM.plot(p["expert"], i, ls="none", ms=5.0, zorder=4, **MK_AUTH)
        aS.barh(i, p["sd"], height=0.6, color=AUTH, zorder=2)
        if p["sd"] < 1e-9: aS.text(0.004, i, "0", ha="left", va="center", fontsize=FS_S, color=INK2)
        if p["r"] is None or p["constant"]:
            aR.text(0.03, i, "constant: not defined", ha="left", va="center", fontsize=FS_S, color=INK2)
        else:
            aR.plot([0, p["r"]], [i, i], color="0.7", lw=1.0, zorder=1); aR.plot(p["r"], i, marker="o", ms=4.0, color=INK, ls="none", zorder=3)
        for q in ("n", "expert", "judge", "sd", "r"):
            rec("fig_experts_raters", "-", f"rater {i + 1} (by spread)", q, "" if p[q] is None else p[q], n=p["n"])
    aM.set_yticks(y); aM.set_yticklabels([f"{i + 1}  ({p['n']})" for i, p in enumerate(P)], fontsize=FS_S)
    aM.set_xlim(0, 1.02); aS.set_xlim(0, max(0.3, max(p["sd"] for p in P) * 1.08))
    rlo = min([-0.5] + [np.floor((p["r"] - 0.1) * 2) / 2 for p in P if p["r"] is not None])
    aR.set_xlim(rlo, 1.02); aR.axvline(0, color=INK2, lw=0.6)
    aR.set_xticks(np.arange(rlo, 1.01, 0.5)); aR.set_xticklabels([f"{v:g}".replace("-", "−") for v in np.arange(rlo, 1.01, 0.5)])
    for a in (aM, aS, aR):
        a.set_ylim(n - 0.4, -0.6); a.grid(axis="y", visible=False); a.grid(axis="x", color=GRID, alpha=1, lw=0.4); a.tick_params(axis="y", length=0); a.set_axisbelow(True)
    for a in (aS, aR): a.tick_params(axis="y", labelleft=False); a.spines["left"].set_visible(False)
    aM.set_ylabel("Rater (pairs), by spread", labelpad=2)
    aM.legend(handles=[Line2D([], [], ls="none", ms=5.0, label="author", **MK_AUTH), Line2D([], [], ls="none", ms=4.2, label="judge", **MK_JUDGE)],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=FS_S, handletextpad=0.2, borderaxespad=0.1, columnspacing=0.9, borderpad=0.1)
    fit_rows(fig, [([aM, aS, aR], [2.2, 1.0, 1.25], [0.2, 0.2])])
    place_titles(fig, [(aM, "a", "Mean score", 4), (aS, "b", "Spread (SD)", 4),
                       (aR, "c", "Correlation with judge", 4)])
    audit(fig, "fig_experts_raters"); save(fig, out, "fig_experts_raters")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--data", default=os.path.join(root, "data", "expert_summary", "figure_data.json"))
    ap.add_argument("--out", default=os.path.join(root, "figures"))
    a = ap.parse_args(); D = json.load(open(a.data)); os.makedirs(a.out, exist_ok=True)
    style.setup(8); plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS_S, "ytick.labelsize": FS_S, "hatch.linewidth": 0.4})

    fig = plt.figure(figsize=(style.TEXTWIDTH, 6.0))
    top = fig.add_gridspec(3, 1, height_ratios=[2.0, 1.75, 1.55], hspace=0.42, left=0.3, right=0.95, top=1.0, bottom=0.0)
    axA = fig.add_subplot(top[0])
    gB = top[1].subgridspec(1, 4, width_ratios=[1.1, 0.62, 0.3, 1.05], wspace=0.08)
    axM = fig.add_subplot(gB[0, 0]); axK = fig.add_subplot(gB[0, 1]); axC = fig.add_subplot(gB[0, 3])
    gC = top[2].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.75)
    axD = fig.add_subplot(gC[0, 0]); axE = fig.add_subplot(gC[0, 1]); axF = fig.add_subplot(gC[0, 2])

    fits, seps, left_in, right_in = panel_trees(axA, D["validity"])
    panel_agreement(axM, axK, D)
    up, same, dn, tot = panel_bands(axC, D)
    model_same, ord_j, ord_e = panel_models(axD, D)
    nm, red = panel_reasons(axE, D)
    var, con = panel_raters(axF, D)
    resid = fit_rows(fig, [([axA], [1], []), ([axM, axK, axC], [1.1, 0.62, 1], [0.1, 0.3]), ([axD, axE, axF], [1, 1, 1], [0.22, 0.22])])
    trees_separators(axA, seps, left_in, right_in)
    place_titles(fig, [(axA, "a", "The authors' check of their own trees", 4), (axM, "b", "Same answer and reference step", 6),
                       (axC, "c", "The same pairs by rubric band", 6), (axD, "d", "The four models", 4),
                       (axE, "e", "Reason for a reduced score", 4), (axF, "f", "The raters, one dot each", 4)])
    hidden = hide_unfit(fig, fits)
    audit(fig, "fig_experts"); save(fig, a.out, "fig_experts")
    fig_raters(D, a.out)

    with open(f"{a.out}/fig_experts_numbers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ROWS[0])); w.writeheader(); w.writerows(ROWS)

    # direction checks for the caption (re-read the caption if one is False)
    A = D["agreement"]; ex = {k: A[k]["point"]["expert"] for k in ("single step", "intermediate", "whole paper")}
    jd = {k: A[k]["point"]["judge"] for k in ex}; kp = {k: A[k]["point"]["kappa"] for k in A}
    V = D["validity"]
    print("source", a.data, "rows", D.get("rows"), f"| row fit residual {resid:.3f} in | segment labels hidden (too narrow):", hidden)
    print("checks: authors higher overall:", A["all"]["point"]["diff"] > 0, "| authors higher at whole paper & intermediate:",
          all(A[k]["point"]["diff"] > 0 for k in ("whole paper", "intermediate")),
          "| authors fall with height:", ex["single step"] > ex["intermediate"] > ex["whole paper"],
          "| judge falls with height:", jd["single step"] > jd["intermediate"] > jd["whole paper"],
          "| kappa single step lowest:", kp["single step"] < min(kp["whole paper"], kp["intermediate"]),
          "| model order same:", model_same, ord_j, ord_e,
          f"| missing share {nm / red:.2f}, wrong share {D['reasons'].get('wrong', 0) / red:.2f}",
          f"| constant raters {len(con)}; r of raters with SD>0.2: {sorted(round(p['r'], 2) for p in var if p['sd'] > 0.2)}",
          f"| bands: author higher {up}, same {same}, judge higher {dn} of {tot}",
          f"| A3 strong {V['A3'].get('strong', 0)}/{sum(V['A3'].values())}, T2 yes {V['T2'].get('yes', 0)}/{sum(V['T2'].values())},",
          f"D3 roughly {V['D3'].get('roughly', 0)}/{sum(V['D3'].values())}")
    print(f"wrote {a.out}/fig_experts.pdf/.png, fig_experts_raters.pdf/.png, fig_experts_numbers.csv ({len(ROWS)} rows)")


if __name__ == "__main__":
    main()
