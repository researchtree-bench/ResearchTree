"""Prepare, assemble and score ResearchTree runs: the directory layout used by the agent workflows in workflows/.

Building a tree from a paper (workflows/build.js):
    python -m researchtree.runs prepare-build --paper paper.md [--figures <dir>] --run-dir runs/build_<id>
        writes runs/build_<id>/{paper.md, figures/, nodes/, workflow_args_build.json}; run workflows/build.js with
        those args, which writes nodes/<slug>/node.json and, for every leaf, nodes/<slug>/solution.md
    python -m researchtree.runs assemble --run-dir runs/build_<id> --paper-id <arXiv id> --category <cat> \
        [--title "..."] --out data/trees/<cat>/<id>_agentv2.json
        assembles the node files into a tree JSON (schema: researchtree/tree/node.py) and runs structural checks

Evaluating a model on a tree (workflows/eval_split.js, or any harness that writes nodes/<slug>/answer.md):
    python -m researchtree.runs prepare --tree data/trees/<cat>/<id>_agentv2.json --run-dir runs/eval_<id>_<arm> \
        [--paper paper.md] [--solver-model sonnet] [--judge-model sonnet] [--tag judge]
        writes nodes/<slug>/problem.md for every node (the solver sees nothing else), _judge/lineages/<lid>/leaf.json
        for every leaf (its problem, reference solution and the slugs from the root down to it), manifest.json, and
        workflow_args_solve.json / workflow_args_judge.json for workflows/eval_split.js
    python -m researchtree.runs score --run-dir runs/eval_<id>_<arm> --arm <arm> [--tag judge] --out scores.csv [--append]
        reads _judge/lineages/<lid>/judgments_<tag>.json, computes the weighted node score s(n) of every node and
        appends rows in the format of data/node_scores.csv (then: python analysis/measure.py --scores data/node_scores.csv scores.csv)

Slugs: the root is "root"; the i-th child of the root is "<i>"; deeper nodes join the child indices with "_"
("2_0" = first child of the third child of the root). Paths use "/" instead ("2/0"), and "" for the root.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE_CAP = 400
MAX_DEPTH = 6


def slug_of(path: str) -> str:
    return "root" if path == "" else path.replace("/", "_")


def path_of(slug: str) -> str:
    return "" if slug == "root" else slug.replace("_", "/")


def flatten(statement) -> str:
    """Problem statements are strings; older trees may carry a dict with a _text key."""
    if isinstance(statement, str): return statement
    if isinstance(statement, dict):
        parts = [str(statement.get("_text", ""))] + [json.dumps(statement[k], ensure_ascii=False) for k in ("ul", "ol", "li") if k in statement]
        return "\n".join(p for p in parts if p)
    return str(statement)


def load_json_tolerant(path: Path):
    """Judges sometimes write LaTeX like \\uparrow unescaped inside JSON strings; repair invalid escapes instead of failing."""
    s = path.read_text()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return json.loads(re.sub(r'\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})', r"\\\\", s))


def walk(node: dict, path: str = ""):
    """Yield (path, node) for every node of a tree, depth first."""
    yield path, node
    for i, c in enumerate(node.get("children", [])):
        yield from walk(c, f"{path}/{i}" if path else str(i))


def relpath(p: Path) -> str:
    p = p.resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


# ------------------------------------------------------------------------------------------ prepare-build
def prepare_build(a):
    run = Path(a.run_dir); (run / "nodes").mkdir(parents=True, exist_ok=True)
    src = Path(a.paper); stem = src.stem
    text = src.read_text().replace(f"({stem}_figures/", "(figures/")
    (run / "paper.md").write_text(text)
    figs = Path(a.figures) if a.figures else src.with_name(f"{stem}_figures")
    if figs.is_dir(): shutil.copytree(figs, run / "figures", dirs_exist_ok=True)
    args = {"runDir": str(run.resolve()), "maxDepth": a.max_depth, "nodeCap": NODE_CAP, "atomicVariant": "v2"}
    json.dump(args, open(run / "workflow_args_build.json", "w"), indent=1)
    print(f"build run prepared in {run}: paper.md ({len(text)} chars), figures {'copied' if figs.is_dir() else 'none'}\n"
          f"next: run workflows/build.js with the args in {run / 'workflow_args_build.json'}")


# ------------------------------------------------------------------------------------------------ assemble
UNSTATED = re.compile(r"\bthe (known|standard|usual|familiar|well[- ]known|classical) [a-z-]+ (description|construction|formula|identity|expansion|expression|result|relation)\b|\bas is well[- ]known\b|\bit is (well[- ])?known that\b", re.I)
FORBIDDEN = re.compile(r"previous sub-?problem|earlier sub-?problem|\bas before\b|as shown above|\bthe above\b|as mentioned|from the paper|in the previous part|using the same notation as|with the same definitions|as in the parent problem|continuing from|from part \(a\)|the result established earlier|\bwe showed that\b|\bit was proven that\b|Theorem \d|Equation \(?\d|Section \d|Lemma \d|Proposition \d|\bEq\. ?\(?\d", re.I)


def assemble(a):
    run = Path(a.run_dir); nodes = {}
    for f in (run / "nodes").glob("*/node.json"):
        d = json.load(open(f)); sol = f.parent / "solution.md"
        d["solution"] = sol.read_text() if sol.exists() else ""; nodes[f.parent.name] = d
    if "root" not in nodes: raise SystemExit(f"{run}/nodes/root/node.json not found")

    def children_of(slug):
        kids = [s for s in nodes if s != "root" and (s.rsplit("_", 1)[0] if "_" in s else "root") == slug]
        return sorted(kids, key=lambda s: int(s.rsplit("_", 1)[-1]))

    report = {"forbidden": [], "weight_sum": [], "no_solution": [], "short_solution": [], "not_in_paper": [], "unstated_knowledge": []}

    def to_node(slug, parent_id):
        d = nodes[slug]; kids = children_of(slug); nid = str(uuid.uuid4())[:8]; ps = d.get("problem_statement", "")
        if FORBIDDEN.findall(ps): report["forbidden"].append((slug, FORBIDDEN.findall(ps)[:3]))
        if UNSTATED.findall(ps): report["unstated_knowledge"].append((slug, UNSTATED.findall(ps)[:3]))
        if kids:
            ws = sum(nodes[k].get("weight", 0) for k in kids)
            if abs(ws - 1.0) > 0.02: report["weight_sum"].append((slug, round(ws, 3)))
            status = "decomposed"
        else:
            status = "atomic"
            if not d["solution"]: report["no_solution"].append(slug)
            elif len(d["solution"]) < 500: report["short_solution"].append((slug, len(d["solution"])))
            if d["solution"].startswith("STATUS: paper does not contain"): report["not_in_paper"].append(slug)
        return {"id": nid, "name": d.get("name", ""), "problem_statement": ps, "solution": d["solution"], "weight": float(d.get("weight", 1.0)),
                "link_description": d.get("link_description", ""), "status": status, "depth": int(d.get("depth", 0)), "parent_id": parent_id,
                "source_paper_id": a.paper_id, "llm_marked_atomic": bool(d.get("atomic", False)),
                "atomic_reason": "llm_decision" if d.get("atomic") else None, "children": [to_node(k, nid) for k in kids]}

    root = to_node("root", None); allnodes = [n for _, n in walk(root)]; leaves = [n for n in allnodes if not n["children"]]
    depth = max(n["depth"] for n in allnodes)
    tree = {"paper_id": a.paper_id, "paper_title": a.title, "category": a.category,
            "metadata": {"builder": a.builder, "max_depth": depth, "checks": {k: len(v) for k, v in report.items()}},
            "root": root, "stats": {"total_nodes": len(allnodes), "num_leaves": len(leaves), "max_depth": depth}}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); json.dump(tree, open(out, "w"), indent=1, ensure_ascii=False)
    json.dump(report, open(run / "assemble_report.json", "w"), indent=1)
    print(f"tree -> {out}: {len(allnodes)} nodes, {len(leaves)} leaves, depth {depth}")
    print("nodes by depth:", dict(sorted(Counter(n["depth"] for n in allnodes).items())), "| leaves by depth:", dict(sorted(Counter(n["depth"] for n in leaves).items())))
    print(f"forbidden-phrase hits: {len(report['forbidden'])}/{len(allnodes)} nodes; weight-sum violations: {len(report['weight_sum'])}; "
          f"leaves without solution: {len(report['no_solution'])}; short solutions: {len(report['short_solution'])}; not in paper: {len(report['not_in_paper'])}")
    for k in ("forbidden", "weight_sum", "short_solution"):
        for x in report[k][:8]: print(f"   {k}: {x}")


# ------------------------------------------------------------------------------------------------- prepare
def prepare(a):
    tree = json.load(open(a.tree)); pid = tree.get("paper_id", "paper"); root = tree["root"]; run = Path(a.run_dir)
    nodes_by_path = dict(walk(root)); leaves = [p for p, n in nodes_by_path.items() if not n.get("children")]
    valid = [p for p in leaves if "[Solution extraction failed" not in str(nodes_by_path[p].get("solution", ""))]
    (run / "nodes").mkdir(parents=True, exist_ok=True); (run / "_judge" / "lineages").mkdir(parents=True, exist_ok=True)
    if a.paper: shutil.copy(a.paper, run / "_judge" / "paper.md")
    else: (run / "_judge" / "paper.md").write_text(f"(The source paper {pid} was not provided to this run; judge from the leaf problem and its reference solution.)\n")
    nodes, lineages = {}, []
    for k, leaf_path in enumerate(valid):
        chain = [("", 0)] + [("/".join(leaf_path.split("/")[: d + 1]), d + 1) for d in range(len(leaf_path.split("/")))]
        anc = []
        for p, d in chain:
            s = slug_of(p); node = nodes_by_path[p]
            if s not in nodes:
                nd = run / "nodes" / s; (nd / "work").mkdir(parents=True, exist_ok=True)
                (nd / "problem.md").write_text(flatten(node.get("problem_statement")))
                nodes[s] = {"path": p, "depth": d, "name": node.get("name", ""), "weight": node.get("weight", 1.0)}
            anc.append({"slug": s, "path": p, "depth": d, "height_from_leaf": len(chain) - 1 - d})
        leaf = nodes_by_path[leaf_path]; sol = leaf.get("solution", "")
        if isinstance(sol, dict): sol = sol.get("solution", "")
        lid = f"{pid}_L{k:03d}"; ld = run / "_judge" / "lineages" / lid; ld.mkdir(parents=True, exist_ok=True)
        (ld / "leaf.json").write_text(json.dumps({"lineage_id": lid, "leaf_path": leaf_path, "leaf_problem": flatten(leaf.get("problem_statement")),
                                                  "leaf_solution": sol, "ancestors_root_to_leaf": anc}, indent=2, ensure_ascii=False))
        lineages.append({"lineage_id": lid, "leaf_path": leaf_path, "ancestor_slugs": [x["slug"] for x in anc]})
    man = {"paper_id": pid, "category": tree.get("category"), "paper_title": tree.get("paper_title"), "tree_file": relpath(Path(a.tree)),
           "num_lineages": len(lineages), "num_leaves": len(leaves), "num_valid_leaves": len(valid), "unique_nodes": len(nodes),
           "nodes": nodes, "lineages": lineages}
    (run / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False))
    ordered = sorted(nodes, key=lambda s: nodes[s]["depth"])    # big problems first
    solve = {"runDir": str(run.resolve()), "repo": str(ROOT), "tag": a.tag, "mode": "solve", "solverModel": a.solver_model, "pyrun": a.pyrun,
             "lineages": [], "nodes": [{"slug": s} for s in ordered]}
    judge = {"runDir": str(run.resolve()), "repo": str(ROOT), "tag": a.tag, "mode": "judge", "judgeModel": a.judge_model, "nodes": [],
             "lineages": [{"lineage_id": L["lineage_id"], "ancestor_slugs": L["ancestor_slugs"]} for L in lineages]}
    json.dump(solve, open(run / "workflow_args_solve.json", "w"), separators=(",", ":"))
    json.dump(judge, open(run / "workflow_args_judge.json", "w"), separators=(",", ":"))
    by_d = Counter(v["depth"] for v in nodes.values())
    print(f"run: {run}\n{len(nodes)} problems (by depth {dict(sorted(by_d.items()))}), {len(lineages)} lineages (one per atomic step)"
          f"{'' if len(valid) == len(leaves) else f'; {len(leaves) - len(valid)} leaves without a usable reference skipped'}\n"
          f"next: answer every nodes/<slug>/problem.md into nodes/<slug>/answer.md (workflows/eval_split.js with workflow_args_solve.json),\n"
          f"      then judge every lineage (workflow_args_judge.json), then: python -m researchtree.runs score --run-dir {run} --arm <arm> --tag {a.tag}")


# --------------------------------------------------------------------------------------------------- score
def tree_index(tree: dict):
    """Per node path: children paths, as-built weight, depth, height, and the leaves beneath with their path weights."""
    nodes_by_path = dict(walk(tree["root"])); children = {}; weight = {}; depth = {}
    for p, n in nodes_by_path.items():
        children[p] = [f"{p}/{i}" if p else str(i) for i in range(len(n.get("children", [])))]
        weight[p] = float(n.get("weight", 1.0)); depth[p] = int(n.get("depth", 0))
    height = {}

    def h(p):
        height[p] = 0 if not children[p] else 1 + max(h(c) for c in children[p]); return height[p]

    h("")
    below = {}

    def leaves_below(p):
        """{leaf path: product of the as-built weights on the path from p to the leaf}."""
        if p in below: return below[p]
        below[p] = {p: 1.0} if not children[p] else {leaf: weight[c] * w for c in children[p] for leaf, w in leaves_below(c).items()}
        return below[p]

    for p in children: leaves_below(p)
    return children, depth, height, below


def score(a):
    run = Path(a.run_dir); man = json.load(open(run / "manifest.json"))
    tree_file = Path(a.tree) if a.tree else (ROOT / man["tree_file"] if not Path(man["tree_file"]).is_absolute() else Path(man["tree_file"]))
    tree = json.load(open(tree_file)); children, depth, height, below = tree_index(tree)
    node_leaf = {}; judged = 0; missing = []
    for L in man["lineages"]:
        f = run / "_judge" / "lineages" / L["lineage_id"] / f"judgments_{a.tag}.json"
        if not f.exists(): missing.append(L["lineage_id"]); continue
        J = {j["slug"]: float(j["score"]) for j in load_json_tolerant(f)["judgments"]}; judged += 1
        for s in L["ancestor_slugs"]:                      # an ancestor without a judgment counts as an unanswered node: 0
            node_leaf.setdefault(path_of(s), {})[L["leaf_path"]] = J.get(s, 0.0)
    if missing:
        msg = f"{len(missing)} of {len(man['lineages'])} lineages have no judgments_{a.tag}.json (e.g. {missing[0]})"
        if a.strict: raise SystemExit(msg)
        print("WARNING:", msg, "- scoring the judged lineages only")
    if not node_leaf: raise SystemExit("no judgments found")
    weighted = {}
    for p, leaf_scores in node_leaf.items():
        w = below[p]; num = sum(w[leaf] * sc for leaf, sc in leaf_scores.items()); den = sum(w[leaf] for leaf in leaf_scores)
        weighted[p] = {"weighted_score": num / den if den > 0 else 0.0, "depth": depth[p], "num_leaves": len(leaf_scores)}
    json.dump(weighted, open(run / "weighted_node_scores.json", "w"), indent=1)
    header = "paper,paper_index,arm,path,score,size,x,depth,height,bin\n"; out = Path(a.out)
    rows = []
    for p in sorted(weighted, key=lambda p: (depth[p], p)):
        v = weighted[p]; size = v["num_leaves"]
        rows.append(f"{man['paper_id']},{a.paper_index},{a.arm},{p},{v['weighted_score']},{size},{math.log2(size)},{depth[p]},{height[p]},{min(math.ceil(math.log2(size)), 7)}\n")
    if a.append and out.exists(): open(out, "a").write("".join(rows))
    else: out.parent.mkdir(parents=True, exist_ok=True); open(out, "w").write(header + "".join(rows))
    r = weighted[""]["weighted_score"]; full = [weighted[p]["weighted_score"] for p in weighted if not children[p]]
    print(f"{man['paper_id']} {a.arm}: {judged}/{len(man['lineages'])} lineages judged, {len(weighted)} nodes scored; "
          f"whole-paper score {r:.3f}, mean step score {sum(full) / len(full):.3f} -> {out} ({'appended' if a.append and out.exists() else 'written'})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare-build", help="stage a paper for workflows/build.js"); p.add_argument("--paper", required=True, help="paper as markdown (see researchtree/pdf_converter.py)")
    p.add_argument("--figures", help="directory of the paper's figure images (default: <paper stem>_figures next to the paper)"); p.add_argument("--run-dir", required=True)
    p.add_argument("--max-depth", type=int, default=MAX_DEPTH); p.set_defaults(fn=prepare_build)
    p = sub.add_parser("assemble", help="assemble a build run into a tree JSON"); p.add_argument("--run-dir", required=True); p.add_argument("--paper-id", required=True)
    p.add_argument("--category", required=True); p.add_argument("--title", default=""); p.add_argument("--out", required=True); p.add_argument("--builder", default="claude-opus subagents"); p.set_defaults(fn=assemble)
    p = sub.add_parser("prepare", help="stage a tree for a blind evaluation"); p.add_argument("--tree", required=True); p.add_argument("--run-dir", required=True)
    p.add_argument("--paper", help="paper markdown for the judge's _judge/paper.md (terminology and notation only; optional)")
    p.add_argument("--solver-model", default="sonnet"); p.add_argument("--judge-model", default="sonnet"); p.add_argument("--tag", default="judge", help="judgments_<tag>.json")
    p.add_argument("--pyrun", default="workflows/sandbox/pyrun.sh", help="sandboxed Python wrapper (workflows/sandbox/pyrun_linux.sh on Linux)"); p.set_defaults(fn=prepare)
    p = sub.add_parser("score", help="weighted node scores from the judgments of a run"); p.add_argument("--run-dir", required=True); p.add_argument("--arm", required=True, help="model name for the arm column")
    p.add_argument("--tag", default="judge"); p.add_argument("--tree", help="tree JSON (default: the one recorded in manifest.json)"); p.add_argument("--out", required=True, help="CSV in the format of data/node_scores.csv")
    p.add_argument("--append", action="store_true"); p.add_argument("--paper-index", type=int, default=0); p.add_argument("--strict", action="store_true", help="fail if any lineage is unjudged"); p.set_defaults(fn=score)
    a = ap.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
