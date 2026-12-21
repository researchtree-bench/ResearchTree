"""Prepare, judge (synthetically) and score a tiny tree; check the weighted node scores by hand."""
import csv
import json
import math
from pathlib import Path

from researchtree import load_tree
from researchtree.runs import main as runs


def tiny_tree(tmp_path: Path) -> Path:
    leaf = lambda name, w: {"id": name, "name": name, "problem_statement": f"Problem {name}", "solution": f"Solution {name}" * 60, "weight": w,
                            "link_description": "", "status": "atomic", "depth": 2, "parent_id": "c0", "source_paper_id": "0000.00001",
                            "llm_marked_atomic": True, "atomic_reason": "llm_decision", "children": []}
    c0 = {"id": "c0", "name": "c0", "problem_statement": "Problem c0", "solution": "", "weight": 0.75, "link_description": "", "status": "decomposed",
          "depth": 1, "parent_id": "root", "source_paper_id": "0000.00001", "llm_marked_atomic": False, "atomic_reason": None,
          "children": [leaf("c0_0", 0.4), leaf("c0_1", 0.6)]}
    c1 = dict(leaf("c1", 0.25), depth=1, parent_id="root")
    root = {"id": "root", "name": "root", "problem_statement": "Problem root", "solution": "", "weight": 1.0, "link_description": "", "status": "decomposed",
            "depth": 0, "parent_id": None, "source_paper_id": "0000.00001", "llm_marked_atomic": False, "atomic_reason": None, "children": [c0, c1]}
    tree = {"paper_id": "0000.00001", "paper_title": "A tiny paper", "category": "math.CO", "metadata": {}, "root": root,
            "stats": {"total_nodes": 5, "num_leaves": 3, "max_depth": 2}}
    p = tmp_path / "tiny_agentv2.json"; p.write_text(json.dumps(tree)); return p


def test_prepare_and_score(tmp_path):
    tree_path = tiny_tree(tmp_path); run = tmp_path / "run"
    runs(["prepare", "--tree", str(tree_path), "--run-dir", str(run), "--tag", "t"])
    man = json.loads((run / "manifest.json").read_text())
    assert set(man["nodes"]) == {"root", "0", "0_0", "0_1", "1"} and man["num_lineages"] == 3
    assert (run / "nodes" / "0_1" / "problem.md").read_text() == "Problem c0_1"
    solve = json.loads((run / "workflow_args_solve.json").read_text()); assert solve["mode"] == "solve" and solve["nodes"][0]["slug"] == "root"
    # synthetic judgments: score(n, L) = 1 - 0.2 * height of n above the leaf
    for L in man["lineages"]:
        lid = L["lineage_id"]; anc = L["ancestor_slugs"]
        J = {"lineage_id": lid, "judgments": [{"slug": s, "depth": d, "score": round(1 - 0.2 * (len(anc) - 1 - d), 2), "reasoning": ""} for d, s in enumerate(anc)]}
        (run / "_judge" / "lineages" / lid / "judgments_t.json").write_text(json.dumps(J))
    out = tmp_path / "scores.csv"
    runs(["score", "--run-dir", str(run), "--arm", "toy", "--tag", "t", "--tree", str(tree_path), "--out", str(out), "--strict"])
    rows = {r["path"]: r for r in csv.DictReader(open(out))}
    assert set(rows) == {"", "0", "0/0", "0/1", "1"}
    # leaves score themselves; c0 scores 0.8 against both its leaves; the root scores 0.6 against the leaves under c0 and 0.8 against c1,
    # weighted by the as-built path weights 0.75*0.4, 0.75*0.6 and 0.25
    assert float(rows["0/0"]["score"]) == 1.0 and float(rows["1"]["score"]) == 1.0
    assert math.isclose(float(rows["0"]["score"]), 0.8)
    expect = (0.3 * 0.6 + 0.45 * 0.6 + 0.25 * 0.8) / (0.3 + 0.45 + 0.25)
    assert math.isclose(float(rows[""]["score"]), expect, rel_tol=1e-9)
    assert rows[""]["size"] == "3" and rows[""]["height"] == "2" and rows[""]["bin"] == "2" and rows["0"]["depth"] == "1"
    assert load_tree(tree_path).num_leaves == 3


def test_assemble_roundtrip(tmp_path):
    run = tmp_path / "build"; nodes = run / "nodes"
    for slug, d in (("root", {"path": "", "depth": 0, "name": "Main result", "problem_statement": "Show X.", "weight": 1.0, "link_description": "", "atomic": False}),
                    ("0", {"path": "0", "depth": 1, "name": "Lemma", "problem_statement": "Show Y.", "weight": 0.5, "link_description": "part 1", "atomic": True}),
                    ("1", {"path": "1", "depth": 1, "name": "Corollary", "problem_statement": "Deduce Z from Theorem 2.", "weight": 0.5, "link_description": "part 2", "atomic": True})):
        (nodes / slug).mkdir(parents=True); (nodes / slug / "node.json").write_text(json.dumps(d))
        if d["atomic"]: (nodes / slug / "solution.md").write_text("A complete solution. " * 40)
    out = tmp_path / "tree.json"
    runs(["assemble", "--run-dir", str(run), "--paper-id", "0000.00002", "--category", "hep-th", "--title", "T", "--out", str(out)])
    t = load_tree(out)
    assert t.total_nodes == 3 and t.num_leaves == 2 and t.paper_id == "0000.00002" and t.root.children[1].name == "Corollary"
    report = json.loads((run / "assemble_report.json").read_text())
    assert report["forbidden"] and report["forbidden"][0][0] == "1"          # "Theorem 2" is a cross-reference the builder must not make
