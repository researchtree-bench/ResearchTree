<p align="center">
  <a href="https://researchtree.online/#video"><img src="assets/banner.gif" width="100%" alt="ResearchTree: how well can AI do research, from a single step to a whole paper?"></a>
</p>
<p align="center"><b>Measuring the research horizon of language models</b></p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.39702"><img src="https://img.shields.io/badge/arXiv-2612.39702-b31b1b.svg" alt="Paper"></a>
  <a href="https://researchtree.online"><img src="https://img.shields.io/badge/Website-researchtree.online-2F7F86" alt="Website"></a>
  <a href="#video"><img src="https://img.shields.io/badge/Video-English%20%C2%B7%20%E4%B8%AD%E6%96%87-193d80" alt="Video"></a>
  <a href="https://huggingface.co/datasets/ResearchTree/ResearchTree"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-ResearchTree-yellow" alt="Dataset"></a>
  <a href="https://discord.gg/Yx5c9HjupA"><img src="https://img.shields.io/badge/Discord-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
</p>

How much of a research paper can a language model reconstruct on its own, from a single step up to the whole paper?
**ResearchTree** turns a paper into a tree of self-contained problems: the main result at the root, atomic steps with
reference solutions taken from the paper at the leaves. The model under test answers every problem blind (the problem
statement only, a Python sandbox, no paper, no tree), and a judge scores each answer against the paper's own derivation
beneath it. Two measurements follow:

- the **research horizon** $H_{50}$: the problem size, in atomic steps, at which a model's expected score falls to one half;
- the **decomposition curve** and its **deficit** $D$: how much of a paper a model recovers as it is given in smaller
  parts, and the share still missed, averaged across decomposition levels.

Trees are built automatically from newly posted papers, so ResearchTree is both a dynamic benchmark, renewed after every
model release, and a training environment.

<p align="center"><img src="assets/fig_hero.png" alt="The research horizon" width="100%"></p>
<p align="center"><sub><b>The research horizon.</b> (a) A real tree built from a 42-step high-energy theory paper; each node is coloured by the weakest model that scores at least 0.7 on it. Weak models succeed only near the leaves; only Claude Opus 5.5 reaches 0.7 on the whole paper. (b) Across all 40 papers, a model's expected score falls with problem size, counted in atomic steps; the size where the fitted curve crosses one half is its research horizon. (c) Research horizon against release date, with 95% intervals from resampling papers. The solid line fits the three most recent leading releases (doubling every 3.9 months); the dotted line adds GPT-5 (9.2 months).</sub></p>

## Key results

40 theoretical papers posted on arXiv in September 2026 (ten each in combinatorics, computational complexity,
statistical mechanics and high-energy theory), 2,065 problems, ten models from two labs, 20,650 answers, 62,540 judgments.

- **Models solve the steps but not the papers.** Posed one atomic step at a time, the papers are almost solved: eight of
  the ten models score above 0.9 on the steps. Posed whole, they are not: even the best model, Claude Opus 5.5, scores
  0.97 on the steps and 0.60 on the whole papers, and most models stay below 0.5.
- **Research horizons from under one step to about 30.** About 32 steps for Opus 5.5, 25 for GPT-6 Astra, 16 to 20 for
  the GPT-5.6 models and Sonnet 5, 10 for GPT-5, 4 for Haiku 4.5 and below one step for GPT-5 nano. Horizons differ
  several-fold between fields: the same model reaches problems about two and a half to six times larger in high-energy
  theory than in combinatorics or complexity. Measured in units of its own horizon, every capable model follows
  approximately the same curve.
- **Fast progress across frontier releases.** Across the three most recent leading releases (GPT-5.6 Sol, GPT-6 Astra,
  Opus 5.5), the horizon has doubled roughly every four months (3.9 months, 95% interval [2.8, 5.5]) and the
  decomposition deficit has halved roughly every eight months (8.3 months, [7.1, 9.8]); measured from GPT-5, the pace is
  about nine and fourteen months.
- **Omission rather than error.** When a model falls short on a whole paper, the judge attributes most of the lost score
  to omitted parts of the derivation rather than errors: no error is identified in about nine tenths of the lost score.
- **Curriculum RL.** Every tree orders graded, paper-grounded problems by size, which suggests a training recipe:
  reinforcement learning that climbs the trees bottom-up, from atomic steps to larger composite problems. Trained on the
  trees of 20 papers, Qwen3.5-9B gains +0.100 on the composite problems of 22 unseen papers under the reward judge,
  against +0.054 for standard mixed-batch RL with the same data and budget; it stays ahead under an independent Sonnet 5
  judge and improves outside research benchmarks (PRL-Bench, HARDMath2, RealMath).
- **Checked by the papers' authors.** 22 authors across 20 of the 40 papers rated their own trees and graded blinded
  model answers (783 scored pairs). They find 91% of sub-problem statements faithful and well posed and 90% of reference
  solutions correct; they score somewhat higher than the judge and agree with it on the model ranking, the drop from
  steps to whole papers and omission as the main cause of lost credit.

| Model | Released | Whole paper $R_\mathrm{root}$ | Steps $R_\mathrm{full}$ | Horizon $H_{50}$ [95%&nbsp;CI] | Deficit $D$ [95%&nbsp;CI] |
|---|---:|---:|---:|---:|---:|
| Claude&nbsp;Opus&nbsp;5.5 | 2026-09 | 0.60 | 0.97 | 32.2 [23.1, 47.6] | 0.12 [0.10, 0.13] |
| GPT-6 Astra | 2026-09 | 0.52 | 0.97 | 25.1 [19.5, 32.7] | 0.13 [0.12, 0.15] |
| GPT-5.6 Sol | 2026-07 | 0.50 | 0.97 | 20.1 [16.1, 25.4] | 0.15 [0.13, 0.16] |
| Claude&nbsp;Sonnet&nbsp;5 | 2026-06 | 0.46 | 0.96 | 16.5 [13.0, 21.7] | 0.17 [0.15, 0.19] |
| GPT-5.6 Luna | 2026-07 | 0.46 | 0.96 | 16.7 [13.5, 21.4] | 0.17 [0.15, 0.18] |
| GPT-5.6 Terra | 2026-07 | 0.44 | 0.96 | 15.8 [12.7, 19.5] | 0.17 [0.16, 0.19] |
| GPT-5 | 2025-08 | 0.36 | 0.93 | 10.2 [8.4, 12.6] | 0.24 [0.22, 0.27] |
| GPT-5 mini | 2025-08 | 0.34 | 0.92 | 9.6 [7.9, 11.9] | 0.25 [0.22, 0.27] |
| Claude&nbsp;Haiku&nbsp;4.5 | 2025-10 | 0.25 | 0.76 | 4.0 [3.5, 4.7] | 0.42 [0.39, 0.45] |
| GPT-5 nano | 2025-08 | 0.13 | 0.47 | 0.8 [0.6, 1.0] | 0.65 [0.62, 0.69] |

Means over the 40 papers; intervals from resampling papers. Every number in this table is recomputed from the released
files by `python analysis/measure.py`. Each model ran in its lab's agent harness (Claude Code for Claude models, Codex for
OpenAI models at high reasoning effort) with a Python sandbox and no web search; Claude Sonnet 5 judged all answers.
The [website](https://researchtree.online/#explore) lets you explore example trees and compare the models node by node.

## Video

A seven-minute walk through the method, the two measurements, the authors' check and Curriculum RL, in English and in
Mandarin, with subtitles.

<table>
  <tr>
    <td width="50%"><a href="https://researchtree.online/#video"><img src="assets/video_en.jpg" alt="Watch the video in English (7:19)"></a></td>
    <td width="50%"><a href="https://researchtree.online/?lang=zh#video"><img src="assets/video_zh.jpg" alt="观看中文视频（7:50）"></a></td>
  </tr>
  <tr>
    <td align="center"><b>English</b> · 7:19 · <a href="https://github.com/researchtree-bench/ResearchTree/releases/download/v1.0.0/researchtree_video_en.mp4">MP4</a> · <a href="https://github.com/researchtree-bench/ResearchTree/releases/download/v1.0.0/researchtree_video_en.vtt">subtitles</a></td>
    <td align="center"><b>中文</b> · 7:50 · <a href="https://github.com/researchtree-bench/ResearchTree/releases/download/v1.0.0/researchtree_video_zh.mp4">MP4</a> · <a href="https://github.com/researchtree-bench/ResearchTree/releases/download/v1.0.0/researchtree_video_zh.vtt">字幕</a></td>
  </tr>
</table>

## What is in this repository

```text
├── data/
│   ├── manifest.json              the 40 papers: arXiv id, category, title, tree size
│   ├── trees/<category>/          40 problem trees (2,065 problems, 1,412 atomic steps with reference solutions)
│   ├── node_scores.csv            weighted node score of all 10 models on all 2,065 problems (20,650 rows)
│   └── expert_summary/            aggregate results of the author study (no individual ratings)
├── analysis/
│   ├── measure.py                 Table 1, research horizons, decomposition deficits and release trends
│   ├── figures.py                 the two measurement figures from the recomputed results
│   ├── fig_experts.py             the author-study figure from the aggregate file
│   └── rt.py, style.py            shared definitions (fits, decomposition curves, model table, colours)
├── workflows/
│   ├── build.js                   builder: root problem, recursive decomposition, leaf reference solutions
│   ├── eval_split.js, eval.js     blind solver per problem and judge per lineage (the prompts of the paper)
│   ├── eval_notool.js, qa.js      no-tool control arm; self-containment and judge-consistency checks
│   └── sandbox/                   the network-free Python sandbox given to the solver (macOS and Linux)
├── researchtree/
│   ├── runs.py                    prepare, assemble and score runs (the layout used by the workflows)
│   ├── tree/                      tree schema (node.py), loading and saving, API-based builder
│   ├── evaluation/                API-based judge with the same rubric
│   └── arxiv_fetcher.py, paper_filter.py, pdf_converter.py    finding and converting new papers
├── tests/                         data consistency, headline numbers, run tooling
└── assets/                        hero figure, banner, video thumbnails and logo
```

The workflows in `workflows/` are the scripts that produced the paper's trees, answers and judgments, with their prompts
verbatim; they run under the Workflow tool of [Claude Code](https://claude.com/claude-code), which spawns one subagent
per problem or lineage. The `researchtree` package has no dependency on it: it stages runs, assembles trees and scores
judgments written by any harness.

## Quickstart

```bash
git clone https://github.com/researchtree-bench/ResearchTree.git && cd ResearchTree
uv venv && source .venv/bin/activate && uv pip install -e ".[dev]"      # or: pip install -e ".[dev]"
```

### Read a tree

```python
from researchtree import load_tree

tree = load_tree("data/trees/math.CO/2609.15071_agentv2.json")
print(tree.summary())                      # paper, 28 problems, 19 atomic steps, depth 3, and the tree itself
print(tree.root.problem_statement[:500])   # the whole paper posed as one problem
leaf = tree.get_leaves()[0]
print(leaf.problem_statement[:300])        # an atomic step...
print(leaf.solution[:300])                 # ...and its reference solution, taken from the paper
```

### Reproduce the paper's numbers and figures

```bash
python analysis/measure.py        # Table 1, horizons by field, deficits, release trends -> results/{summary.json,ladder.md}
python analysis/figures.py        # -> figures/fig_size.{pdf,png}, figures/fig_decomp.{pdf,png}
python analysis/fig_experts.py    # -> figures/fig_experts.{pdf,png} (the author study)
pytest                            # the released files agree with each other and with the paper's headline numbers
```

`analysis/measure.py` fits the same models as the paper: a logistic curve of node score on log problem size for the horizon, and
deepest-first merges of each tree (ten random tie-breaking orders) for the decomposition curve. Point estimates match
Table 1 exactly, and the intervals of $H_{50}$ and $D$ use the paper's bootstrap seeds (`--boot 0` skips the bootstraps
and runs in a few seconds; the default takes a few minutes on several cores).

### Evaluate a new model on the 40 trees

A model is placed on the ladder by answering all 2,065 problems blind and being judged with the released judge prompt.

```bash
# 1. stage one run directory per paper: nodes/<slug>/problem.md for every problem, _judge/lineages/ for every atomic step
for t in data/trees/*/*.json; do
  id=$(basename "$t" _agentv2.json)
  python -m researchtree.runs prepare --tree "$t" --run-dir "runs/eval_${id}_mymodel" --tag judge
done
# 2. solve: every problem answered from its statement alone, into nodes/<slug>/answer.md
#    (with Claude Code: run the Workflow tool with scriptPath workflows/eval_split.js and the args in
#    runs/eval_<id>_mymodel/workflow_args_solve.json; any other harness works if it uses the same prompt,
#    SOLVER_INSTR_T in workflows/eval_split.js, with a Python sandbox and no web search)
# 3. judge: one judge call per lineage, scoring every answer from the root to the leaf against the leaf's reference
#    solution, into _judge/lineages/<id>/judgments_judge.json (workflow_args_judge.json; judge prompt JUDGE_INSTR)
# 4. score and place on the ladder next to the ten models of the paper
for d in runs/eval_*_mymodel; do
  python -m researchtree.runs score --run-dir "$d" --arm mymodel --tag judge --out results/mymodel_scores.csv --append
done
python analysis/measure.py --scores data/node_scores.csv results/mymodel_scores.csv
```

The judge of the paper is Claude Sonnet 5; `prepare --judge-model` and `--solver-model` set the model ids written into
the workflow arguments. `score` computes the weighted node score of every problem, $s(n) = \sum_L w(n \to L)\,\mathrm{score}(n, L) / \sum_L w(n \to L)$
over the atomic steps $L$ beneath it, and writes rows in the format of `data/node_scores.csv`.

### Build a tree from a new paper

```python
from researchtree.arxiv_fetcher import fetch_papers        # arXiv listing by category and date range
from researchtree.paper_filter import run_pipeline_sync     # two-stage LLM filter: abstract screen, then a full-text check
from researchtree.pdf_converter import convert_pdf          # PDF to markdown with figures (DATALAB_API_KEY)

results = run_pipeline_sync("math.CO", "2026-09-01", "2026-09-30", max_papers=200, target_count=10, output_dir="runs/filtered")
convert_pdf("runs/filtered/math.CO/papers/2609.15071.pdf", output_dir="runs/papers/2609.15071")   # -> paper.md, images/
```

```bash
python -m researchtree.runs prepare-build --paper runs/papers/2609.15071/paper.md --figures runs/papers/2609.15071/images \
    --run-dir runs/build_2609.15071
# build the tree: with Claude Code, run the Workflow tool with scriptPath workflows/build.js and the args in
# runs/build_2609.15071/workflow_args_build.json (Claude Opus 5.5 subagents: root, recursive decomposition to depth 6,
# reference solutions for every leaf; $7-$102 per paper at list prices, median $23)
python -m researchtree.runs assemble --run-dir runs/build_2609.15071 --paper-id 2609.15071 --category math.CO \
    --title "The Komlós conjecture for complex discrepancy" --out data/trees/math.CO/2609.15071_agentv2.json
```

The paper filter and the API-based builder (`researchtree.tree.TreeBuilder`) use `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`.
To refresh the benchmark after a model's training cutoff without losing comparability, build trees from newly posted
papers and evaluate at least one shared reference model on both the old and the new set.

## The dataset

**Trees** (`data/trees/<category>/<arXiv id>_agentv2.json`). One JSON per paper in the schema of
`researchtree/tree/node.py`: `paper_id`, `paper_title`, `category`, `stats`, and a `root` node whose children nest
recursively. Each node has a `name`, a self-contained `problem_statement` (Markdown with LaTeX), an importance `weight`
(siblings sum to one), a `link_description` of how it contributes to its parent, `depth`, and, for atomic steps, a
`solution` extracted from the paper with inferred steps marked. 38 trees were built by Claude Opus 5.5; two
(2609.15133, 2609.10859) come from an earlier builder run with Claude Opus 5 calls and were kept because their
evaluations were complete. In one tree (2609.16164) three sibling groups have weights summing to 1.15 to 1.25 rather
than one; node scores use the weights as built, while the step score and the decomposition curve rescale each group,
as in the paper.

**Node scores** (`data/node_scores.csv`, 20,650 rows = 2,065 problems x 10 models). Columns: `paper`, `paper_index`
(an internal paper index), `arm` (model), `path` (child indices from the root joined by `/`; empty for the root),
`score` (the weighted node score $s(n)$ in [0, 1]), `size` (atomic steps beneath the node), `x` ($\log_2$ size),
`depth`, `height`, and `bin` (size bin). Model ids: `opus` (Claude Opus 5.5), `gpt-6-astra`, `gpt-5.6-sol`,
`gpt-5.6-terra`, `gpt-5.6-luna`, `sonnet` (Claude Sonnet 5), `gpt-5`, `gpt-5-mini`, `haiku` (Claude Haiku 4.5),
`gpt-5-nano`.

**Author study** (`data/expert_summary/`). The aggregate numbers behind the appendix figure: form answers per question,
agreement with the judge by problem level, score bands, reasons for reduced scores, and per-rater spread; no names,
access codes or paper ids.

**Answers and judgments.** The 20,650 model answers and 62,540 judgments (with the judge's rationales) are released as a
dataset on Hugging Face: [ResearchTree/ResearchTree](https://huggingface.co/datasets/ResearchTree/ResearchTree).

Source papers remain subject to their own arXiv licences; the trees contain problems and reference solutions derived
from them, not the papers' text.

## Citation

```bibtex
@article{zhang2026researchtree,
  title   = {ResearchTree: Measuring the Research Horizon of Language Models},
  author  = {Zhang, Zechen and Ding, Yikun and Wang, Junkai and Hong, Junyuan and Guo, Jinen and Peng, Jingjia and Dersy, Aur{\'e}lien and Akimoto, Takuma and Apers, Fien and Azgor, Sk Ruhul and Crisanti, Andrea and Ertugrul, Emine and Hong, Zhen-Mu and Koide, Tomoi and Lanzinger, Matthias and Li, Yao and Nieto Garc{\'i}a, Juan Miguel and Paoluzzi, Matteo and Sandev, Trifce and Tu, Zhanchun and Vinciguerra, Antoine and Wei, Pengcheng and Wu, Kewen and Ye, Yilin and Zheng, Xin and Zhong, Yan and Zhou, Hong and Wang, Dianzhuo and Schwartz, Matthew D.},
  journal = {arXiv preprint arXiv:2612.39702},
  year    = {2026},
  url     = {https://researchtree.online}
}
```

Core team and advisors: Zechen Zhang, Yikun Ding, Junkai Wang, Junyuan Hong, Jinen Guo, Jingjia Peng, Aurélien Dersy, Dianzhuo Wang and Matthew D. Schwartz. The
twenty source-paper authors listed between them audited the trees and reference solutions of their own papers and graded
blinded model answers.

## License and contact

Code and data are released under the [Apache License 2.0](LICENSE). Corresponding authors: Zechen Zhang
(zechen_zhang@g.harvard.edu), Dianzhuo Wang (johnwang@g.harvard.edu) and Matthew D. Schwartz
(schwartz@g.harvard.edu). To propose a paper, contribute a tree or submit a model, see [CONTRIBUTING.md](CONTRIBUTING.md)
and [researchtree.online](https://researchtree.online). Questions and discussion are welcome on [Discord](https://discord.gg/Yx5c9HjupA).
