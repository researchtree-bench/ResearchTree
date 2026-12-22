# Contributing to ResearchTree

ResearchTree is a dynamic benchmark: it grows by adding papers, trees and model evaluations. The project
page, https://researchtree.online, has the current leaderboard, the interactive trees and the contact form. Questions
and discussion are welcome on the [Discord server](https://discord.gg/Yx5c9HjupA).

## Propose a paper

Any paper whose main result is established by a written derivation can become a tree. Theoretical papers
are the cheapest to evaluate (every step needs only a Python sandbox), and papers posted after a model's
training cutoff are the most informative. Open an issue titled `Paper: <arXiv id>` with the arXiv link,
the field, and one sentence on why the paper suits the benchmark, or submit it through the website.

## Contribute a tree

1. Convert the paper to markdown (`researchtree/pdf_converter.py`) and stage it:
   `python -m researchtree.runs prepare-build --paper <id>.md --run-dir runs/build_<id>`.
2. Build the tree with `workflows/build.js` (the builder prompts are verbatim those of the paper) and
   assemble it: `python -m researchtree.runs assemble --run-dir runs/build_<id> --paper-id <id>
   --category <cat> --title "..." --out data/trees/<cat>/<id>_agentv2.json`.
3. Check the assembly report (forbidden cross-references, sibling weights, short or missing solutions)
   and, if you can, run `workflows/qa.js` on an evaluation run of the tree.
4. Open a pull request with the tree JSON and a new entry in `data/manifest.json`. Say which builder
   model and which version of the workflow you used. Trees stay as built: a tree that is already
   evaluated is never edited, so that every model keeps answering the same problems.

## Evaluate a model

Prepare a run for each of the 40 trees (`python -m researchtree.runs prepare`), have the model answer
every problem blind (its problem statement only, a Python sandbox, no web search), judge every lineage
with the released judge prompt, and score the runs (`python -m researchtree.runs score`). A model is
placed on the ladder only with all 40 trees answered. Open a pull request with the node-score CSV, the
model identifier, harness, reasoning settings and date, and the judge model; keep the answers and
judgments so that they can be added to the dataset on Hugging Face.

## Report a problem with a tree or a judgment

Open an issue with the paper id and the node path or lineage id. Authors of a source paper who want to
check their own tree can ask for the rating form used in the paper's author study.

## Code

- `pip install -e ".[dev]"`, then `pytest` and `ruff check .` before a pull request.
- Keep the analysis scripts reproducible from the released files only (no private inputs, no absolute paths).
- Prompts in `workflows/` are the ones used in the paper; propose changes to them as new workflow files
  rather than edits, so that results stay comparable.
