"""ResearchTree: measuring the research horizon of language models.

    from researchtree import load_tree
    tree = load_tree("data/trees/math.CO/2609.15071_agentv2.json")
    print(tree.summary())

Modules: tree (schema, API-based builder), runs (prepare, assemble and score agent runs), evaluation (API-based
judge), arxiv_fetcher, paper_filter and pdf_converter (finding and converting new papers).
"""
from .tree.node import NodeStatus, ProblemNode, ProblemTree, load_tree, save_tree

__version__ = "1.0.0"
__all__ = ["NodeStatus", "ProblemNode", "ProblemTree", "load_tree", "save_tree", "__version__"]
