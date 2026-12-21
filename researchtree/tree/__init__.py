"""Problem trees: the schema (node.py), loading and saving, and the API-based builder (builder.py).

`load_tree` and `save_tree` need no LLM dependencies; `TreeBuilder` is imported lazily.
"""
from .node import NodeStatus, ProblemNode, ProblemTree, load_tree, save_tree

__all__ = ["ProblemNode", "ProblemTree", "NodeStatus", "TreeBuilder", "DecompositionMode", "save_tree", "load_tree"]


def __getattr__(name):
    if name in ("TreeBuilder", "DecompositionMode"):
        from . import builder
        return getattr(builder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
