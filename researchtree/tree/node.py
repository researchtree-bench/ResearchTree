"""
Node structure for problem decomposition trees.

Each node represents a self-contained problem that can be decomposed
into subproblems or solved directly if atomic.
"""

import json
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional, Union


class NodeStatus(Enum):
    """Status of a node in the decomposition process."""
    PENDING = "pending"          # Not yet processed
    DECOMPOSED = "decomposed"    # Has children
    ATOMIC = "atomic"            # Terminal node (leaf)
    SOLVED = "solved"            # Solution extracted


@dataclass
class ProblemNode:
    """
    A node in the problem decomposition tree.

    Each node contains a self-contained problem statement that:
    - Is understandable without access to the source paper
    - Includes all necessary definitions and context
    - Can be solved independently

    Attributes:
        id: Unique identifier for the node
        name: Brief descriptive title (e.g., "Establish base case", "Derive partition function")
        problem_statement: Complete, self-contained problem description
        solution: The paper's solution (extracted for leaf nodes)
        weight: Importance weight from parent (0-1, children sum to 1)
        link_description: How this subproblem relates to its parent
        status: Current status in decomposition process
        depth: Depth in the tree (root = 0)
        parent_id: ID of parent node (None for root)
        children: List of child nodes
    """

    # Core identity
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""

    # Problem definition (must be self-contained)
    problem_statement: str = ""

    # Solution (filled for leaf nodes)
    solution: str = ""

    # Relationship to parent
    weight: float = 1.0  # Importance weight (0-1)
    link_description: str = ""  # How this relates to parent

    # Tree structure
    status: NodeStatus = NodeStatus.PENDING
    depth: int = 0
    parent_id: Optional[str] = None
    children: List["ProblemNode"] = field(default_factory=list)

    # Metadata
    source_paper_id: str = ""  # arXiv ID of source paper

    # Atomicity tracking (separate from status)
    llm_marked_atomic: Optional[bool] = None  # LLM's original atomicity determination
    atomic_reason: Optional[str] = None  # Why node is atomic: "llm_decision", "max_depth", "parse_failure", "no_children"

    @property
    def is_leaf(self) -> bool:
        """Check if this is a leaf node (no children)."""
        return len(self.children) == 0

    @property
    def is_atomic(self) -> bool:
        """Check if this node is marked as atomic (terminal)."""
        return self.status == NodeStatus.ATOMIC

    @property
    def is_root(self) -> bool:
        """Check if this is the root node."""
        return self.parent_id is None

    @property
    def num_descendants(self) -> int:
        """Count total number of descendant nodes."""
        count = len(self.children)
        for child in self.children:
            count += child.num_descendants
        return count

    def add_child(self, child: "ProblemNode") -> None:
        """Add a child node and set up parent-child relationship."""
        child.parent_id = self.id
        child.depth = self.depth + 1
        child.source_paper_id = self.source_paper_id
        self.children.append(child)

    def get_all_leaves(self) -> List["ProblemNode"]:
        """Get all leaf nodes in the subtree rooted at this node."""
        if self.is_leaf:
            return [self]
        leaves = []
        for child in self.children:
            leaves.extend(child.get_all_leaves())
        return leaves

    def get_all_nodes(self) -> List["ProblemNode"]:
        """Get all nodes in the subtree rooted at this node."""
        nodes = [self]
        for child in self.children:
            nodes.extend(child.get_all_nodes())
        return nodes

    def to_dict(self) -> dict:
        """Convert node to dictionary for serialization."""
        return {
            "id": self.id,
            "name": self.name,
            "problem_statement": self.problem_statement,
            "solution": self.solution,
            "weight": self.weight,
            "link_description": self.link_description,
            "status": self.status.value,
            "depth": self.depth,
            "parent_id": self.parent_id,
            "source_paper_id": self.source_paper_id,
            "llm_marked_atomic": self.llm_marked_atomic,
            "atomic_reason": self.atomic_reason,
            "children": [child.to_dict() for child in self.children],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ProblemNode":
        """Create node from dictionary."""
        children_data = data.pop("children", [])
        data["status"] = NodeStatus(data["status"])
        node = cls(**data)
        for child_data in children_data:
            child = cls.from_dict(child_data)
            node.children.append(child)
        return node

    def __repr__(self) -> str:
        status_icon = {
            NodeStatus.PENDING: "⏳",
            NodeStatus.DECOMPOSED: "🔀",
            NodeStatus.ATOMIC: "🔹",
            NodeStatus.SOLVED: "✅",
        }
        icon = status_icon.get(self.status, "?")
        return f"{icon} [{self.depth}] {self.name} (w={self.weight:.2f}, {len(self.children)} children)"

    def print_tree(self, indent: int = 0) -> str:
        """Pretty print the tree structure."""
        lines = []
        prefix = "  " * indent
        lines.append(f"{prefix}{self!r}")
        for child in self.children:
            lines.append(child.print_tree(indent + 1))
        return "\n".join(lines)


@dataclass
class ProblemTree:
    """
    A complete problem decomposition tree for a paper.

    Attributes:
        root: The root node containing the main research problem
        paper_id: arXiv ID of the source paper
        paper_title: Title of the source paper
        category: arXiv category (e.g., "hep-th", "cs.CC")
        metadata: Additional metadata about the decomposition
    """

    root: ProblemNode
    paper_id: str = ""
    paper_title: str = ""
    category: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def total_nodes(self) -> int:
        """Total number of nodes in the tree."""
        return 1 + self.root.num_descendants

    @property
    def num_leaves(self) -> int:
        """Number of leaf nodes."""
        return len(self.root.get_all_leaves())

    @property
    def max_depth(self) -> int:
        """Maximum depth of the tree."""
        all_nodes = self.root.get_all_nodes()
        return max(node.depth for node in all_nodes)

    def get_leaves(self) -> List[ProblemNode]:
        """Get all leaf nodes."""
        return self.root.get_all_leaves()

    def get_nodes_at_depth(self, depth: int) -> List[ProblemNode]:
        """Get all nodes at a specific depth."""
        return [n for n in self.root.get_all_nodes() if n.depth == depth]

    def to_dict(self) -> dict:
        """Convert tree to dictionary for serialization."""
        return {
            "paper_id": self.paper_id,
            "paper_title": self.paper_title,
            "category": self.category,
            "metadata": self.metadata,
            "root": self.root.to_dict(),
            "stats": {
                "total_nodes": self.total_nodes,
                "num_leaves": self.num_leaves,
                "max_depth": self.max_depth,
            }
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ProblemTree":
        """Create tree from dictionary."""
        root = ProblemNode.from_dict(data["root"])
        return cls(
            root=root,
            paper_id=data.get("paper_id", ""),
            paper_title=data.get("paper_title", ""),
            category=data.get("category", ""),
            metadata=data.get("metadata", {}),
        )

    def summary(self) -> str:
        """Get a summary of the tree structure."""
        lines = [
            f"Paper: {self.paper_title} ({self.paper_id})",
            f"Category: {self.category}",
            f"Total nodes: {self.total_nodes}",
            f"Leaf nodes: {self.num_leaves}",
            f"Max depth: {self.max_depth}",
            "",
            "Tree structure:",
            self.root.print_tree(),
        ]
        return "\n".join(lines)


def save_tree(tree: ProblemTree, output_path: Union[str, Path]) -> None:
    """Save a tree to a JSON file (the format of data/trees/)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(tree.to_dict(), f, indent=2)


def load_tree(input_path: Union[str, Path]) -> ProblemTree:
    """Load a tree from a JSON file (the format of data/trees/)."""
    with open(input_path) as f:
        data = json.load(f)
    return ProblemTree.from_dict(data)
