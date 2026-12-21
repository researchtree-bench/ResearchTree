"""
TreeBuilder for decomposing theoretical papers into problem trees (API-based builder).

The 40 released trees were built by the agent workflow in workflows/build.js (Claude Opus 5.5
subagents) and assembled with `python -m researchtree.runs assemble`; this module is the earlier
API-only builder, kept because it produces the same tree schema (researchtree/tree/node.py).

Supports two modes:
- Fixed depth: Decompose until a specified depth is reached
- Adaptive: LLM decides when nodes are atomic (natural termination)

Features:
- Rate limiting with semaphore-based concurrency control
- Exponential backoff retry for API errors
- BFS processing for controlled parallel decomposition
- Progress checkpointing for resume capability
"""

import asyncio
import logging
import re
import xml.etree.ElementTree as ET
from enum import Enum
from pathlib import Path
from typing import List, Optional

from .node import ProblemNode, ProblemTree, NodeStatus, load_tree, save_tree  # noqa: F401

# Import UsageStats - try relative first, fall back to absolute for script compatibility
try:
    from ..llm_client import UsageStats
except ImportError:
    from llm_client import UsageStats

logger = logging.getLogger(__name__)


# =============================================================================
# XML PARSING HELPERS
# =============================================================================

def _escape_xml_content(text: str) -> str:
    """
    Escape invalid XML characters in tag content while preserving XML structure.

    Handles LaTeX with <, >, & characters that break XML parsing.
    """
    # Process text to escape special chars inside tag content
    # Strategy: Find content between tags and escape special chars there

    def escape_content(match):
        """Escape content between > and <"""
        content = match.group(1)
        # Escape & first (but not already escaped entities)
        content = re.sub(r'&(?!(?:amp|lt|gt|quot|apos);)', '&amp;', content)
        # Escape < and > that aren't part of tags
        content = content.replace('<', '&lt;').replace('>', '&gt;')
        return f">{content}<"

    # Match content between > and < (tag content)
    escaped = re.sub(r'>([^<]+)<', escape_content, text)
    return escaped


def parse_xml_response(response: str, root_tag: str) -> dict:
    """
    Parse XML response from LLM, handling common issues.

    Args:
        response: Raw LLM response (may include markdown code blocks)
        root_tag: Expected root tag name (e.g., 'root', 'decomposition', 'solution')

    Returns:
        dict with parsed content or {"error": ...} on failure
    """
    text = response.strip()

    # Handle empty response
    if not text:
        return {"error": "Empty response"}

    # Remove markdown code blocks if present
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    # Try to extract just the XML part (in case there's extra text)
    start_tag = f"<{root_tag}"
    end_tag = f"</{root_tag}>"

    start_idx = text.find(start_tag)
    end_idx = text.rfind(end_tag)

    if start_idx != -1 and end_idx != -1:
        text = text[start_idx:end_idx + len(end_tag)]

    # Try parsing as-is first
    try:
        root = ET.fromstring(text)
        return _xml_to_dict(root)
    except ET.ParseError:
        logger.debug("XML parse failed, trying escaped content...")

    # Try with escaped content (handles LaTeX <, >, & in content)
    try:
        escaped_text = _escape_xml_content(text)
        root = ET.fromstring(escaped_text)
        logger.info("XML parsed successfully after escaping content")
        return _xml_to_dict(root)
    except ET.ParseError as e:
        logger.warning(f"XML parse error even after escaping: {e}")
        logger.warning(f"Response preview: {text[:500]}")
        # Fall back to regex extraction
        result = _regex_extract_xml(text, root_tag)
        if "error" not in result:
            result["_parsing_method"] = "regex_fallback"
            logger.warning(f"Used regex fallback for {root_tag} parsing")
        else:
            logger.error(f"PARSING FAILED for {root_tag}: {result.get('error')}")
        return result


def _xml_to_dict(element: ET.Element) -> dict:
    """Convert XML element to dictionary."""
    result = {}

    # Handle text content
    if element.text and element.text.strip():
        text = element.text.strip()
        # If no children, this is a leaf node with text content
        if len(element) == 0:
            return text
        result["_text"] = text

    # Handle children
    for child in element:
        child_data = _xml_to_dict(child)
        tag = child.tag

        # Handle multiple children with same tag (make list)
        if tag in result:
            if not isinstance(result[tag], list):
                result[tag] = [result[tag]]
            result[tag].append(child_data)
        else:
            result[tag] = child_data

    return result


def _regex_extract_xml(text: str, root_tag: str) -> dict:
    """
    Fallback regex extraction when XML parsing fails.

    Handles cases where LaTeX content breaks XML structure.
    """
    if root_tag == "decomposition":
        return _regex_extract_decomposition(text)
    elif root_tag == "root":
        return _regex_extract_root(text)
    elif root_tag == "solution":
        return _regex_extract_solution(text)
    return {"error": f"Unknown root tag: {root_tag}"}


def _regex_extract_root(text: str) -> dict:
    """Extract root node fields using regex."""
    name_match = re.search(r'<name>\s*(.*?)\s*</name>', text, re.DOTALL)
    ps_match = re.search(r'<problem_statement>\s*(.*?)\s*</problem_statement>', text, re.DOTALL)

    if name_match and ps_match:
        return {
            "name": name_match.group(1).strip(),
            "problem_statement": ps_match.group(1).strip(),
        }
    return {"error": "Could not extract root fields with regex"}


def _regex_extract_solution(text: str) -> dict:
    """Extract solution content using regex."""
    # Try to find content between <solution> tags
    match = re.search(r'<solution>\s*(.*?)\s*</solution>', text, re.DOTALL)
    if match:
        return {"solution": match.group(1).strip()}
    return {"error": "Could not extract solution with regex"}


def _regex_extract_decomposition(text: str) -> dict:
    """Extract subproblems using regex when XML parsing fails."""
    subproblems = []

    # Find all subproblem blocks
    sp_pattern = r'<subproblem>(.*?)</subproblem>'
    for sp_match in re.finditer(sp_pattern, text, re.DOTALL):
        sp_text = sp_match.group(1)

        # Extract fields from each subproblem
        name_match = re.search(r'<name>\s*(.*?)\s*</name>', sp_text, re.DOTALL)
        ps_match = re.search(r'<problem_statement>\s*(.*?)\s*</problem_statement>', sp_text, re.DOTALL)
        weight_match = re.search(r'<weight>\s*([\d.]+)\s*</weight>', sp_text)
        link_match = re.search(r'<link_description>\s*(.*?)\s*</link_description>', sp_text, re.DOTALL)
        atomic_match = re.search(r'<atomic>\s*(true|false)\s*</atomic>', sp_text, re.IGNORECASE)

        if name_match and ps_match:
            weight = 0.25
            if weight_match:
                try:
                    weight = float(weight_match.group(1))
                except ValueError:
                    pass

            is_atomic = False
            if atomic_match:
                is_atomic = atomic_match.group(1).lower() == "true"

            subproblems.append({
                "name": name_match.group(1).strip(),
                "problem_statement": ps_match.group(1).strip(),
                "weight": weight,
                "link_description": link_match.group(1).strip() if link_match else "",
                "is_atomic": is_atomic,
            })

    if subproblems:
        logger.info(f"Regex fallback extracted {len(subproblems)} subproblems")
        return {"subproblems": subproblems}

    return {"error": "Could not extract subproblems with regex"}


def parse_root_xml(response: str) -> dict:
    """Parse root node creation XML response."""
    data = parse_xml_response(response, "root")
    if "error" in data:
        return data
    return {
        "name": data.get("name", ""),
        "problem_statement": data.get("problem_statement", ""),
    }


def parse_decomposition_xml(response: str) -> dict:
    """Parse decomposition XML response."""
    data = parse_xml_response(response, "decomposition")
    if "error" in data:
        return data

    # If regex fallback was used, it already returns {"subproblems": [...]}
    if "subproblems" in data:
        result = {"subproblems": data["subproblems"]}
        if "_parsing_method" in data:
            result["_parsing_method"] = data["_parsing_method"]
        return result

    subproblems = []
    sp_data = data.get("subproblem", [])

    # Ensure it's a list
    if isinstance(sp_data, dict):
        sp_data = [sp_data]
    elif not isinstance(sp_data, list):
        sp_data = []

    for sp in sp_data:
        if isinstance(sp, dict):
            # Parse weight as float
            weight = sp.get("weight", "0.25")
            try:
                weight = float(weight)
            except (ValueError, TypeError):
                weight = 0.25

            # Parse atomic as bool
            atomic = sp.get("atomic", "false")
            if isinstance(atomic, str):
                atomic = atomic.lower() in ("true", "yes", "1")

            subproblems.append({
                "name": sp.get("name", ""),
                "problem_statement": sp.get("problem_statement", ""),
                "weight": weight,
                "link_description": sp.get("link_description", ""),
                "is_atomic": atomic,
            })

    return {"subproblems": subproblems}


def parse_solution_xml(response: str) -> dict:
    """Parse solution extraction XML response.

    Always uses regex extraction because solution content often contains
    HTML-like formatting tags (<b>, <em>, etc.) that would be incorrectly
    parsed as XML children, causing content loss.
    """
    # Always use regex for solution parsing - XML parsing loses content
    # when solutions contain HTML-like formatting tags like <b>, <em>, etc.
    result = _regex_extract_solution(response)
    if "error" not in result:
        return result

    # Fallback to XML parsing only if regex fails completely
    data = parse_xml_response(response, "solution")
    if "error" in data:
        return data

    # The solution content might be the direct text or in a nested structure
    if isinstance(data, str):
        return {"solution": data}
    return {"solution": data.get("_text", str(data))}


class DecompositionMode(Enum):
    """Mode for tree decomposition."""
    FIXED_DEPTH = "fixed_depth"  # Stop at max_depth
    ADAPTIVE = "adaptive"  # LLM decides atomicity


# =============================================================================
# PROMPTS
# =============================================================================

ROOT_CREATION_PROMPT = """You are analyzing a theoretical research paper to identify its central research question or main result.

Your task: Formulate the paper's main contribution as a COMPLETE, SELF-CONTAINED problem statement.

CRITICAL REQUIREMENTS:
1. The problem statement must be FULLY SELF-CONTAINED
   - Include ALL necessary definitions, notation, and context
   - A reader with NO access to the paper should fully understand the problem
   - NO references to "Theorem X", "Equation Y", "Section Z", or "the paper"

2. The problem should CAPTURE THE ENTIRE PAPER
   - Solving this problem should essentially reproduce the paper's main contribution
   - Include enough detail and context to set up the complete research question
   - Don't be too terse - provide sufficient background

3. The problem should NOT HINT AT THE SOLUTION
   - State what needs to be shown/derived/proven
   - Do NOT describe how the paper solves it

4. STYLE-AGNOSTIC formulation
   - For math papers: main theorem to prove
   - For physics papers: main result to derive/establish
   - For TCS papers: main algorithmic/complexity result
   - Adapt the framing to match the paper's style

PAPER CONTENT:
{paper_content}

Respond in XML format (LaTeX math is fine inside tags):
<root>
  <name>Brief title (5-10 words)</name>
  <problem_statement>
    Complete, self-contained problem statement with all necessary context,
    definitions, and setup. This should be detailed enough (potentially
    several paragraphs) to fully capture what the paper is trying to achieve.
    You can use LaTeX math like $\\alpha$ or $$\\int_0^1 f(x) dx$$ freely.
  </problem_statement>
</root>
"""

# Branching guidance presets
BRANCHING_WIDE = "Typically 2-4 subproblems, occasionally up to 5-6 if truly needed. Avoid 7+ subproblems - if you need that many, you're likely decomposing too finely"
BRANCHING_NARROW = "Typically 2-3 subproblems, occasionally up to 3-4 if truly needed. Prefer fewer, larger subproblems over many small ones. Avoid 5+ subproblems"

DECOMPOSITION_PROMPT_TEMPLATE = """You are decomposing a research problem into subproblems.

PARENT PROBLEM (extracted from the paper below):
{parent_statement}

PAPER CONTENT (reference for finding logical subproblems):
{paper_content}

YOUR TASK: Identify the logical subproblems needed to solve the PARENT PROBLEM.
The paper likely contains or references the steps/components needed - extract them as subproblems.

CRITICAL REQUIREMENTS:

1. DECOMPOSE ONLY THE PARENT PROBLEM
   - Focus EXCLUSIVELY on what's needed to solve the parent problem above
   - Find the logical steps/components in the paper that address THIS problem
   - Do NOT re-extract the entire paper's structure
   - Do NOT introduce topics beyond the scope of the parent problem
   - Imagine the parent's SIBLINGS already cover other parts of the paper

2. LOGICAL/CONCEPTUAL STRUCTURE (not paper section order)
   - Decompose based on logical dependencies and conceptual relationships
   - Group steps that share the same technique or are special cases of each other
   - The goal is a problem-solving tree, not a paper summary
   - Example: if result B is a limit/corollary of result A, they belong together

3. PROBLEM STATEMENTS ARE QUESTIONS, NOT ANSWERS
   - State WHAT needs to be solved/shown/derived
   - DO NOT include HOW to solve it or leak the solution
   - Think of each subproblem as an exam question
   - GOOD: "Show that the integral converges for all x > 0"
   - BAD: "Show that the integral converges using dominated convergence" (leaks method)
   - BAD: "Show that the integral equals π/2" (leaks answer)

4. SELF-CONTAINED subproblems (CRITICAL!)
   - Each subproblem must be understandable in COMPLETE ISOLATION
   - A reader seeing ONLY this subproblem (not the parent, not siblings) must fully understand it
   - Include ALL necessary definitions, equations, and notation IN EACH subproblem
   - NEVER reference other subproblems - each subproblem is INDEPENDENT
   - If subproblem B needs a result from subproblem A, state that result as an ASSUMPTION in B
     * BAD: "Using the result from the previous subproblem..."
     * GOOD: "Assume that the system admits a solution with $B = \\pm A$. Under this assumption..."
   - FORBIDDEN phrases (never use these):
     * "the previous subproblem", "earlier subproblem", "as before", "as shown above"
     * "the above", "as mentioned", "from the paper", "in the previous part"
     * "using the same notation as...", "with the same definitions..."
     * "as in the parent problem", "continuing from...", "from part (a)"
     * "the result established earlier", "we showed that", "it was proven that"
   - If multiple subproblems need the same equation, REPEAT it in each one
   - Example: If subproblem needs the ODE $u_t + u^2 u_x = 0$, write it explicitly - don't say "the ODE from above"
   - Example: If subproblem needs a result from another subproblem, state "Assume X holds" rather than "From subproblem 1, X holds"

5. BRANCHING CONSTRAINTS
   - {branching_guidance}
   - Each subproblem should represent a meaningful chunk, not a tiny step

6. IMPORTANCE WEIGHTS
   - Assign weights (0-1) based on importance for solving the parent
   - Weights should sum to 1.0

7. ATOMICITY CHECK
   - Think of atomicity as "college exam question" level
   - Mark atomic=true if a well-prepared student could solve it in one focused sitting
     (e.g., verify a solution, compute a derivative, apply a standard theorem, take a limit)
   - Mark atomic=false if there are multiple distinct steps that each require significant work
   - Use your judgment based on the complexity of the problem

Respond in XML format (LaTeX math is fine inside tags):
<decomposition>
  <subproblem>
    <name>Brief title</name>
    <problem_statement>Complete, self-contained problem statement. You can use $\\alpha$, $\\beta$, etc.</problem_statement>
    <weight>0.4</weight>
    <link_description>How this subproblem contributes to solving the parent</link_description>
    <atomic>false</atomic>
  </subproblem>
  <subproblem>
    ...
  </subproblem>
</decomposition>
"""

SOLUTION_EXTRACTION_PROMPT = """You are extracting the solution to a specific problem from a research paper.

PROBLEM TO SOLVE:
{problem_statement}

PAPER CONTENT:
{paper_content}

YOUR TASK: Extract the COMPLETE solution to this problem from the paper.

Include:
1. All relevant reasoning and key steps
2. Mathematical derivations where applicable
3. Important intermediate results
4. The final answer/result
5. Any crucial assumptions or conditions

The solution should be:
- Complete but concise (like a model answer)
- Self-contained (understandable without the paper)
- Directly addressing the stated problem

IMPORTANT: If the paper does not contain complete information for the solution (e.g., some
derivations are left as exercises, some steps are "straightforward" or skipped), do your best
to fill in the gaps and solve the problem completely. However, clearly indicate:
- What is directly extracted from the paper
- What you inferred or derived yourself to complete the solution

Respond in XML format (LaTeX math is fine inside tags):
<solution>
Complete solution extracted from the paper. You can use LaTeX like $\\alpha$, $\\beta$,
$$\\int_0^1 f(x) dx = F(1) - F(0)$$
etc. freely.
</solution>
"""


class TreeBuilder:
    """
    Builds problem decomposition trees from theoretical papers.

    Args:
        llm_client: Client for LLM API calls
        mode: Decomposition mode (fixed_depth or adaptive)
        max_depth: Maximum depth (default: 6)
        min_depth_for_atomic: Minimum depth before allowing atomic classification (default: 2)
        max_concurrent: Maximum concurrent API calls (default: 5)
        retry_attempts: Number of retry attempts for failed API calls (default: 3)
        retry_base_delay: Base delay in seconds for exponential backoff (default: 5.0)
        call_delay: Delay in seconds between API calls (default: 0.5)
        branching_style: "wide" (2-4, up to 5-6) or "narrow" (2-3, up to 3-4)
    """

    def __init__(
        self,
        llm_client,
        mode: DecompositionMode = DecompositionMode.ADAPTIVE,
        max_depth: int = 6,
        min_depth_for_atomic: int = 2,
        max_concurrent: int = 5,
        retry_attempts: int = 3,
        retry_base_delay: float = 5.0,
        call_delay: float = 0.5,
        branching_style: str = "wide",
    ):
        self.llm_client = llm_client
        self.mode = mode
        self.max_depth = max_depth
        self.min_depth_for_atomic = min_depth_for_atomic
        self.max_concurrent = max_concurrent
        self.retry_attempts = retry_attempts
        self.retry_base_delay = retry_base_delay
        self.call_delay = call_delay
        self.branching_style = branching_style
        self.branching_guidance = BRANCHING_NARROW if branching_style == "narrow" else BRANCHING_WIDE

        # Will be initialized in build_tree
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._paper_content: str = ""

        # Usage tracking
        self._usage_stats: UsageStats = UsageStats()
        self._usage_lock: Optional[asyncio.Lock] = None

        # Raw output storage (optional, set via configure_raw_output_storage)
        self._raw_output_store = None

    def configure_raw_output_storage(self, output_dir: Path) -> None:
        """Configure storage for raw LLM outputs.

        When configured, all raw LLM responses will be saved before parsing,
        allowing for later debugging and re-parsing without API calls.

        Args:
            output_dir: Directory to store raw outputs
        """
        from .extraction import RawOutputStore
        self._raw_output_store = RawOutputStore(output_dir)
        logger.info(f"Raw output storage configured: {output_dir}")

    async def build_tree(
        self,
        paper_content: str,
        paper_id: str = "",
        paper_title: str = "",
        category: str = "",
        checkpoint_path: Optional[Path] = None,
    ) -> ProblemTree:
        """
        Build a complete problem decomposition tree from a paper.

        Args:
            paper_content: Full markdown content of the paper
            paper_id: arXiv ID
            paper_title: Paper title
            category: arXiv category
            checkpoint_path: Path to save/load checkpoint (enables resume)

        Returns:
            Complete ProblemTree
        """
        # Initialize concurrency control
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self._paper_content = paper_content

        # Reset usage tracking for this tree
        self._usage_stats = UsageStats()
        self._usage_lock = asyncio.Lock()

        logger.info(f"Building tree for paper: {paper_id}")
        logger.info(f"Config: max_depth={self.max_depth}, max_concurrent={self.max_concurrent}, mode={self.mode.value}")

        # Try to load from checkpoint
        tree = None
        if checkpoint_path and checkpoint_path.exists():
            try:
                tree = load_tree(checkpoint_path)
                logger.info(f"Resumed from checkpoint: {tree.total_nodes} nodes, {tree.num_leaves} leaves")
            except Exception as e:
                logger.warning(f"Failed to load checkpoint, starting fresh: {e}")

        # Create new tree if no checkpoint
        if tree is None:
            root = await self._create_root_node(paper_content, paper_id)
            logger.info(f"Created root: {root.name}")

            tree = ProblemTree(
                root=root,
                paper_id=paper_id,
                paper_title=paper_title,
                category=category,
                metadata={
                    "mode": self.mode.value,
                    "max_depth": self.max_depth,
                    "branching_style": self.branching_style,
                }
            )

            # Save initial checkpoint
            if checkpoint_path:
                save_tree(tree, checkpoint_path)

        # Step 2: BFS decomposition with checkpointing
        await self._decompose_bfs(tree, checkpoint_path)

        # Step 3: Extract solutions for all leaves (parallel)
        await self._extract_solutions_parallel(tree, checkpoint_path)

        # Step 4: Quality check and re-extract any bad solutions
        quality_report = await self._quality_check_and_fix(tree, checkpoint_path)
        tree.metadata["quality_report"] = quality_report

        # Add usage stats to metadata
        tree.metadata["usage"] = self._usage_stats.to_dict()

        logger.info(f"Tree complete: {tree.total_nodes} nodes, {tree.num_leaves} leaves, depth {tree.max_depth}")
        remaining = self._usage_stats.credits_remaining
        remaining_str = f"{remaining:.2f}" if remaining is not None else "N/A"
        logger.info(f"Usage: {self._usage_stats.total_tokens:,} tokens, {self._usage_stats.credits_used:.4f} credits used, {remaining_str} remaining")
        return tree

    async def _call_llm_with_retry(self, prompt: str, max_tokens: int = 8192) -> str:
        """
        Call LLM with rate limiting and exponential backoff retry.

        Uses semaphore for concurrency control and retries on rate limit errors.
        Returns raw response string (caller handles parsing).
        Also tracks token/credit usage.
        """
        async with self._semaphore:
            last_error = None

            for attempt in range(self.retry_attempts):
                try:
                    # Use the new method that returns usage stats
                    result, usage = await self.llm_client.complete_async_with_usage(prompt, max_tokens=max_tokens)

                    # Accumulate usage stats (thread-safe)
                    async with self._usage_lock:
                        self._usage_stats = self._usage_stats + usage

                    # Small delay after successful call to spread load
                    await asyncio.sleep(self.call_delay)

                    return result

                except Exception as e:
                    last_error = e
                    error_str = str(e).lower()

                    # Check if it's a rate limit error
                    is_rate_limit = any(x in error_str for x in ["rate", "429", "too many", "quota"])

                    if is_rate_limit:
                        delay = self.retry_base_delay * (2 ** attempt)
                        logger.warning(f"Rate limited (attempt {attempt + 1}/{self.retry_attempts}), waiting {delay}s...")
                        await asyncio.sleep(delay)
                    else:
                        # For non-rate-limit errors, still retry but with shorter delay
                        delay = self.retry_base_delay
                        logger.warning(f"API error (attempt {attempt + 1}/{self.retry_attempts}): {e}")
                        await asyncio.sleep(delay)

            # All retries failed
            raise Exception(f"LLM call failed after {self.retry_attempts} attempts: {last_error}")

    async def _decompose_bfs(self, tree: ProblemTree, checkpoint_path: Optional[Path]) -> None:
        """
        BFS decomposition with parallel sibling processing and checkpointing.

        Processes nodes level by level, with siblings at each level processed
        in parallel (bounded by semaphore). Saves checkpoint after each level.
        """
        level = 0

        while True:
            # Find all PENDING nodes
            all_nodes = tree.root.get_all_nodes()
            pending = [n for n in all_nodes if n.status == NodeStatus.PENDING]

            if not pending:
                logger.info("No more pending nodes, decomposition complete")
                break

            # Group by depth, process shallowest first (BFS)
            pending.sort(key=lambda n: n.depth)
            current_depth = pending[0].depth

            # Check depth limit
            if current_depth >= self.max_depth:
                logger.info(f"Reached max depth {self.max_depth}, marking remaining nodes as atomic")
                for node in pending:
                    node.status = NodeStatus.ATOMIC
                    node.atomic_reason = "max_depth"
                if checkpoint_path:
                    save_tree(tree, checkpoint_path)
                break

            # Get all nodes at current depth
            nodes_at_depth = [n for n in pending if n.depth == current_depth]
            level += 1

            logger.info(f"Level {level}: Processing {len(nodes_at_depth)} nodes at depth {current_depth}")

            # Process siblings in parallel
            tasks = [self._decompose_single_node(node) for node in nodes_at_depth]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Handle any errors
            for node, result in zip(nodes_at_depth, results):
                if isinstance(result, Exception):
                    logger.error(f"Failed to decompose '{node.name}': {result}")
                    # Mark as atomic on failure (graceful degradation)
                    node.status = NodeStatus.ATOMIC
                    node.atomic_reason = "decomposition_error"

            # Checkpoint after each level
            if checkpoint_path:
                save_tree(tree, checkpoint_path)
                logger.info(f"Checkpoint saved: {tree.total_nodes} nodes")

    async def _decompose_single_node(self, node: ProblemNode) -> None:
        """
        Decompose a single node into children (non-recursive).

        This method generates children for one node only. The BFS loop
        handles the recursive structure by finding pending nodes.
        """
        # Generate children
        children = await self._generate_children(node)

        if not children:
            # No children generated, mark as atomic
            node.status = NodeStatus.ATOMIC
            # Reason depends on whether LLM was asked but returned nothing vs parse failure
            # The _generate_children already logged the reason, but we default to no_children
            if node.atomic_reason is None:
                node.atomic_reason = "no_children"
            logger.debug(f"Node marked atomic ({node.atomic_reason}): {node.name}")
            return

        # Add children to node
        for child in children:
            node.add_child(child)

        node.status = NodeStatus.DECOMPOSED
        logger.debug(f"Decomposed '{node.name}' into {len(children)} children")

    async def _extract_solutions_parallel(
        self, tree: ProblemTree, checkpoint_path: Optional[Path]
    ) -> None:
        """
        Extract solutions for all leaf nodes in parallel.
        """
        # Find leaves that need solution extraction
        leaves = [
            n for n in tree.root.get_all_leaves()
            if n.status in (NodeStatus.ATOMIC, NodeStatus.DECOMPOSED) and not n.solution
        ]

        if not leaves:
            logger.info("No leaves need solution extraction")
            return

        logger.info(f"Extracting solutions for {len(leaves)} leaf nodes")

        # Process in batches to avoid overwhelming the API
        batch_size = self.max_concurrent * 2  # Process more since these are independent

        for i in range(0, len(leaves), batch_size):
            batch = leaves[i:i + batch_size]
            logger.info(f"Solution batch {i // batch_size + 1}: {len(batch)} leaves")

            tasks = [self._extract_solution(leaf) for leaf in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Handle errors
            for leaf, result in zip(batch, results):
                if isinstance(result, Exception):
                    logger.error(f"Failed to extract solution for '{leaf.name}': {result}")
                    leaf.solution = f"[Solution extraction failed: {result}]"
                    leaf.status = NodeStatus.SOLVED  # Mark as solved anyway

            # Checkpoint after each batch
            if checkpoint_path:
                save_tree(tree, checkpoint_path)

    async def _quality_check_and_fix(
        self, tree: ProblemTree, checkpoint_path: Optional[Path], max_fix_attempts: int = 1
    ) -> dict:
        """
        Post-build quality check: find bad solutions and re-extract them.

        Args:
            tree: The completed tree
            checkpoint_path: Path for saving checkpoints
            max_fix_attempts: Max re-extraction attempts per bad solution

        Returns:
            Quality report dict with stats
        """
        from .extraction import ExtractionValidator

        validator = ExtractionValidator(min_solution_length=500)
        leaves = tree.root.get_all_leaves()

        # Find bad solutions
        bad_leaves = []
        for leaf in leaves:
            is_valid, errors = validator.validate_solution(str(leaf.solution or ""))
            if not is_valid:
                bad_leaves.append((leaf, errors))

        report = {
            "total_leaves": len(leaves),
            "initial_bad": len(bad_leaves),
            "fixed": 0,
            "still_bad": 0,
            "bad_details": [],
        }

        if not bad_leaves:
            logger.info("Quality check passed: all solutions valid")
            return report

        logger.warning(f"Quality check found {len(bad_leaves)} bad solutions, attempting to fix...")

        # Re-extract bad solutions
        for leaf, errors in bad_leaves:
            logger.info(f"Re-extracting: {leaf.name[:50]}... (errors: {errors})")

            try:
                # Use increased retries for the fix pass
                await self._extract_solution(leaf, max_retries=max_fix_attempts + 1)

                # Re-validate
                is_valid, new_errors = validator.validate_solution(str(leaf.solution or ""))
                if is_valid:
                    report["fixed"] += 1
                    logger.info(f"  ✓ Fixed: {leaf.name[:50]}...")
                else:
                    report["still_bad"] += 1
                    report["bad_details"].append({
                        "node_id": leaf.id,
                        "name": leaf.name,
                        "errors": new_errors,
                        "solution_length": len(str(leaf.solution or "")),
                    })
                    logger.warning(f"  ✗ Still bad: {leaf.name[:50]}... ({new_errors})")

            except Exception as e:
                report["still_bad"] += 1
                report["bad_details"].append({
                    "node_id": leaf.id,
                    "name": leaf.name,
                    "errors": [f"exception: {e}"],
                })
                logger.error(f"  ✗ Exception: {leaf.name[:50]}... - {e}")

        # Save checkpoint after fixes
        if checkpoint_path:
            save_tree(tree, checkpoint_path)

        logger.info(f"Quality fix complete: {report['fixed']} fixed, {report['still_bad']} still bad")
        return report

    async def _create_root_node(self, paper_content: str, paper_id: str) -> ProblemNode:
        """Create the root node from paper content."""
        prompt = ROOT_CREATION_PROMPT.format(paper_content=paper_content)

        response = await self._call_llm_with_retry(prompt, max_tokens=20480)
        data = parse_root_xml(response)

        # Handle parse errors or empty responses
        if "error" in data:
            logger.error(f"XML parse error: {data.get('error')}")
            raise ValueError(f"Failed to create root node: {data.get('error')}")

        if not data.get("name") or not data.get("problem_statement"):
            logger.error(f"Response missing required fields: {data}")
            raise ValueError("Invalid response - missing 'name' or 'problem_statement'")

        root = ProblemNode(
            name=data["name"],
            problem_statement=data["problem_statement"],
            status=NodeStatus.PENDING,
            depth=0,
            source_paper_id=paper_id,
        )

        return root

    async def _generate_children(self, node: ProblemNode) -> List[ProblemNode]:
        """Generate child nodes for a parent node."""
        prompt = DECOMPOSITION_PROMPT_TEMPLATE.format(
            parent_statement=node.problem_statement,
            paper_content=self._paper_content,
            branching_guidance=self.branching_guidance,
        )

        response = await self._call_llm_with_retry(prompt, max_tokens=20480)
        data = parse_decomposition_xml(response)

        # Handle XML parse errors
        if "error" in data:
            logger.error(f"DECOMPOSITION PARSING FAILED for '{node.name}': {data.get('error')}")
            logger.error("Node will be marked atomic due to parse failure - this is a data quality issue!")
            node.atomic_reason = "parse_failure"
            return []

        # Log if regex fallback was used
        if data.get("_parsing_method") == "regex_fallback":
            logger.warning(f"Regex fallback used for decomposition of '{node.name}'")

        subproblems = data.get("subproblems", [])

        if not subproblems:
            return []

        # Normalize weights to sum to 1
        total_weight = sum(sp.get("weight", 1.0) for sp in subproblems)
        if total_weight > 0:
            for sp in subproblems:
                sp["weight"] = sp.get("weight", 1.0) / total_weight

        children = []
        for sp in subproblems:
            llm_marked_atomic = sp.get("is_atomic", False)
            is_atomic = llm_marked_atomic

            # In adaptive mode, respect atomicity only after min_depth
            if self.mode == DecompositionMode.ADAPTIVE:
                if node.depth + 1 < self.min_depth_for_atomic:
                    is_atomic = False  # Force non-atomic at shallow depths

            child = ProblemNode(
                name=sp["name"],
                problem_statement=sp["problem_statement"],
                weight=sp["weight"],
                link_description=sp.get("link_description", ""),
                status=NodeStatus.ATOMIC if is_atomic else NodeStatus.PENDING,
                source_paper_id=node.source_paper_id,
                llm_marked_atomic=llm_marked_atomic,
                atomic_reason="llm_decision" if is_atomic else None,
            )
            children.append(child)

        logger.debug(f"Generated {len(children)} children for: {node.name}")
        return children

    async def _extract_solution(self, node: ProblemNode, max_retries: int = 2) -> None:
        """Extract solution for a leaf node from the paper.

        Args:
            node: The leaf node to extract solution for
            max_retries: Number of retries if validation fails (default 2)
        """
        from .extraction import ExtractionValidator, parse_solution_robust

        validator = ExtractionValidator(min_solution_length=500)

        prompt = SOLUTION_EXTRACTION_PROMPT.format(
            problem_statement=node.problem_statement,
            paper_content=self._paper_content,
        )

        best_solution = ""

        for attempt in range(max_retries + 1):
            response = await self._call_llm_with_retry(prompt, max_tokens=20480)

            # Save raw output for debugging (if output store is configured)
            if hasattr(self, '_raw_output_store') and self._raw_output_store:
                self._raw_output_store.save_solution(node.id, response, {
                    'node_name': node.name,
                    'attempt': attempt,
                })

            # Parse with robust parser
            solution, parse_warnings = parse_solution_robust(response)
            if parse_warnings:
                logger.debug(f"Parse warnings for '{node.name}': {parse_warnings}")

            # Validate
            is_valid, errors = validator.validate_solution(solution)

            if is_valid:
                node.solution = solution
                node.status = NodeStatus.SOLVED
                logger.debug(f"Extracted solution for: {node.name} ({len(solution)} chars)")
                return

            # Keep track of best attempt (longest valid-ish solution)
            if len(solution) > len(best_solution):
                best_solution = solution

            if attempt < max_retries:
                logger.warning(f"Solution validation failed for '{node.name}' (attempt {attempt+1}): {errors}. Retrying...")
                await asyncio.sleep(1)  # Brief delay before retry

        # All retries exhausted - use best attempt
        logger.warning(f"Solution extraction for '{node.name}' failed validation after {max_retries+1} attempts. Using best attempt ({len(best_solution)} chars)")
        node.solution = best_solution if best_solution else "[Solution extraction failed: validation errors]"
        node.status = NodeStatus.SOLVED


