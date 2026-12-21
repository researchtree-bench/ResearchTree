"""
Robust extraction utilities for problem decomposition and solution extraction.

Key principles:
1. Always save raw LLM outputs before parsing
2. Validate outputs and detect truncation
3. Retry on failure with configurable attempts
4. Post-processing pass to fix any remaining issues
"""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Any

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    """Result of an LLM extraction with metadata."""
    raw_response: str
    parsed_content: Any
    finish_reason: str
    is_valid: bool
    validation_errors: list[str]

    def to_dict(self) -> dict:
        return {
            'raw_response': self.raw_response,
            'parsed_content': self.parsed_content,
            'finish_reason': self.finish_reason,
            'is_valid': self.is_valid,
            'validation_errors': self.validation_errors,
        }


class ExtractionValidator:
    """Validates extracted content for completeness and quality."""

    def __init__(
        self,
        min_solution_length: int = 500,
        min_problem_length: int = 100,
        check_separator_truncation: bool = True,
    ):
        self.min_solution_length = min_solution_length
        self.min_problem_length = min_problem_length
        self.check_separator_truncation = check_separator_truncation

    def validate_solution(self, content: str, finish_reason: str = "stop") -> Tuple[bool, list[str]]:
        """
        Validate a solution extraction.

        Returns:
            (is_valid, list of error messages)
        """
        errors = []

        if not content:
            errors.append("empty_content")
            return False, errors

        content_str = str(content)

        # Check finish_reason
        if finish_reason != "stop":
            errors.append(f"incomplete_response:finish_reason={finish_reason}")

        # Check for truncated enumeration labels
        if content_str.strip() in ['(a)', '(b)', '(c)', '(d)', '(i)', '(ii)', '(iii)', '(iv)']:
            errors.append("truncated_label")

        # Check for separator truncation (intro text ending with ---)
        if self.check_separator_truncation:
            if content_str.rstrip().endswith('---') and len(content_str) < 1000:
                errors.append("truncated_at_separator")

        # Check minimum length
        if len(content_str) < self.min_solution_length:
            errors.append(f"too_short:length={len(content_str)}")

        # Check for failed extraction markers
        if content_str.startswith('[Solution extraction failed'):
            errors.append("extraction_failed")

        # Check for intro-only content (heuristic)
        intro_patterns = [
            r'^We solve the problem.*\n+---\s*$',
            r'^We address.*\n+---\s*$',
            r'^Throughout.*\n+---\s*$',
            r'^I will.*separate.*\n+---\s*$',
        ]
        for pattern in intro_patterns:
            if re.search(pattern, content_str, re.MULTILINE | re.DOTALL):
                errors.append("intro_only_content")
                break

        return len(errors) == 0, errors

    def validate_decomposition(self, subproblems: list, finish_reason: str = "stop") -> Tuple[bool, list[str]]:
        """
        Validate a problem decomposition.

        Returns:
            (is_valid, list of error messages)
        """
        errors = []

        if finish_reason != "stop":
            errors.append(f"incomplete_response:finish_reason={finish_reason}")

        if not subproblems:
            errors.append("no_subproblems")
            return False, errors

        for i, sp in enumerate(subproblems):
            if not isinstance(sp, dict):
                errors.append(f"subproblem_{i}:not_dict")
                continue

            name = sp.get('name', '')
            ps = sp.get('problem_statement', '')

            if not name:
                errors.append(f"subproblem_{i}:missing_name")

            if not ps:
                errors.append(f"subproblem_{i}:missing_problem_statement")
            elif len(str(ps)) < self.min_problem_length:
                errors.append(f"subproblem_{i}:short_problem_statement")

        return len(errors) == 0, errors


class RawOutputStore:
    """Stores and retrieves raw LLM outputs for debugging and re-parsing."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.raw_dir = output_dir / "raw_outputs"
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def save_decomposition(self, node_id: str, raw_response: str, metadata: Optional[dict] = None):
        """Save raw decomposition response."""
        self._save("decomposition", node_id, raw_response, metadata)

    def save_solution(self, node_id: str, raw_response: str, metadata: Optional[dict] = None):
        """Save raw solution response."""
        self._save("solution", node_id, raw_response, metadata)

    def _save(self, type_: str, node_id: str, raw_response: str, metadata: Optional[dict] = None):
        """Save raw response with optional metadata."""
        filename = f"{type_}_{node_id}.json"
        filepath = self.raw_dir / filename

        data = {
            'type': type_,
            'node_id': node_id,
            'raw_response': raw_response,
            'metadata': metadata or {},
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, type_: str, node_id: str) -> Optional[dict]:
        """Load raw response data."""
        filename = f"{type_}_{node_id}.json"
        filepath = self.raw_dir / filename

        if not filepath.exists():
            return None

        with open(filepath) as f:
            return json.load(f)

    def list_all(self, type_: Optional[str] = None) -> list[str]:
        """List all saved raw outputs."""
        pattern = f"{type_}_*.json" if type_ else "*.json"
        return [f.stem for f in self.raw_dir.glob(pattern)]


def parse_solution_robust(raw_response: str) -> Tuple[str, list[str]]:
    """
    Robustly parse solution from LLM response.

    Tries multiple parsing strategies in order:
    1. Regex extraction (handles HTML-like tags inside)
    2. XML parsing with escaping
    3. Fallback: return raw content between tags

    Returns:
        (parsed_solution, list of warnings)
    """
    warnings = []

    if not raw_response:
        return "", ["empty_response"]

    # Strategy 1: Regex (most reliable for solutions with HTML-like formatting)
    match = re.search(r'<solution>\s*(.*?)\s*</solution>', raw_response, re.DOTALL)
    if match:
        content = match.group(1).strip()
        if content:
            return content, warnings
        warnings.append("regex_matched_empty")

    # Strategy 2: Try to find any content after <solution> tag
    start_match = re.search(r'<solution>\s*', raw_response)
    if start_match:
        content_after = raw_response[start_match.end():]
        # Find where content ends (before </solution> or end of string)
        end_match = re.search(r'\s*</solution>', content_after)
        if end_match:
            content = content_after[:end_match.start()].strip()
        else:
            # No closing tag - take everything (response was likely truncated)
            content = content_after.strip()
            warnings.append("no_closing_tag")

        if content:
            return content, warnings

    # Strategy 3: No solution tags found - return raw (unusual)
    warnings.append("no_solution_tags")
    return raw_response.strip(), warnings


def parse_decomposition_robust(raw_response: str) -> Tuple[list[dict], list[str]]:
    """
    Robustly parse decomposition from LLM response.

    Returns:
        (list of subproblem dicts, list of warnings)
    """
    warnings = []
    subproblems = []

    if not raw_response:
        return [], ["empty_response"]

    # Find all subproblem blocks
    sp_pattern = r'<subproblem>(.*?)</subproblem>'
    matches = list(re.finditer(sp_pattern, raw_response, re.DOTALL))

    if not matches:
        warnings.append("no_subproblem_tags")
        return [], warnings

    for i, match in enumerate(matches):
        sp_text = match.group(1)
        sp = {}

        # Extract name
        name_match = re.search(r'<name>\s*(.*?)\s*</name>', sp_text, re.DOTALL)
        if name_match:
            sp['name'] = name_match.group(1).strip()
        else:
            warnings.append(f"subproblem_{i}:no_name_tag")
            sp['name'] = f"Subproblem {i+1}"

        # Extract problem statement
        ps_match = re.search(r'<problem_statement>\s*(.*?)\s*</problem_statement>', sp_text, re.DOTALL)
        if ps_match:
            sp['problem_statement'] = ps_match.group(1).strip()
        else:
            warnings.append(f"subproblem_{i}:no_problem_statement_tag")
            sp['problem_statement'] = ""

        # Extract weight (optional)
        weight_match = re.search(r'<weight>\s*([\d.]+)\s*</weight>', sp_text)
        if weight_match:
            try:
                sp['weight'] = float(weight_match.group(1))
            except ValueError:
                sp['weight'] = 1.0
        else:
            sp['weight'] = 1.0

        # Extract link_description (optional)
        link_match = re.search(r'<link_description>\s*(.*?)\s*</link_description>', sp_text, re.DOTALL)
        if link_match:
            sp['link_description'] = link_match.group(1).strip()

        subproblems.append(sp)

    return subproblems, warnings
