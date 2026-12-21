"""
Paper filtering logic for theoretical science benchmark.

Two-stage filtering:
- Stage 1: Abstract screening (cheap, runs on all papers)
- Stage 2: Deep check (runs only on borderline papers)
"""

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .llm_client import LLMClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Maximum token limit for papers (to fit in model context windows)
# ~4 chars per token for technical text, so 100k tokens ≈ 400k chars
MAX_TOKENS = 100_000
MAX_CHARS = MAX_TOKENS * 4  # 400,000 characters


def estimate_tokens(text: str) -> int:
    """Estimate token count from text (rough: ~4 chars per token for technical text)."""
    return len(text) // 4


def is_paper_too_long(md_path: Path) -> bool:
    """Check if a paper's markdown exceeds the token limit."""
    if not md_path.exists():
        return False
    char_count = md_path.stat().st_size
    return char_count > MAX_CHARS


# Prompts for filtering stages
STAGE1_SYSTEM = """You are an expert at evaluating academic papers for a theoretical science benchmark.

Your goal: Determine if a paper's main contributions can be fully understood and verified using ONLY pen-and-paper methods — no simulations, no code, no computational experiments required.

Key principle: We want papers where a mathematician or physicist could read the paper and verify the results by hand. The proofs and derivations should be self-contained analytical work.

Be thoughtful, not keyword-driven. A paper saying "we prove" might still rely on computational verification. A paper about algorithms might still be purely theoretical if it proves properties analytically without implementing anything."""

STAGE1_PROMPT = """Evaluate this arXiv paper for inclusion in a theoretical science benchmark.

**Paper Information:**
- Title: {title}
- Category: {category}
- Abstract: {abstract}

**Core Question:** Can this paper's main contributions be fully understood and verified using ONLY pen-and-paper methods?

We are looking for papers where:
- Results are derived through analytical reasoning, proofs, or mathematical derivations
- A reader could verify the claims by hand without running any code or simulations
- The work is self-contained theoretical analysis

We want to EXCLUDE papers where:
- Main results depend on simulations, numerical experiments, or computational methods
- Claims are supported by "we ran experiments" or "our implementation shows"
- The paper develops algorithms that are then tested/benchmarked computationally
- Results require running code to verify (even if the code isn't shown)

**Important Nuances:**
- Papers about algorithms CAN be theoretical if they prove properties (correctness, complexity bounds) analytically without implementation
- Papers with "theorem" or "we prove" can still be excluded if the proofs rely on computational verification
- Constructive proofs that describe how to compute something are fine IF the paper doesn't actually run the computation
- Experiments used to VERIFY or ILLUSTRATE a self-contained theory are OK — the key question is whether the theoretical contribution stands on its own without needing the experiments
- EXCLUDE if the experiments are the PRIMARY evidence for claims, or if the theory cannot be understood without the experimental results

**Warning Signs (not automatic disqualifiers, but consider carefully):**
- "simulation", "Monte Carlo", "numerical results", "empirical"
- "we implement", "we train", "experiments show", "benchmark"
- "computational experiments", "we ran", "performance evaluation"
- Algorithm papers that focus on implementation/benchmarking rather than theoretical analysis

**Positive Indicators (not automatic qualifiers, but good signs):**
- Theorem/lemma/proposition structure with proofs
- Explicit formulas, bounds, characterizations
- "we prove", "we derive", "we show that" (but verify the claims are analytical)
- Mathematical analysis without computational validation

**Your Task:**
1. Read the abstract carefully and assess the NATURE of the contribution
2. Ask: "Could I verify this paper's claims with just pen and paper?"
3. Don't just match keywords — understand what the paper is actually doing

Return your evaluation as JSON:
{{
  "theoretical_score": <1-10, where 10 means purely pen-and-paper theoretical work>,
  "red_flags_found": [<list of concerning phrases/aspects, empty if none>],
  "green_flags_found": [<list of positive theoretical indicators>],
  "recommendation": "<include | exclude | borderline>",
  "confidence": "<high | medium | low>",
  "reason": "<brief 1-2 sentence explanation focusing on WHY this is/isn't theoretical>"
}}"""

STAGE2_SYSTEM = """You are verifying that a paper uses ONLY analytical methods.
Your task is to check for hidden computational methods that may not be obvious from the abstract.
You will be shown sections of the paper one at a time. Analyze each carefully."""

STAGE2_INTRO_PROMPT = """Analyze this paper's INTRODUCTION to determine if it uses purely analytical methods.

**Paper Information:**
- Title: {title}
- Category: {category}

**Introduction:**
{intro_text}

**Check for:**
1. Mentions of simulations, numerical experiments, or computational methods
2. References to datasets, benchmarks, or empirical evaluations
3. Claims about "implementing" or "training" something
4. Dependence on computational tools for core results (not just verification)

**GREEN FLAGS (theoretical):**
- "We prove", "we derive", "we show analytically"
- Theorem/lemma/proposition structure
- Explicit formulas and bounds

**Return JSON:**
{{
  "methodology_signals": "<analytical | computational | mixed | unclear>",
  "red_flags_found": [<list of concerns>],
  "green_flags_found": [<list of positive signals>],
  "confidence": "<high | medium | low>",
  "recommendation": "<include | exclude | need_more_sections>",
  "reason": "<brief explanation>"
}}"""

STAGE2_SECTION_PROMPT = """Continue analyzing this paper. You've seen the introduction. Now analyze this section:

**Paper:** {title}
**Previous assessment:** {previous_assessment}

**Section: {section_title}**
{section_text}

**Check for hidden computational methods or red flags.**

**Return JSON:**
{{
  "section_methodology": "<analytical | computational | mixed>",
  "new_concerns": [<any new red flags found>],
  "confidence": "<high | medium | low>",
  "recommendation": "<include | exclude | need_more_sections>",
  "reason": "<brief explanation>"
}}"""


@dataclass
class Stage1Result:
    """Result from Stage 1 abstract screening."""

    arxiv_id: str
    theoretical_score: int
    red_flags_found: list[str]
    green_flags_found: list[str]
    recommendation: Literal["include", "exclude", "borderline"]
    confidence: Literal["high", "medium", "low"]
    reason: str
    raw_response: dict = field(default_factory=dict)


@dataclass
class Stage2Result:
    """Result from Stage 2 deep check."""

    arxiv_id: str
    methodology: Literal["analytical", "computational", "mixed"]
    concerns: list[str]
    green_flags: list[str]
    final_recommendation: Literal["include", "exclude"]
    reason: str
    sections_analyzed: int = 0
    section_results: list[dict] = field(default_factory=list)


@dataclass
class FilterResult:
    """Combined filtering result for a paper."""

    arxiv_id: str
    title: str
    category: str
    stage1: Stage1Result | None = None
    stage2: Stage2Result | None = None
    final_decision: Literal["include", "exclude", "pending"] = "pending"
    exclusion_reason: str | None = None  # Reason if excluded (e.g., "exceeds token limit")


class PaperFilter:
    """Two-stage paper filter for theoretical science benchmark."""

    def __init__(self, llm_client: LLMClient):
        """
        Initialize paper filter.

        Args:
            llm_client: LLM client for filtering
        """
        self.llm = llm_client

    def screen_abstract(self, paper: dict) -> Stage1Result:
        """
        Stage 1: Screen paper based on abstract.

        Args:
            paper: Paper metadata dict with title, abstract, category, arxiv_id

        Returns:
            Stage1Result with recommendation
        """
        prompt = STAGE1_PROMPT.format(
            title=paper.get("title", ""),
            category=paper.get("primary_category", paper.get("category", "")),
            abstract=paper.get("abstract", ""),
        )

        response = self.llm.complete_json(prompt, system=STAGE1_SYSTEM)

        # Handle errors
        if "error" in response:
            logger.warning(f"Stage 1 parse error for {paper.get('arxiv_id')}: {response}")
            return Stage1Result(
                arxiv_id=paper.get("arxiv_id", ""),
                theoretical_score=5,
                red_flags_found=[],
                green_flags_found=[],
                recommendation="borderline",
                confidence="low",
                reason="Failed to parse LLM response",
                raw_response=response,
            )

        return Stage1Result(
            arxiv_id=paper.get("arxiv_id", ""),
            theoretical_score=response.get("theoretical_score", 5),
            red_flags_found=response.get("red_flags_found", []),
            green_flags_found=response.get("green_flags_found", []),
            recommendation=response.get("recommendation", "borderline"),
            confidence=response.get("confidence", "medium"),
            reason=response.get("reason", ""),
            raw_response=response,
        )

    async def screen_abstract_async(self, paper: dict) -> Stage1Result:
        """Async version of screen_abstract."""
        prompt = STAGE1_PROMPT.format(
            title=paper.get("title", ""),
            category=paper.get("primary_category", paper.get("category", "")),
            abstract=paper.get("abstract", ""),
        )

        response = await self.llm.complete_json_async(prompt, system=STAGE1_SYSTEM)

        if "error" in response:
            return Stage1Result(
                arxiv_id=paper.get("arxiv_id", ""),
                theoretical_score=5,
                red_flags_found=[],
                green_flags_found=[],
                recommendation="borderline",
                confidence="low",
                reason="Failed to parse LLM response",
                raw_response=response,
            )

        return Stage1Result(
            arxiv_id=paper.get("arxiv_id", ""),
            theoretical_score=response.get("theoretical_score", 5),
            red_flags_found=response.get("red_flags_found", []),
            green_flags_found=response.get("green_flags_found", []),
            recommendation=response.get("recommendation", "borderline"),
            confidence=response.get("confidence", "medium"),
            reason=response.get("reason", ""),
            raw_response=response,
        )

    def deep_check(self, paper: dict, markdown_content: str, max_sections: int = 5) -> Stage2Result:
        """
        Stage 2: Deep check using paper content, analyzing section by section.

        Args:
            paper: Paper metadata dict
            markdown_content: Markdown content of the paper
            max_sections: Maximum number of sections to analyze after intro

        Returns:
            Stage2Result with verification
        """
        arxiv_id = paper.get("arxiv_id", "")
        title = paper.get("title", "")
        category = paper.get("primary_category", paper.get("category", ""))

        # Extract sections from markdown
        sections = self._extract_sections(markdown_content)
        all_concerns = []
        all_green_flags = []
        section_results = []

        # Step 1: Analyze introduction
        intro_text = sections[0]["text"] if sections else markdown_content[:5000]

        prompt = STAGE2_INTRO_PROMPT.format(
            title=title,
            category=category,
            intro_text=intro_text[:5000],
        )

        response = self.llm.complete_json(prompt, system=STAGE2_SYSTEM)
        section_results.append({"section": "introduction", "response": response})

        if "error" in response:
            logger.warning(f"Stage 2 intro parse error for {arxiv_id}: {response}")
            return Stage2Result(
                arxiv_id=arxiv_id,
                methodology="mixed",
                concerns=["Failed to parse LLM response"],
                green_flags=[],
                final_recommendation="exclude",
                reason="Parse error - defaulting to exclude",
                sections_analyzed=1,
                section_results=section_results,
            )

        all_concerns.extend(response.get("red_flags_found", []))
        all_green_flags.extend(response.get("green_flags_found", []))
        methodology = response.get("methodology_signals", "unclear")
        confidence = response.get("confidence", "low")
        recommendation = response.get("recommendation", "need_more_sections")

        # If confident after intro, return early
        if confidence == "high" and recommendation in ["include", "exclude"]:
            return Stage2Result(
                arxiv_id=arxiv_id,
                methodology=methodology if methodology != "unclear" else "analytical",
                concerns=all_concerns,
                green_flags=all_green_flags,
                final_recommendation=recommendation,
                reason=response.get("reason", ""),
                sections_analyzed=1,
                section_results=section_results,
            )

        # Step 2: Analyze additional sections until confident
        previous_assessment = response.get("reason", "Intro analysis inconclusive")

        for i, section in enumerate(sections[1:max_sections + 1], start=1):
            section_title = section.get("title", f"Section {i}")
            section_text = section.get("text", "")[:4000]

            if not section_text.strip():
                continue

            prompt = STAGE2_SECTION_PROMPT.format(
                title=title,
                previous_assessment=previous_assessment,
                section_title=section_title,
                section_text=section_text,
            )

            response = self.llm.complete_json(prompt, system=STAGE2_SYSTEM)
            section_results.append({"section": section_title, "response": response})

            if "error" not in response:
                all_concerns.extend(response.get("new_concerns", []))
                section_methodology = response.get("section_methodology", "unclear")
                if section_methodology == "computational":
                    methodology = "computational"
                elif section_methodology == "mixed" and methodology == "analytical":
                    methodology = "mixed"

                confidence = response.get("confidence", "low")
                recommendation = response.get("recommendation", "need_more_sections")
                previous_assessment = response.get("reason", previous_assessment)

                # If confident, return
                if confidence == "high" and recommendation in ["include", "exclude"]:
                    return Stage2Result(
                        arxiv_id=arxiv_id,
                        methodology=methodology,
                        concerns=all_concerns,
                        green_flags=all_green_flags,
                        final_recommendation=recommendation,
                        reason=previous_assessment,
                        sections_analyzed=i + 1,
                        section_results=section_results,
                    )

        # After all sections, make final decision based on accumulated evidence
        final_recommendation = "include" if methodology == "analytical" and not all_concerns else "exclude"
        if methodology == "mixed" and len(all_concerns) <= 1:
            final_recommendation = "include"  # Minor concerns, still theoretical

        return Stage2Result(
            arxiv_id=arxiv_id,
            methodology=methodology,
            concerns=all_concerns,
            green_flags=all_green_flags,
            final_recommendation=final_recommendation,
            reason=f"Analyzed {len(section_results)} sections. {previous_assessment}",
            sections_analyzed=len(section_results),
            section_results=section_results,
        )

    async def deep_check_async(
        self, paper: dict, markdown_content: str, max_sections: int = 5
    ) -> Stage2Result:
        """
        Async version of deep_check - iterative section-by-section analysis.

        Args:
            paper: Paper metadata dict
            markdown_content: Markdown content of the paper
            max_sections: Maximum number of sections to analyze after intro

        Returns:
            Stage2Result with verification
        """
        arxiv_id = paper.get("arxiv_id", "")
        title = paper.get("title", "")
        category = paper.get("primary_category", paper.get("category", ""))

        # Extract sections from markdown
        sections = self._extract_sections(markdown_content)
        all_concerns = []
        all_green_flags = []
        section_results = []

        # Step 1: Analyze introduction
        intro_text = sections[0]["text"] if sections else markdown_content[:5000]

        prompt = STAGE2_INTRO_PROMPT.format(
            title=title,
            category=category,
            intro_text=intro_text[:5000],
        )

        response = await self.llm.complete_json_async(prompt, system=STAGE2_SYSTEM)
        section_results.append({"section": "introduction", "response": response})

        if "error" in response:
            logger.warning(f"Stage 2 intro parse error for {arxiv_id}: {response}")
            return Stage2Result(
                arxiv_id=arxiv_id,
                methodology="mixed",
                concerns=["Failed to parse LLM response"],
                green_flags=[],
                final_recommendation="exclude",
                reason="Parse error - defaulting to exclude",
                sections_analyzed=1,
                section_results=section_results,
            )

        all_concerns.extend(response.get("red_flags_found", []))
        all_green_flags.extend(response.get("green_flags_found", []))
        methodology = response.get("methodology_signals", "unclear")
        confidence = response.get("confidence", "low")
        recommendation = response.get("recommendation", "need_more_sections")

        # If confident after intro, return early
        if confidence == "high" and recommendation in ["include", "exclude"]:
            return Stage2Result(
                arxiv_id=arxiv_id,
                methodology=methodology if methodology != "unclear" else "analytical",
                concerns=all_concerns,
                green_flags=all_green_flags,
                final_recommendation=recommendation,
                reason=response.get("reason", ""),
                sections_analyzed=1,
                section_results=section_results,
            )

        # Step 2: Analyze additional sections until confident
        previous_assessment = response.get("reason", "Intro analysis inconclusive")

        for i, section in enumerate(sections[1 : max_sections + 1], start=1):
            section_title = section.get("title", f"Section {i}")
            section_text = section.get("text", "")[:4000]

            if not section_text.strip():
                continue

            prompt = STAGE2_SECTION_PROMPT.format(
                title=title,
                previous_assessment=previous_assessment,
                section_title=section_title,
                section_text=section_text,
            )

            response = await self.llm.complete_json_async(prompt, system=STAGE2_SYSTEM)
            section_results.append({"section": section_title, "response": response})

            if "error" not in response:
                all_concerns.extend(response.get("new_concerns", []))
                section_methodology = response.get("section_methodology", "unclear")
                if section_methodology == "computational":
                    methodology = "computational"
                elif section_methodology == "mixed" and methodology == "analytical":
                    methodology = "mixed"

                confidence = response.get("confidence", "low")
                recommendation = response.get("recommendation", "need_more_sections")
                previous_assessment = response.get("reason", previous_assessment)

                # If confident, return
                if confidence == "high" and recommendation in ["include", "exclude"]:
                    return Stage2Result(
                        arxiv_id=arxiv_id,
                        methodology=methodology,
                        concerns=all_concerns,
                        green_flags=all_green_flags,
                        final_recommendation=recommendation,
                        reason=previous_assessment,
                        sections_analyzed=i + 1,
                        section_results=section_results,
                    )

        # After all sections, make final decision based on accumulated evidence
        final_recommendation = (
            "include" if methodology == "analytical" and not all_concerns else "exclude"
        )
        if methodology == "mixed" and len(all_concerns) <= 1:
            final_recommendation = "include"  # Minor concerns, still theoretical

        return Stage2Result(
            arxiv_id=arxiv_id,
            methodology=methodology,
            concerns=all_concerns,
            green_flags=all_green_flags,
            final_recommendation=final_recommendation,
            reason=f"Analyzed {len(section_results)} sections. {previous_assessment}",
            sections_analyzed=len(section_results),
            section_results=section_results,
        )

    def _extract_sections(self, markdown: str) -> list[dict]:
        """
        Extract sections from markdown, each with title and text.

        Returns list of {"title": str, "text": str} dicts.
        First section is intro/beginning if no explicit header found.
        """
        lines = markdown.split("\n")
        sections = []
        current_section = {"title": "Introduction", "text": ""}
        current_lines = []

        for line in lines:
            # Check if this is a header
            if re.match(r"^#{1,3}\s+", line):
                # Save previous section if it has content
                if current_lines:
                    current_section["text"] = "\n".join(current_lines)
                    sections.append(current_section)

                # Start new section
                title = line.lstrip("#").strip()
                # Clean up numbered sections like "1. Introduction" -> "Introduction"
                title = re.sub(r"^\d+\.?\s*", "", title)
                current_section = {"title": title, "text": ""}
                current_lines = []
            else:
                current_lines.append(line)

        # Don't forget the last section
        if current_lines:
            current_section["text"] = "\n".join(current_lines)
            sections.append(current_section)

        # If no sections found, treat entire document as one section
        if not sections:
            sections = [{"title": "Full Document", "text": markdown[:10000]}]

        return sections

    def _extract_headers(self, markdown: str) -> list[str]:
        """Extract section headers from markdown."""
        headers = []
        for line in markdown.split("\n"):
            if line.startswith("#"):
                header = line.lstrip("#").strip()
                if header and len(header) > 2:
                    headers.append(header)
        return headers[:20]

    async def filter_papers_async(
        self,
        papers: list[dict],
        markdown_dir: Path | None = None,
        max_concurrent: int = 5,
    ) -> list[FilterResult]:
        """
        Filter multiple papers with two-stage process.

        Args:
            papers: List of paper metadata dicts
            markdown_dir: Directory containing markdown files (for Stage 2)
            max_concurrent: Max concurrent LLM calls

        Returns:
            List of FilterResult objects
        """
        results = []
        semaphore = asyncio.Semaphore(max_concurrent)

        async def process_paper(paper: dict) -> FilterResult:
            async with semaphore:
                result = FilterResult(
                    arxiv_id=paper.get("arxiv_id", ""),
                    title=paper.get("title", ""),
                    category=paper.get("primary_category", ""),
                )

                # Stage 1: Abstract screening
                logger.info(f"Stage 1: {paper.get('arxiv_id')}")
                result.stage1 = await self.screen_abstract_async(paper)

                # Decide if Stage 2 is needed
                if result.stage1.recommendation == "include" and result.stage1.confidence == "high":
                    result.final_decision = "include"
                elif result.stage1.recommendation == "exclude" and result.stage1.confidence == "high":
                    result.final_decision = "exclude"
                elif result.stage1.recommendation == "borderline" or result.stage1.confidence != "high":
                    # Run Stage 2 if markdown is available
                    if markdown_dir:
                        md_path = markdown_dir / paper.get("arxiv_id", "") / "paper.md"
                        if md_path.exists():
                            logger.info(f"Stage 2: {paper.get('arxiv_id')}")
                            markdown = md_path.read_text()
                            result.stage2 = await self.deep_check_async(paper, markdown)
                            result.final_decision = result.stage2.final_recommendation
                        else:
                            # No markdown, use Stage 1 result
                            result.final_decision = (
                                "include" if result.stage1.theoretical_score >= 7 else "exclude"
                            )
                    else:
                        # No markdown dir, use Stage 1 score threshold
                        result.final_decision = (
                            "include" if result.stage1.theoretical_score >= 7 else "exclude"
                        )
                else:
                    result.final_decision = result.stage1.recommendation

                return result

        tasks = [process_paper(p) for p in papers]
        results = await asyncio.gather(*tasks)

        return list(results)

    def filter_papers(
        self,
        papers: list[dict],
        markdown_dir: Path | None = None,
    ) -> list[FilterResult]:
        """Sync wrapper for filter_papers_async."""
        return asyncio.run(self.filter_papers_async(papers, markdown_dir))


async def run_full_pipeline(
    category: str,
    start_date: str,
    end_date: str | None = None,
    max_papers: int = 100,
    target_count: int = 50,
    offset: int = 0,
    append: bool = False,
    output_dir: Path | None = None,
    llm_client: "LLMClient | None" = None,
    max_concurrent: int = 3,
) -> list[FilterResult]:
    """
    Run full integrated filtering pipeline for a category.

    Flow:
    1. Fetch papers from arXiv (metadata only)
    2. Run Stage 1 filtering on all papers
    3. For papers that pass Stage 1 (high confidence) OR are borderline:
       - Download PDF
       - Convert to markdown via DataLab
    4. For borderline papers: Run Stage 2 with markdown
    5. Return and save results

    Args:
        category: arXiv category (e.g., "math.CO")
        start_date: Start date in YYYY-MM-DD format
        end_date: End date (default: today)
        max_papers: Max papers to fetch from arXiv
        target_count: Target number of papers to include
        offset: Number of papers to skip (for fetching additional papers)
        append: If True, append to existing results instead of overwriting
        output_dir: Directory for outputs (default: scratch storage)
        llm_client: LLM client (default: OpenAI gpt-5)
        max_concurrent: Max concurrent operations

    Returns:
        List of FilterResult objects
    """
    from .arxiv_fetcher import fetch_papers
    from .pdf_converter import convert_pdf_async

    # Setup output directory
    if output_dir is None:
        output_dir = Path(
            os.environ.get("RT_FILTERED_DIR", "data/filtered")
        )
    output_dir = Path(output_dir) / category
    output_dir.mkdir(parents=True, exist_ok=True)
    papers_dir = output_dir / "papers"
    papers_dir.mkdir(exist_ok=True)

    # Setup LLM client
    if llm_client is None:
        from .llm_client import LLMClient

        llm_client = LLMClient(provider="openai", model="gpt-5")

    paper_filter = PaperFilter(llm_client)

    # Load existing results if appending
    existing_ids = set()
    if append:
        existing_file = output_dir / "all_results.json"
        if existing_file.exists():
            with open(existing_file) as f:
                existing_data = json.load(f)
                existing_ids = {p["arxiv_id"] for p in existing_data}
                logger.info(f"Loaded {len(existing_ids)} existing papers to append to")

    # Step 1: Fetch papers (metadata only, no PDFs yet)
    logger.info(f"Step 1: Fetching papers from arXiv for {category}...")
    if offset > 0:
        logger.info(f"Skipping first {offset} papers (offset)")
    papers = fetch_papers(
        category=category,
        start_date=start_date,
        end_date=end_date,
        max_results=max_papers,
        offset=offset,
        download_pdfs=False,  # Don't download yet
    )
    logger.info(f"Fetched {len(papers)} papers")

    if not papers:
        logger.warning("No papers found!")
        return []

    # Filter out papers we already have (if appending)
    if append and existing_ids:
        original_count = len(papers)
        papers = [p for p in papers if p["arxiv_id"] not in existing_ids]
        if len(papers) < original_count:
            logger.info(f"Filtered out {original_count - len(papers)} duplicate papers")

    # Step 2: Run Stage 1 on all papers
    logger.info(f"Step 2: Running Stage 1 filtering on {len(papers)} papers...")
    semaphore = asyncio.Semaphore(max_concurrent)

    async def stage1_filter(paper: dict) -> FilterResult:
        async with semaphore:
            result = FilterResult(
                arxiv_id=paper.get("arxiv_id", ""),
                title=paper.get("title", ""),
                category=paper.get("primary_category", category),
            )
            result.stage1 = await paper_filter.screen_abstract_async(paper)
            return result, paper

    tasks = [stage1_filter(p) for p in papers]
    stage1_outputs = await asyncio.gather(*tasks)

    # Categorize results
    to_include = []  # Pass with high confidence
    borderline = []  # Need Stage 2
    excluded = []  # Excluded with high confidence

    for result, paper in stage1_outputs:
        if result.stage1.recommendation == "include" and result.stage1.confidence == "high":
            result.final_decision = "include"
            to_include.append((result, paper))
        elif result.stage1.recommendation == "exclude" and result.stage1.confidence == "high":
            result.final_decision = "exclude"
            excluded.append((result, paper))
        else:
            # Borderline or low/medium confidence
            result.final_decision = "pending"
            borderline.append((result, paper))

    logger.info(
        f"Stage 1 results: {len(to_include)} include, {len(borderline)} borderline, {len(excluded)} exclude"
    )

    # Step 3: Download PDFs and convert for papers that need it
    papers_needing_conversion = to_include + borderline
    logger.info(f"Step 3: Converting {len(papers_needing_conversion)} papers to markdown...")

    async def download_and_convert(result: FilterResult, paper: dict) -> tuple[FilterResult, str | None]:
        """Download PDF and convert to markdown."""
        async with semaphore:
            arxiv_id = paper.get("arxiv_id", "")
            paper_dir = papers_dir / arxiv_id
            paper_dir.mkdir(parents=True, exist_ok=True)

            pdf_path = paper_dir / "paper.pdf"
            md_path = paper_dir / "paper.md"

            # Check if already converted
            if md_path.exists():
                logger.info(f"Using cached markdown for {arxiv_id}")
                return result, md_path.read_text()

            # Download PDF
            if not pdf_path.exists():
                pdf_url = paper.get("pdf_url")
                if pdf_url:
                    try:
                        import httpx

                        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
                            response = await client.get(pdf_url)
                            response.raise_for_status()
                            pdf_path.write_bytes(response.content)
                        logger.info(f"Downloaded PDF: {arxiv_id}")
                    except Exception as e:
                        logger.error(f"Failed to download {arxiv_id}: {e}")
                        return result, None

            # Convert to markdown
            try:
                markdown = await convert_pdf_async(pdf_path, paper_dir)
                logger.info(f"Converted to markdown: {arxiv_id}")
                return result, markdown
            except Exception as e:
                logger.error(f"Failed to convert {arxiv_id}: {e}")
                return result, None

    conversion_tasks = [download_and_convert(r, p) for r, p in papers_needing_conversion]
    conversion_results = await asyncio.gather(*conversion_tasks)

    # Step 4: Run Stage 2 for borderline papers
    borderline_ids = {r.arxiv_id for r, _ in borderline}
    logger.info(f"Step 4: Running Stage 2 on {len(borderline_ids)} borderline papers...")

    for result, markdown in conversion_results:
        if result.arxiv_id in borderline_ids and markdown:
            # Find the original paper metadata
            paper = next((p for _, p in borderline if p.get("arxiv_id") == result.arxiv_id), None)
            if paper:
                try:
                    result.stage2 = await paper_filter.deep_check_async(paper, markdown)
                    result.final_decision = result.stage2.final_recommendation
                    logger.info(
                        f"Stage 2 for {result.arxiv_id}: {result.final_decision} "
                        f"(analyzed {result.stage2.sections_analyzed} sections)"
                    )
                except Exception as e:
                    logger.error(f"Stage 2 failed for {result.arxiv_id}: {e}")
                    # Fall back to Stage 1 score
                    result.final_decision = (
                        "include" if result.stage1.theoretical_score >= 7 else "exclude"
                    )
        elif result.arxiv_id in borderline_ids and not markdown:
            # Conversion failed, use Stage 1 score
            result.final_decision = (
                "include" if result.stage1.theoretical_score >= 7 else "exclude"
            )

    # Collect all results
    all_results = [r for r, _ in stage1_outputs]

    # Step 5: Save results (merge with existing if appending)
    if append:
        # Load existing JSON results and merge
        existing_all = []
        existing_included = []
        existing_excluded = []

        all_results_path = output_dir / "all_results.json"
        if all_results_path.exists():
            with open(all_results_path) as f:
                existing_all = json.load(f)

        included_path = output_dir / "included_papers.json"
        if included_path.exists():
            with open(included_path) as f:
                existing_included = json.load(f)

        excluded_path = output_dir / "excluded_papers.json"
        if excluded_path.exists():
            with open(excluded_path) as f:
                existing_excluded = json.load(f)

        # Merge new results with existing
        new_all_json = existing_all + results_to_json(all_results)
        new_included = [r for r in all_results if r.final_decision == "include"]
        new_included_json = existing_included + results_to_json(new_included)
        new_excluded = [r for r in all_results if r.final_decision == "exclude"]
        new_excluded_json = existing_excluded + results_to_json(new_excluded)

        logger.info(f"New batch: {len(new_included)} included out of {len(all_results)} papers")
        logger.info(f"Total after merge: {len(new_included_json)} included, {len(new_excluded_json)} excluded")

        with open(all_results_path, "w") as f:
            json.dump(new_all_json, f, indent=2)
        with open(included_path, "w") as f:
            json.dump(new_included_json, f, indent=2)
        with open(excluded_path, "w") as f:
            json.dump(new_excluded_json, f, indent=2)

        included = new_included
        excluded_results = new_excluded
    else:
        included = [r for r in all_results if r.final_decision == "include"]
        logger.info(f"Final results: {len(included)} included out of {len(all_results)} papers")

        # Save all results
        all_results_path = output_dir / "all_results.json"
        with open(all_results_path, "w") as f:
            json.dump(results_to_json(all_results), f, indent=2)

        # Save included papers
        included_path = output_dir / "included_papers.json"
        with open(included_path, "w") as f:
            json.dump(results_to_json(included), f, indent=2)

        # Save excluded papers
        excluded_results = [r for r in all_results if r.final_decision == "exclude"]
        excluded_path = output_dir / "excluded_papers.json"
        with open(excluded_path, "w") as f:
            json.dump(results_to_json(excluded_results), f, indent=2)

    # Step 6: Reorganize papers into included/excluded folders
    # Also filter out papers that exceed token limit
    papers_dir = output_dir / "papers"
    included_dir = output_dir / "included"
    excluded_dir = output_dir / "excluded"

    if papers_dir.exists():
        included_dir.mkdir(exist_ok=True)
        excluded_dir.mkdir(exist_ok=True)

        # Move included papers (checking length limit)
        too_long_count = 0
        for r in included:
            src = papers_dir / r.arxiv_id
            if src.exists():
                md_path = src / "paper.md"
                # Check if paper exceeds token limit
                if is_paper_too_long(md_path):
                    too_long_count += 1
                    r.final_decision = "exclude"
                    r.exclusion_reason = f"Paper exceeds {MAX_TOKENS:,} token limit"
                    dst = excluded_dir / r.arxiv_id
                    src.rename(dst)
                    logger.info(f"Excluded {r.arxiv_id}: exceeds token limit")
                else:
                    dst = included_dir / r.arxiv_id
                    src.rename(dst)

        if too_long_count > 0:
            logger.info(f"Excluded {too_long_count} papers for exceeding token limit")

        # Move excluded papers
        for r in excluded_results:
            src = papers_dir / r.arxiv_id
            if src.exists():
                dst = excluded_dir / r.arxiv_id
                src.rename(dst)

        # Remove empty papers directory
        try:
            papers_dir.rmdir()
        except OSError:
            pass  # Directory not empty or doesn't exist

        logger.info(
            f"Organized papers: {len(list(included_dir.iterdir()))} included, "
            f"{len(list(excluded_dir.iterdir()))} excluded"
        )

    logger.info(f"Results saved to {output_dir}")

    return all_results


def run_pipeline_sync(
    category: str,
    start_date: str,
    end_date: str | None = None,
    max_papers: int = 100,
    target_count: int = 50,
    offset: int = 0,
    append: bool = False,
    output_dir: Path | None = None,
    llm_client: "LLMClient | None" = None,
) -> list[FilterResult]:
    """Sync wrapper for run_full_pipeline."""
    return asyncio.run(
        run_full_pipeline(
            category=category,
            start_date=start_date,
            end_date=end_date,
            max_papers=max_papers,
            target_count=target_count,
            offset=offset,
            append=append,
            output_dir=output_dir,
            llm_client=llm_client,
        )
    )


def results_to_json(results: list[FilterResult]) -> list[dict]:
    """Convert FilterResult objects to JSON-serializable dicts."""
    output = []
    for r in results:
        d = {
            "arxiv_id": r.arxiv_id,
            "title": r.title,
            "category": r.category,
            "final_decision": r.final_decision,
        }
        if r.stage1:
            d["stage1"] = {
                "theoretical_score": r.stage1.theoretical_score,
                "red_flags_found": r.stage1.red_flags_found,
                "green_flags_found": r.stage1.green_flags_found,
                "recommendation": r.stage1.recommendation,
                "confidence": r.stage1.confidence,
                "reason": r.stage1.reason,
            }
        if r.stage2:
            d["stage2"] = {
                "methodology": r.stage2.methodology,
                "concerns": r.stage2.concerns,
                "green_flags": r.stage2.green_flags,
                "final_recommendation": r.stage2.final_recommendation,
                "reason": r.stage2.reason,
                "sections_analyzed": r.stage2.sections_analyzed,
            }
        output.append(d)
    return output


if __name__ == "__main__":
    # Quick test with a sample paper
    from .llm_client import LLMClient

    client = LLMClient(provider="anthropic")
    filter = PaperFilter(client)

    test_paper = {
        "arxiv_id": "test123",
        "title": "A New Bound on Graph Coloring",
        "primary_category": "math.CO",
        "abstract": """We prove a new upper bound on the chromatic number of graphs
        with bounded maximum degree. Our main theorem shows that for any graph G
        with maximum degree Δ, the chromatic number χ(G) ≤ Δ + 1 - ε for some
        explicit ε > 0 depending only on the girth. The proof uses a novel
        probabilistic argument combined with the Lovász Local Lemma.""",
    }

    result = filter.screen_abstract(test_paper)
    print(f"Recommendation: {result.recommendation}")
    print(f"Score: {result.theoretical_score}")
    print(f"Green flags: {result.green_flags_found}")
    print(f"Reason: {result.reason}")
