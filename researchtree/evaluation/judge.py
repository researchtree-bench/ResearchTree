"""
API-based evaluation: answer a node's problem with one model and score the answer against each
reference solution beneath it with a judge model, through the OpenAI or Anthropic API.

This is the earlier, API-only evaluation path with the same rubric. The results in the paper were
produced by the agent workflow in workflows/eval_split.js (blind solver with a Python sandbox, one
judge call per lineage); use `python -m researchtree.runs` to prepare and score such runs.
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field

from ..llm_client import LLMClient, UsageStats

logger = logging.getLogger(__name__)


@dataclass
class JudgeResult:
    """Result from judging a model answer against a leaf solution."""
    score: float  # 0.0 to 1.0
    reasoning: str
    leaf_id: str
    leaf_problem: str
    usage: UsageStats = field(default_factory=UsageStats)


@dataclass
class EvaluationResult:
    """Full evaluation result for a node."""
    node_id: str
    node_problem: str
    model_answer: str
    weighted_score: float  # Weighted average across all descendant leaves
    leaf_scores: list[JudgeResult]
    answer_usage: UsageStats = field(default_factory=UsageStats)
    judge_usage: UsageStats = field(default_factory=UsageStats)

    @property
    def total_usage(self) -> UsageStats:
        return self.answer_usage + self.judge_usage


# System prompt for model being evaluated
MODEL_SYSTEM_PROMPT = """You are solving a research problem from a theoretical paper.

The problem is part of a hierarchical decomposition of a larger research question. Your task is to:
1. Carefully analyze what the problem is asking
2. Explore all relevant directions thoroughly
3. Provide a detailed, complete answer that covers all aspects

Since this comes from a research paper, you should:
- Define all terms and notation you use
- Show your reasoning step by step with full mathematical derivations
- Write out all proofs in complete detail - do not skip steps or say "it follows that"
- Include all intermediate calculations and algebraic manipulations
- Cover edge cases and special considerations
- Be comprehensive - your answer should contain all the details needed to fully address the problem

Do not be brief. A thorough, detailed answer with complete mathematical proofs and derivations is required. Treat this as if you are writing a complete solution for a research-level exam where every step must be justified."""


# System prompt for judge
JUDGE_SYSTEM_PROMPT = """You are evaluating whether a model's answer to a research problem contains the key elements needed to derive a specific leaf solution.

You will be given:
1. Context from the source paper (to help you understand terminology and notation)
2. The model's answer to a general research problem
3. A specific leaf problem (a subproblem of the general problem)
4. The ground truth solution to that leaf problem

Your task is to score how well the model's answer covers the leaf solution:

Scoring rubric:
- 0.9-1.0: All key elements present - definitions, main steps, and results align with the leaf solution
- 0.7-0.9: Right direction, good foundation, most details present, missing a few specifics
- 0.4-0.6: Core insight present, heading toward the solution, but significant details missing
- 0.1-0.3: Tangentially related concepts, not really building toward this solution
- 0.0-0.1: Unrelated or contradicts the solution

Focus on:
- Comprehensiveness: Does the answer address what the leaf problem requires?
- Details: Are the key steps, definitions, and results present?
- Direction: Is the answer building a foundation toward this solution?

Respond with JSON:
{
  "score": <float 0.0-1.0>,
  "reasoning": "<brief explanation of score>"
}"""


class EvaluationJudge:
    """Evaluates model answers against tree leaf solutions."""

    def __init__(
        self,
        answer_model: str = "gpt-5-nano",
        judge_model: str = "gpt-5.1-2025-11-13",
        provider: str = "openai",
        paper_content: str = "",
    ):
        self.answer_client = LLMClient(provider=provider, model=answer_model)
        self.judge_client = LLMClient(provider=provider, model=judge_model)
        self.paper_content = paper_content  # Paper markdown for judge context

        # Track cumulative usage
        self.total_answer_usage = UsageStats()
        self.total_judge_usage = UsageStats()

    async def generate_answer(
        self,
        problem: str,
        max_tokens: int = 80000,  # Match upper bound of paper length
    ) -> tuple[str, UsageStats]:
        """Generate model answer for a problem."""
        answer, usage = await self.answer_client.complete_async_with_usage(
            prompt=problem,
            system=MODEL_SYSTEM_PROMPT,
            max_tokens=max_tokens,
        )
        self.total_answer_usage = self.total_answer_usage + usage
        return answer, usage

    async def judge_answer(
        self,
        model_answer: str,
        leaf_problem: str,
        leaf_solution: str,
        leaf_id: str,
    ) -> JudgeResult:
        """Judge how well the model answer covers a leaf solution."""
        # Include full paper context for judge
        paper_context = ""
        if self.paper_content:
            paper_context = f"""## Paper Context (for understanding terminology and notation):
{self.paper_content}

---

"""

        prompt = f"""{paper_context}## Model's Answer to General Problem:
{model_answer}

---

## Leaf Problem (Subproblem):
{leaf_problem}

## Ground Truth Leaf Solution:
{leaf_solution}

---

Score how well the model's answer covers this leaf solution (0.0-1.0).
Respond with JSON: {{"score": <float>, "reasoning": "<explanation>"}}"""

        response, usage = await self.judge_client.complete_async_with_usage(
            prompt=prompt,
            system=JUDGE_SYSTEM_PROMPT,
            max_tokens=10000,
        )
        self.total_judge_usage = self.total_judge_usage + usage

        # Parse judge response
        try:
            # Handle markdown code blocks
            text = response.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                lines = [l for l in lines if not l.strip().startswith("```")]
                text = "\n".join(lines)

            result = json.loads(text)
            score = float(result.get("score", 0.0))
            reasoning = result.get("reasoning", "")
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse judge response: {e}")
            score = 0.0
            reasoning = f"Parse error: {response[:200]}"

        # Ensure leaf_problem is a string for storage
        if isinstance(leaf_problem, dict):
            leaf_problem_str = str(leaf_problem.get("problem_statement", leaf_problem))[:200]
        else:
            leaf_problem_str = str(leaf_problem)[:200]

        return JudgeResult(
            score=score,
            reasoning=reasoning,
            leaf_id=leaf_id,
            leaf_problem=leaf_problem_str,
            usage=usage,
        )

    async def evaluate_node(
        self,
        node: dict,
        leaves_with_weights: list[tuple[dict, float]],
        max_concurrent_judges: int = 5,
    ) -> EvaluationResult:
        """
        Evaluate a model on a node problem against its descendant leaves.

        Args:
            node: Node dict with 'problem_statement', 'id'
            leaves_with_weights: List of (leaf_dict, weight) tuples
            max_concurrent_judges: Max parallel judge calls

        Returns:
            EvaluationResult with weighted score and per-leaf scores
        """
        # Generate model answer
        problem = node.get("problem_statement", "")
        model_answer, answer_usage = await self.generate_answer(problem)

        # Judge against each leaf with concurrency limit
        semaphore = asyncio.Semaphore(max_concurrent_judges)

        async def judge_one(leaf: dict, weight: float) -> tuple[JudgeResult, float]:
            async with semaphore:
                sol = leaf.get("solution", "")
                if isinstance(sol, dict):
                    sol = sol.get("solution", "")

                result = await self.judge_answer(
                    model_answer=model_answer,
                    leaf_problem=leaf.get("problem_statement", ""),
                    leaf_solution=sol,
                    leaf_id=leaf.get("id", "unknown"),
                )
                return result, weight

        # Run all judge calls
        tasks = [judge_one(leaf, w) for leaf, w in leaves_with_weights]
        results = await asyncio.gather(*tasks)

        # Calculate weighted score
        leaf_scores = []
        total_weight = 0.0
        weighted_sum = 0.0
        total_judge_usage = UsageStats()

        for result, weight in results:
            leaf_scores.append(result)
            weighted_sum += result.score * weight
            total_weight += weight
            total_judge_usage = total_judge_usage + result.usage

        weighted_score = weighted_sum / total_weight if total_weight > 0 else 0.0

        return EvaluationResult(
            node_id=node.get("id", "unknown"),
            node_problem=problem[:500],
            model_answer=model_answer,
            weighted_score=weighted_score,
            leaf_scores=leaf_scores,
            answer_usage=answer_usage,
            judge_usage=total_judge_usage,
        )

    def get_usage_summary(self) -> dict:
        """Get summary of all usage so far."""
        return {
            "answer_model": self.answer_client.model,
            "judge_model": self.judge_client.model,
            "answer_usage": self.total_answer_usage.to_dict(),
            "judge_usage": self.total_judge_usage.to_dict(),
            "total_credits": self.total_answer_usage.credits_used + self.total_judge_usage.credits_used,
        }
