"""
ArXiv paper fetcher for the research benchmark pipeline.

Fetches papers from arXiv API by category and date range,
downloads PDFs, and saves metadata.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import arxiv
import httpx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ArXiv API rate limit: 1 request per 3 seconds
RATE_LIMIT_DELAY = 3.0

# Target categories from the benchmark spec
TARGET_CATEGORIES = [
    # Physics Theory
    "math-ph",
    "cond-mat.stat-mech",
    "hep-th",
    "quant-ph",
    "nlin.SI",
    # Pure Mathematics
    "math.CO",
    "math.PR",
    "math.ST",
    "math.NT",
    # Theoretical CS
    "cs.CC",
    "cs.IT",
    "cs.GT",
    # Applied Theory
    "math.OC",
    "stat.ML",
    "econ.TH",
]


def fetch_papers(
    category: str,
    start_date: str,
    end_date: str | None = None,
    max_results: int = 100,
    offset: int = 0,
    download_pdfs: bool = True,
    output_dir: Path | None = None,
) -> list[dict]:
    """
    Fetch papers from arXiv by category and date range.

    Args:
        category: arXiv category (e.g., "math.CO", "cs.CC")
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format (default: today)
        max_results: Maximum number of papers to fetch
        offset: Number of papers to skip (for pagination/appending)
        download_pdfs: Whether to download PDFs
        output_dir: Directory to save PDFs and metadata

    Returns:
        List of paper metadata dicts
    """
    if category not in TARGET_CATEGORIES:
        logger.warning(f"Category {category} not in target list: {TARGET_CATEGORIES}")

    # Parse dates
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    if end_date:
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    else:
        end_dt = datetime.now()

    # Build arXiv query
    # Using submittedDate for filtering by submission date
    query = f"cat:{category}"

    logger.info(f"Searching arXiv for {category} papers from {start_date} to {end_date or 'today'}")

    # Create arXiv client
    client = arxiv.Client(
        page_size=100,
        delay_seconds=RATE_LIMIT_DELAY,
        num_retries=3,
    )

    search = arxiv.Search(
        query=query,
        max_results=(max_results + offset) * 2,  # Fetch more to account for date filtering and offset
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )

    papers = []
    pdf_download_errors = []
    skipped = 0

    for result in client.results(search):
        # Skip papers for offset (pagination)
        if skipped < offset:
            skipped += 1
            continue
        # Filter by date
        paper_date = result.published.replace(tzinfo=None)
        if paper_date < start_dt:
            # Papers are sorted by date descending, so we can stop if we've gone too far back
            continue
        if paper_date > end_dt:
            continue

        # Extract arxiv ID (e.g., "2506.12345")
        arxiv_id = result.entry_id.split("/")[-1]
        # Remove version suffix if present
        arxiv_id = arxiv_id.split("v")[0]

        paper_meta = {
            "arxiv_id": arxiv_id,
            "title": result.title,
            "abstract": result.summary,
            "authors": [author.name for author in result.authors],
            "categories": result.categories,
            "primary_category": result.primary_category,
            "published": result.published.isoformat(),
            "updated": result.updated.isoformat() if result.updated else None,
            "pdf_url": result.pdf_url,
            "comment": result.comment,
        }

        papers.append(paper_meta)

        # Download PDF if requested
        if download_pdfs and output_dir:
            paper_dir = output_dir / arxiv_id
            paper_dir.mkdir(parents=True, exist_ok=True)

            pdf_path = paper_dir / "paper.pdf"
            if not pdf_path.exists():
                try:
                    download_pdf(result.pdf_url, pdf_path)
                    logger.info(f"Downloaded: {arxiv_id}")
                except Exception as e:
                    logger.error(f"Failed to download {arxiv_id}: {e}")
                    pdf_download_errors.append(arxiv_id)

            # Save metadata
            meta_path = paper_dir / "metadata.json"
            with open(meta_path, "w") as f:
                json.dump(paper_meta, f, indent=2)

        if len(papers) >= max_results:
            break

        # Rate limiting
        time.sleep(RATE_LIMIT_DELAY)

    logger.info(f"Fetched {len(papers)} papers from {category}")
    if pdf_download_errors:
        logger.warning(f"PDF download errors: {pdf_download_errors}")

    return papers


def download_pdf(url: str, output_path: Path, timeout: float = 60.0) -> None:
    """Download a PDF from URL to local path."""
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        response = client.get(url)
        response.raise_for_status()
        output_path.write_bytes(response.content)


def list_categories() -> list[str]:
    """Return list of target categories."""
    return TARGET_CATEGORIES.copy()


if __name__ == "__main__":
    # Quick test
    papers = fetch_papers(
        category="math.CO",
        start_date="2025-06-01",
        max_results=5,
        download_pdfs=False,
    )
    for p in papers:
        print(f"{p['arxiv_id']}: {p['title'][:60]}...")
