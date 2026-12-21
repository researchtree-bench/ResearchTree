"""
PDF to Markdown converter using DataLab API.

Wraps the DataLab SDK for converting arXiv PDFs to markdown
with optional image extraction.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()


def get_api_key() -> str:
    """Get DataLab API key from environment."""
    api_key = os.getenv("DATALAB_API_KEY")
    if not api_key:
        raise ValueError(
            "DataLab API key required. Set DATALAB_API_KEY environment variable "
            "or create a .env file with DATALAB_API_KEY=your_key"
        )
    return api_key


def convert_pdf(
    pdf_path: Path,
    output_dir: Path | None = None,
) -> str:
    """
    Convert a PDF to markdown using DataLab API.

    Args:
        pdf_path: Path to the PDF file
        output_dir: Optional directory to save markdown and images

    Returns:
        Markdown content as string
    """
    from datalab_sdk import DatalabClient

    api_key = get_api_key()
    client = DatalabClient(api_key=api_key)

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    logger.info(f"Converting: {pdf_path.name}")

    # Convert
    result = client.convert(str(pdf_path))
    markdown = result.markdown

    # Save outputs if output_dir specified
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save markdown manually to ensure correct location
        md_path = output_dir / "paper.md"
        md_path.write_text(markdown)
        logger.info(f"Saved markdown to: {md_path}")

        # Save images if present
        if hasattr(result, "images") and result.images:
            images_dir = output_dir / "images"
            images_dir.mkdir(exist_ok=True)
            for img_name, img_data in result.images.items():
                img_path = images_dir / img_name
                # img_data might be bytes or base64 string
                if isinstance(img_data, str):
                    import base64
                    img_path.write_bytes(base64.b64decode(img_data))
                else:
                    img_path.write_bytes(img_data)
            logger.info(f"Saved {len(result.images)} images to: {images_dir}")

    return markdown


async def convert_pdf_async(
    pdf_path: Path,
    output_dir: Path | None = None,
) -> str:
    """
    Async version of convert_pdf.

    Args:
        pdf_path: Path to the PDF file
        output_dir: Optional directory to save markdown and images

    Returns:
        Markdown content as string
    """
    from datalab_sdk import AsyncDatalabClient

    api_key = get_api_key()

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    logger.info(f"Converting (async): {pdf_path.name}")

    async with AsyncDatalabClient(api_key=api_key) as client:
        result = await client.convert(str(pdf_path))

    markdown = result.markdown

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save markdown manually to ensure correct location
        md_path = output_dir / "paper.md"
        md_path.write_text(markdown)

        # Save images if present
        if hasattr(result, "images") and result.images:
            import base64
            images_dir = output_dir / "images"
            images_dir.mkdir(exist_ok=True)
            for img_name, img_data in result.images.items():
                img_path = images_dir / img_name
                if isinstance(img_data, str):
                    img_path.write_bytes(base64.b64decode(img_data))
                else:
                    img_path.write_bytes(img_data)

    return markdown


async def batch_convert_async(
    pdf_paths: list[Path],
    output_base_dir: Path,
) -> dict[Path, str | None]:
    """
    Convert multiple PDFs asynchronously.

    Args:
        pdf_paths: List of PDF paths to convert
        output_base_dir: Base directory for outputs (each PDF gets a subdirectory)

    Returns:
        Dict mapping pdf_path -> markdown content or None if failed
    """
    import asyncio

    from datalab_sdk import AsyncDatalabClient

    api_key = get_api_key()
    results = {}

    async def convert_one(client, pdf_path: Path):
        try:
            output_dir = output_base_dir / pdf_path.stem
            output_dir.mkdir(parents=True, exist_ok=True)

            result = await client.convert(str(pdf_path))

            # Save markdown manually
            md_path = output_dir / "paper.md"
            md_path.write_text(result.markdown)

            # Save images if present
            if hasattr(result, "images") and result.images:
                import base64
                images_dir = output_dir / "images"
                images_dir.mkdir(exist_ok=True)
                for img_name, img_data in result.images.items():
                    img_path = images_dir / img_name
                    if isinstance(img_data, str):
                        img_path.write_bytes(base64.b64decode(img_data))
                    else:
                        img_path.write_bytes(img_data)

            logger.info(f"Converted: {pdf_path.name}")
            return pdf_path, result.markdown
        except Exception as e:
            logger.error(f"Failed to convert {pdf_path}: {e}")
            return pdf_path, None

    async with AsyncDatalabClient(api_key=api_key) as client:
        tasks = [convert_one(client, p) for p in pdf_paths]
        completed = await asyncio.gather(*tasks)

    for pdf_path, markdown in completed:
        results[pdf_path] = markdown

    return results


if __name__ == "__main__":
    # Quick test - requires DATALAB_API_KEY to be set
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pdf_converter.py <pdf_path>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    markdown = convert_pdf(pdf_path)
    print(f"Converted {pdf_path.name}")
    print(f"Markdown length: {len(markdown)} chars")
