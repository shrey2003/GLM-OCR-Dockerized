"""
Caption Images Step
===================
Post-OCR step that iterates over all "image" blocks in the OCR result,
crops the corresponding region from the page image, and generates a
text caption using the vLLM vision model via CaptionClient.

This step is optional.  It is inserted into the pipeline only when the
task was submitted with  ``caption_images=true``  (or the boolean equivalent
stored in ``context.ocr_config["caption_images"]``).

After this step runs, each image block in the OCR result will have a
non-None ``caption`` key that the merge step picks up to embed in the
generated Markdown.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.core.caption_client import CaptionClient
from app.core.flows.base import ProcessingContext
from app.utils.logger import logger


class CaptionImagesStepInput:
    """Input data for the caption-images step.

    Args:
        ocr_result_path: Path to the ``ocr_result.json`` written by
                         the layout_ocr step.
    """

    def __init__(self, ocr_result_path: str) -> None:
        self.ocr_result_path = ocr_result_path


async def caption_images(
    context: ProcessingContext,
    input: CaptionImagesStepInput,
    caption_prompt: Optional[str] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Caption all image blocks discovered during the OCR step.

    Reads ``ocr_result.json``, finds every block where
    ``layout_type == "image"`` and an ``image_path`` exists, calls
    CaptionClient to generate a description, then writes the updated
    JSON back to the same file.

    Args:
        context:          Processing context (carries task_id, output dir, …).
        input:            Step input holding the path to ``ocr_result.json``.
        caption_prompt:   Optional override prompt passed to the VLM.
        progress_callback: Async progress callback ``(pct, msg) -> None``.

    Returns:
        Dict with ``total_captioned`` and ``ocr_result_path`` keys.
    """
    task_id = context.task_id
    logger.info(f"[{task_id}] Starting caption-images step")

    # ── Load OCR result ───────────────────────────────────────────────────────
    result_path = Path(input.ocr_result_path)
    if not result_path.exists():
        logger.warning(f"[{task_id}] ocr_result.json not found – skipping captioning")
        return {"total_captioned": 0, "ocr_result_path": input.ocr_result_path}

    with open(result_path, "r", encoding="utf-8") as f:
        ocr_data: Dict[str, Any] = json.load(f)

    pages: List[Dict[str, Any]] = ocr_data.get("pages", [])

    # ── Gather all image blocks ───────────────────────────────────────────────
    image_blocks: List[Dict[str, Any]] = []
    for page in pages:
        for block in page.get("layout", {}).get("blocks", []):
            if block.get("layout_type") == "image" and block.get("image_path"):
                image_blocks.append(block)

    total = len(image_blocks)
    if total == 0:
        logger.info(f"[{task_id}] No image blocks found – nothing to caption")
        return {"total_captioned": 0, "ocr_result_path": str(result_path)}

    logger.info(f"[{task_id}] Found {total} image block(s) to caption")

    # ── Caption each image ────────────────────────────────────────────────────
    client = CaptionClient()
    captioned = 0

    for idx, block in enumerate(image_blocks):
        img_path = block["image_path"]
        try:
            caption = await client.caption_image_path(img_path, prompt=caption_prompt)
            block["caption"] = caption
            if caption:
                captioned += 1
                logger.debug(
                    f"[{task_id}] Block {block.get('index')} caption: {caption[:80]}…"
                )
            else:
                block["caption"] = ""
                logger.warning(
                    f"[{task_id}] Empty caption returned for block {block.get('index')}"
                )
        except Exception as exc:
            logger.error(
                f"[{task_id}] Failed to caption block {block.get('index')}: {exc}"
            )
            block["caption"] = ""

        if progress_callback:
            pct = ((idx + 1) / total) * 100.0
            await progress_callback(pct, f"Captioning image {idx + 1}/{total}")

    # ── Write updated OCR result back to disk ─────────────────────────────────
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(ocr_data, f, ensure_ascii=False, indent=2)

    logger.info(
        f"[{task_id}] Caption step complete: {captioned}/{total} images captioned"
    )

    return {
        "total_captioned": captioned,
        "ocr_result_path": str(result_path),
    }
