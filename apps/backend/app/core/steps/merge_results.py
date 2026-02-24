"""
结果合并步骤
"""

from typing import Dict, Any, List, Optional, Callable
from pathlib import Path
import json
import os

from app.core.flows.base import ProcessingContext
from app.utils.logger import logger


class MergeResultsStepInput:
    ocr_result_path: str

    def __init__(self, ocr_result_path: str) -> None:
        self.ocr_result_path = ocr_result_path



async def merge_results(
    context: ProcessingContext,
    input: MergeResultsStepInput,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    合并OCR结果

    Args:
        context: 处理上下文
        input: MergeResultsStepInput，包含 ocr_result_path
        progress_callback: 进度回调函数

    Returns:
        Dict[str, Any]: 合并后的结果
    """
    task_id = context.task_id
    output_format = context.output_format
    output_dir = context.get_output_dir()
    result_path = input.ocr_result_path
    logger.info(f"[{task_id}] Starting result merge")

    try:
        if progress_callback:
            await progress_callback(0.0, "Initializing merge")

        # 从文件读取OCR结果
        ocr_results = {}
        try:
            with open(result_path, "r", encoding="utf-8") as f:
                result_data = json.load(f)
                ocr_results.update(result_data)
        except Exception as e:
            logger.error(
                f"[{task_id}] Failed to read OCR result from {result_path}: {e}"
            )

        # 根据输出格式进行合并
        md_output_path, json_output_path = await _merge_to_markdown(
            context, ocr_results, output_dir, progress_callback
        )

        if progress_callback:
            await progress_callback(100.0, "Merge completed")

        result = {
            "md_output_path": md_output_path,
            "json_output_path": json_output_path,
            "output_files": [md_output_path, json_output_path],
            "metadata": {
                "format": output_format,
                "total_pages": len(ocr_results.get("pages", [])),
            },
        }

        logger.info(
            f"[{task_id}] Result merge completed: md_output_path:{md_output_path},json_output_path:{json_output_path}"
        )

        return result

    except Exception as e:
        logger.error(f"[{task_id}] Result merge failed: {e}")
        raise


async def _merge_to_markdown(
    context: ProcessingContext,
    ocr_results: Dict[str, Any],
    output_dir: str,
    progress_callback: Optional[Callable[[float, str], None]] = None,
):
    """合并为Markdown格式，图像描述（caption）与图像位置保持一致。

    Markdown output uses HTML <figure>/<figcaption> so the AI-generated
    caption sits semantically *inside* the image block, right where the
    image appeared in the original PDF.  The JSON layout output carries an
    explicit ``caption`` field on every image block so downstream consumers
    can access the caption without parsing HTML.
    """
    pages = ocr_results.get("pages", [])

    markdown_lines = []
    result: Dict[str, Any] = {}
    result["metadata"] = context.metadata
    merge_res_layout: List[Dict[str, Any]] = []

    total_pages = len(pages)
    last_page_i = 0  # used for progress reporting outside the loop

    for page_i, page in enumerate(pages):
        last_page_i = page_i
        layout = page.get("layout", {}).get("blocks", [])

        for block in layout:
            raw_content = block.get("content", "") or ""
            layout_type = block.get("layout_type", "")
            caption: str = block.get("caption", "") or ""  # set by caption_images step

            if layout_type == "image":
                img_name = block.get("image_path")
                if img_name and not os.path.isabs(img_name):
                    img_name = os.path.abspath(img_name)

                img_src = (
                    f"http://localhost:8000/api/v1/tasks/file?path={img_name}"
                    if img_name
                    else ""
                )

                # alt attribute: use the caption so screen-readers / plain-text
                # renderers see meaningful text even without the <figcaption>.
                alt_text = caption if caption else "Image"

                if caption:
                    # Semantic figure with inline caption — caption is placed
                    # right at the image's position in the document.
                    text = (
                        f'<figure style="text-align:center;margin:1em 0;">'
                        f'<img src="{img_src}" alt="{alt_text}" style="max-width:100%;"/>'
                        f'<figcaption style="font-style:italic;color:#555;">'
                        f'📷 {caption}'
                        f'</figcaption>'
                        f'</figure>'
                    )
                else:
                    # No caption available — render a plain centred image.
                    text = (
                        f'<figure style="text-align:center;margin:1em 0;">'
                        f'<img src="{img_src}" alt="{alt_text}" style="max-width:100%;"/>'
                        f'</figure>'
                    )
            else:
                text = raw_content

            markdown_lines.append(f"{text}\n\n")

            # JSON layout block — image blocks carry a dedicated ``caption`` field.
            layout_block: Dict[str, Any] = {
                "block_type": layout_type,
                "block_content": text,
                "bbox": block.get("layout_box"),
                "block_id": block.get("index"),
                "page_index": block.get("page_index"),
            }
            if layout_type == "image":
                layout_block["caption"] = caption          # "" when not captioned
                layout_block["image_path"] = block.get("image_path", "")

            merge_res_layout.append(layout_block)

    if progress_callback:
        await progress_callback(100.0, f"Merging page {last_page_i + 1}/{total_pages}")

    result["full_markdown"] = "".join(markdown_lines)
    result["layout"] = merge_res_layout

    # ── Write Markdown ────────────────────────────────────────────────────────
    md_output_path = str(Path(output_dir) / "result.md")
    with open(md_output_path, "w", encoding="utf-8") as f:
        f.writelines(markdown_lines)

    # ── Write JSON ────────────────────────────────────────────────────────────
    json_output_path = str(Path(output_dir) / "merged.json")
    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return md_output_path, json_output_path
