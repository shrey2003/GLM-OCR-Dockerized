"""
Pipeline处理流程实现

流程：PDF转图片 -> 版面分析和OCR识别 -> [可选] 图像描述生成 -> 结果合并
"""

import os
from typing import Dict, Any
from pathlib import Path

from app.core.flows.base import FlowFactory, TaskProcessingFlow, ProcessingContext
from app.core.steps.pdf_to_image import PdfToImageStepInput, pdf_to_image
from app.core.steps.layout_ocr import LayoutOcrStepInput, layout_and_ocr
from app.core.steps.merge_results import MergeResultsStepInput, merge_results
from app.core.steps.caption_images import CaptionImagesStepInput, caption_images

from app.utils.logger import logger
from app.utils.config import settings


class PipelineFlow(TaskProcessingFlow):
    """
    Pipeline处理流程

    处理步骤：
    1. PDF转图片      (0-20%)
    2. 版面分析+OCR   (20-80%)
    3. 图像描述生成   (80-90%, optional – set caption_images=true in ocr_config)
    4. 结果合并       (90-100%)
    """

    # 步骤权重配置（不含可选字幕步骤时合计100%）
    STEP_WEIGHTS = {
        "pdf_to_image": 0.20,   # 20%
        "layout_and_ocr": 0.60, # 60%
        "caption_images": 0.10, # 10% (only when captioning is enabled)
        "result_merge": 0.10,   # 10%
    }

    async def process(self) -> Dict[str, Any]:
        """执行完整的Pipeline流程"""

        logger.info(f"[{self.context.task_id}] Starting Pipeline flow")

        # 是否启用图像描述生成
        caption_enabled = bool(
            (self.context.ocr_config or {}).get("caption_images", False)
        )
        caption_prompt = (self.context.ocr_config or {}).get("caption_prompt", None)

        # Recalculate weights so they always sum to 1.0
        if caption_enabled:
            weights = self.STEP_WEIGHTS.copy()
        else:
            weights = {
                "pdf_to_image":  0.20,
                "layout_and_ocr": 0.65,
                "caption_images": 0.00,
                "result_merge":  0.15,
            }

        # 准备输出目录
        output_dir = self._prepare_output_dir()
        self.context.set_output_dir(output_dir)

        # 步骤1: PDF转图片 (0-20%)
        pdf_result = await self._step_pdf_to_image(weights)
        self.context.set("pdf_result", pdf_result)
        self.context.set("metadata", pdf_result.get("metadata"))
        self.context.metadata = pdf_result.get("metadata")

        # 步骤2: 版面分析和OCR处理 (20-80% / 20-85%)
        ocr_results = await self._step_layout_and_ocr(pdf_result, weights)
        self.context.set("ocr_results", ocr_results)

        # 步骤3 (可选): 图像描述生成
        if caption_enabled:
            await self._step_caption_images(ocr_results, weights, caption_prompt)

        # 步骤4: 结果合并
        final_result = await self._step_result_merge(ocr_results, weights)

        logger.info(f"[{self.context.task_id}] Pipeline flow completed")

        return {
            "success": True,
            "md_output_path": final_result["md_output_path"],
            "json_output_path": final_result["json_output_path"],
            "output_files": final_result.get("output_files", []),
            "metadata": final_result.get("metadata", {}),
        }

    def _prepare_output_dir(self) -> str:
        """准备输出目录"""
        output_base = Path(settings.OUTPUT_DIR) / self.context.task_id
        output_base.mkdir(parents=True, exist_ok=True)
        return str(output_base)

    async def _step_pdf_to_image(self, weights: Dict[str, float]) -> Dict[str, Any]:
        """步骤1: PDF转图片"""
        step_name = "pdf_to_image"
        logger.info(f"[{self.context.task_id}] Starting step: {step_name}")

        await self.update_progress(
            step_name=step_name,
            progress=0.0,
            overall_progress=0.0,
            message="Converting PDF to images",
        )

        result = await pdf_to_image(
            context=self.context,
            input=PdfToImageStepInput(
                file_path=self.context.file_path,
                output_dir=self.context.get_output_dir(),
                dpi=self.context.ocr_config.get("dpi", 200),
                format=self.context.ocr_config.get("image_format", "png"),
            ),
            progress_callback=lambda p, msg: self.update_progress(
                step_name=step_name,
                progress=p,
                overall_progress=p * weights["pdf_to_image"],
                message=msg,
            ),
        )

        await self.update_progress(
            step_name=step_name,
            progress=100.0,
            overall_progress=weights["pdf_to_image"] * 100,
            message=f"Converted {result['page_count']} pages to images",
        )

        return result

    async def _step_layout_and_ocr(
        self, pdf_result: Dict[str, Any], weights: Dict[str, float]
    ) -> Dict[str, Any]:
        """步骤2: 版面分析和OCR处理"""
        step_name = "layout_and_ocr"
        logger.info(f"[{self.context.task_id}] Starting step: {step_name}")

        base_progress = weights["pdf_to_image"] * 100

        await self.update_progress(
            step_name=step_name,
            progress=0.0,
            overall_progress=base_progress,
            message="Starting layout analysis and OCR",
        )

        result = await layout_and_ocr(
            context=self.context,
            input=LayoutOcrStepInput(
                image_files_path=pdf_result.get("output_files", []),
                page_count=pdf_result.get("page_count", 0),
                images_dir=pdf_result.get("images_dir", ""),
            ),
            progress_callback=lambda p, msg: self.update_progress(
                step_name=step_name,
                progress=p,
                overall_progress=base_progress + p * weights["layout_and_ocr"],
                message=msg,
            ),
        )

        await self.update_progress(
            step_name=step_name,
            progress=100.0,
            overall_progress=(weights["pdf_to_image"] + weights["layout_and_ocr"]) * 100,
            message="Layout analysis and OCR completed",
        )

        return result

    async def _step_caption_images(
        self,
        ocr_results: Dict[str, Any],
        weights: Dict[str, float],
        caption_prompt: str | None = None,
    ) -> None:
        """步骤3 (可选): 为文档中检测到的图像生成文字描述"""
        step_name = "caption_images"
        logger.info(f"[{self.context.task_id}] Starting step: {step_name}")

        base_progress = (
            weights["pdf_to_image"] + weights["layout_and_ocr"]
        ) * 100

        await self.update_progress(
            step_name=step_name,
            progress=0.0,
            overall_progress=base_progress,
            message="Starting image captioning",
        )

        await caption_images(
            context=self.context,
            input=CaptionImagesStepInput(
                ocr_result_path=ocr_results.get("ocr_result_file", ""),
            ),
            caption_prompt=caption_prompt,
            progress_callback=lambda p, msg: self.update_progress(
                step_name=step_name,
                progress=p,
                overall_progress=base_progress + p * weights["caption_images"],
                message=msg,
            ),
        )

        await self.update_progress(
            step_name=step_name,
            progress=100.0,
            overall_progress=(
                weights["pdf_to_image"]
                + weights["layout_and_ocr"]
                + weights["caption_images"]
            ) * 100,
            message="Image captioning completed",
        )

    async def _step_result_merge(
        self, ocr_results: Dict[str, Any], weights: Dict[str, float]
    ) -> Dict[str, Any]:
        """步骤4: 结果合并"""
        step_name = "result_merge"
        logger.info(f"[{self.context.task_id}] Starting step: {step_name}")

        base_progress = (
            weights["pdf_to_image"]
            + weights["layout_and_ocr"]
            + weights["caption_images"]
        ) * 100

        await self.update_progress(
            step_name=step_name,
            progress=0.0,
            overall_progress=base_progress,
            message="Merging results",
        )
        input = MergeResultsStepInput(
            ocr_result_path=ocr_results.get("ocr_result_file"),
        )
        result = await merge_results(
            context=self.context,
            input=input,
            progress_callback=lambda p, msg: self.update_progress(
                step_name=step_name,
                progress=p,
                overall_progress=base_progress + p * weights["result_merge"],
                message=msg,
            ),
        )

        await self.update_progress(
            step_name=step_name,
            progress=100.0,
            overall_progress=100.0,
            message="Results merged",
        )

        return result
