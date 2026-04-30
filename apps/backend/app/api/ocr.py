"""
同步 OCR API。
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.ocr_client import LayoutAndOCRClient
from app.utils.config import settings
from app.utils.converters import FileConverterService
from app.utils.logger import logger
from app.utils.upload_file_manager import file_upload_handler


router = APIRouter(prefix="/ocr", tags=["ocr"])


def _blocks_to_markdown(blocks: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for block in blocks:
        content = block.get("content")
        if isinstance(content, str):
            stripped = content.strip()
            if stripped:
                parts.append(stripped)
    return "\n\n".join(parts)


async def _run_sync_ocr(
    file: UploadFile,
    custom_url: Optional[str],
    dpi: int,
    prompt: Optional[str],
) -> Dict[str, Any]:
    request_id = str(uuid.uuid4())
    work_dir = Path(settings.OUTPUT_DIR) / "sync" / request_id
    images_dir = work_dir / "images"

    try:
        saved_path = await file_upload_handler.save_to_path(
            file=file,
            filename=file.filename,
            upload_dir=work_dir,
        )

        converter = FileConverterService(default_dpi=dpi, default_format="png")
        conversion_result = await converter.convert(
            saved_path,
            output_dir=str(images_dir),
            dpi=dpi,
            format="png",
        )

        client = LayoutAndOCRClient()
        results: List[Dict[str, Any]] = []
        image_files = conversion_result.get("output_files", [])

        for page_number, image_path in enumerate(image_files, start=1):
            try:
                blocks = await client.process_single_image(
                    image_path=image_path,
                    prompt=prompt,
                    custom_url=custom_url,
                )
                results.append(
                    {
                        "success": True,
                        "result": _blocks_to_markdown(blocks),
                        "page_count": page_number,
                    }
                )
            except Exception as exc:
                logger.error("Sync OCR failed on page %s: %s", page_number, exc)
                results.append(
                    {
                        "success": False,
                        "result": "",
                        "page_count": page_number,
                        "error": str(exc),
                    }
                )

        overall_success = any(item["success"] for item in results)
        return {
            "success": overall_success,
            "results": results,
            "total_pages": conversion_result.get("page_count", len(results)),
            "filename": file.filename,
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Sync OCR request failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post("/pdf")
async def ocr_pdf(
    file: UploadFile = File(..., description="PDF、Word 或图片文件"),
    custom_url: Optional[str] = Form(None, description="覆盖默认 OCR 服务地址"),
    dpi: int = Form(200, description="PDF 渲染 DPI"),
    prompt: Optional[str] = Form(None, description="覆盖默认 OCR 提示词"),
):
    """
    同步 OCR 接口。

    兼容历史 `/ocr/pdf` 路径，但实际支持 PDF、Word 和单张图片上传。
    图片会被当成单页文档处理。
    """
    return await _run_sync_ocr(file=file, custom_url=custom_url, dpi=dpi, prompt=prompt)


@router.post("/image")
async def ocr_image(
    file: UploadFile = File(..., description="图片文件"),
    custom_url: Optional[str] = Form(None, description="覆盖默认 OCR 服务地址"),
    prompt: Optional[str] = Form(None, description="覆盖默认 OCR 提示词"),
):
    """
    同步单图 OCR 接口。
    """
    return await _run_sync_ocr(file=file, custom_url=custom_url, dpi=200, prompt=prompt)
