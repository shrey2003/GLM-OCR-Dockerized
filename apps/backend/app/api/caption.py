"""
Caption API
===========
REST endpoints for AI-powered image description / captioning using the
same GLM-OCR vision model that is served by vLLM inside the container.

Endpoints
---------
POST /api/v1/caption/image
    Upload a single image → returns a text caption / description.

POST /api/v1/caption/url
    Provide a public image URL → returns a text caption / description.
"""

import base64
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.caption_client import CaptionClient, DEFAULT_CAPTION_PROMPT
from app.utils.logger import logger


router = APIRouter(prefix="/caption", tags=["caption"])


# ── Response schema (simple dict – avoids adding a new schema module) ─────────

def _caption_response(caption: str, model: str) -> dict:
    return {
        "success": True,
        "caption": caption,
        "model": model,
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post(
    "/image",
    summary="Caption an uploaded image",
    description=(
        "Upload an image file and get an AI-generated text description. "
        "Optionally provide a custom prompt to steer the output. "
        "**Requires the vLLM server to be running inside the container.**"
    ),
    status_code=status.HTTP_200_OK,
)
async def caption_image(
    file: UploadFile = File(..., description="Image file (JPEG / PNG / WebP / BMP)"),
    prompt: Optional[str] = Form(
        None,
        description=(
            "Custom captioning prompt. Leave blank to use the default: "
            f'"{DEFAULT_CAPTION_PROMPT}"'
        ),
    ),
    max_tokens: int = Form(256, description="Maximum tokens in the caption"),
    temperature: float = Form(0.3, description="Sampling temperature (0–1)"),
):
    """Generate a text description for an uploaded image."""
    # Validate content type
    content_type = file.content_type or ""
    if not content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported file type '{content_type}'. Please upload an image.",
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded file is empty.",
        )

    b64_data = base64.b64encode(raw).decode("utf-8")
    mime = content_type if content_type in (
        "image/jpeg", "image/png", "image/webp", "image/bmp", "image/gif"
    ) else "image/jpeg"

    client = CaptionClient(max_tokens=max_tokens, temperature=temperature)

    logger.info(f"[caption] Captioning uploaded image '{file.filename}' ({len(raw)} bytes)")
    caption = await client.caption_image_b64(b64_data, mime=mime, prompt=prompt)

    if not caption:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "vLLM captioning service returned an empty response. "
                "Check that the vLLM server is healthy at /health."
            ),
        )

    return _caption_response(caption, client.model)


@router.post(
    "/url",
    summary="Caption an image from a URL",
    description=(
        "Provide a public HTTPS image URL and get an AI-generated text description. "
        "**Requires the vLLM server to be running inside the container.**"
    ),
    status_code=status.HTTP_200_OK,
)
async def caption_image_url(
    image_url: str = Form(..., description="Public URL of the image to describe"),
    prompt: Optional[str] = Form(None, description="Custom captioning prompt"),
    max_tokens: int = Form(256, description="Maximum tokens in the caption"),
    temperature: float = Form(0.3, description="Sampling temperature (0–1)"),
):
    """Generate a text description for an image referenced by URL."""
    if not image_url.startswith(("http://", "https://")):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="image_url must start with http:// or https://",
        )

    client = CaptionClient(max_tokens=max_tokens, temperature=temperature)

    logger.info(f"[caption] Captioning image at URL: {image_url[:120]}")
    caption = await client.caption_image_url(image_url, prompt=prompt)

    if not caption:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "vLLM captioning service returned an empty response. "
                "Check that the vLLM server is healthy at /health."
            ),
        )

    return _caption_response(caption, client.model)
