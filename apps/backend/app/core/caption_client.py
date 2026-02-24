"""
Caption Client — calls the vLLM OpenAI-compatible API to generate
image descriptions / captions using the same GLM-OCR vision model.

Usage
-----
    client = CaptionClient()

    # Caption a single image from a file path
    caption = await client.caption_image_path("/path/to/image.png")

    # Caption from a base64 string
    caption = await client.caption_image_b64(b64_str, mime="image/jpeg")

    # Caption with a custom prompt
    caption = await client.caption_image_path(
        path, prompt="Describe any charts or diagrams in this image."
    )
"""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

import httpx

from app.utils.config import settings
from app.utils.logger import logger

# Default captioning prompt – instructs the model to produce a concise,
# factual description suitable for embedding in a markdown document.
DEFAULT_CAPTION_PROMPT = (
    "Describe the content of this image in 1–3 concise sentences. "
    "Include any visible text, charts, diagrams, graphs, or key objects. "
    "Write in plain English. Do NOT use markdown formatting in your answer."
)


class CaptionClient:
    """Async HTTP client that generates image captions via the vLLM backend.

    The client calls the OpenAI-compatible `/v1/chat/completions` endpoint
    that vLLM exposes, so any vision-capable model served by vLLM works here
    (GLM-OCR, GLM-4.5V, etc.).

    Args:
        vllm_base_url:  Base URL of the vLLM OpenAI-compat API,
                        e.g. ``http://127.0.0.1:8080/v1``.
                        Defaults to ``settings.VLLM_BASE_URL``.
        model:          Model name served by vLLM.
                        Defaults to ``settings.VLLM_MODEL_NAME``.
        timeout:        HTTP request timeout in seconds (default 120).
        max_tokens:     Maximum tokens in the caption (default 256).
        temperature:    Sampling temperature (default 0.3 – factual but fluent).
    """

    def __init__(
        self,
        vllm_base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 120.0,
        max_tokens: int = 256,
        temperature: float = 0.3,
    ) -> None:
        self.vllm_url = (vllm_base_url or settings.VLLM_BASE_URL).rstrip("/")
        self.model = model or settings.VLLM_MODEL_NAME
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._completions_url = f"{self.vllm_url}/chat/completions"

    # ── Public helpers ────────────────────────────────────────────────────────

    async def caption_image_path(
        self,
        image_path: str,
        prompt: Optional[str] = None,
    ) -> str:
        """Read *image_path* from disk and return a text caption.

        Args:
            image_path: Absolute or relative path to an image file.
            prompt:     Custom captioning prompt (optional).

        Returns:
            Caption string, or empty string on failure.
        """
        path = Path(image_path)
        if not path.exists():
            logger.warning(f"[CaptionClient] Image not found: {image_path}")
            return ""

        ext = path.suffix.lower()
        mime = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".bmp": "image/bmp",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }.get(ext, "image/png")

        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        return await self.caption_image_b64(b64, mime=mime, prompt=prompt)

    async def caption_image_b64(
        self,
        b64_data: str,
        mime: str = "image/png",
        prompt: Optional[str] = None,
    ) -> str:
        """Generate a caption for a base64-encoded image.

        Args:
            b64_data: Raw base64 image data (without the ``data:`` prefix).
            mime:     MIME type string, e.g. ``"image/jpeg"``.
            prompt:   Custom captioning prompt (optional).

        Returns:
            Caption string, or empty string on failure.
        """
        image_url = f"data:{mime};base64,{b64_data}"
        return await self._call_vllm(image_url, prompt)

    async def caption_image_url(
        self,
        url: str,
        prompt: Optional[str] = None,
    ) -> str:
        """Generate a caption for an image accessible via HTTP/HTTPS URL.

        Args:
            url:    Public image URL.
            prompt: Custom captioning prompt (optional).

        Returns:
            Caption string, or empty string on failure.
        """
        return await self._call_vllm(url, prompt)

    # ── Internal ──────────────────────────────────────────────────────────────

    async def _call_vllm(self, image_url: str, prompt: Optional[str]) -> str:
        """POST an OpenAI-compatible vision completion request to vLLM."""
        effective_prompt = prompt or DEFAULT_CAPTION_PROMPT

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url},
                        },
                        {
                            "type": "text",
                            "text": effective_prompt,
                        },
                    ],
                }
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout, verify=False) as client:
                response = await client.post(
                    self._completions_url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()
                data = response.json()
                caption = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                return caption

        except httpx.HTTPStatusError as exc:
            logger.error(
                f"[CaptionClient] HTTP {exc.response.status_code} from vLLM: "
                f"{exc.response.text[:300]}"
            )
        except httpx.RequestError as exc:
            logger.error(f"[CaptionClient] Request error: {exc}")
        except Exception as exc:
            logger.error(f"[CaptionClient] Unexpected error: {exc}")

        return ""
