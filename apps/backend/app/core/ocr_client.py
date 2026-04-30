import base64
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import httpx

from app.utils.config import settings
from app.utils.logger import logger


class ServiceRequestError(Exception):
    """服务请求错误"""

    pass


class ServiceResponseError(Exception):
    """服务响应错误"""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        super().__init__(f"HTTP {status_code}: {message}")


class LayoutAndOCRClient:
    """统一封装 layout JSON 服务和 OCR-only CPU 服务。"""

    DEFAULT_LAYOUT_PROMPT = "<|PIPELINE_DOCUMENT_RECOGNITION|>"

    def __init__(
        self,
        service_url: Optional[str] = None,
        timeout: Optional[float] = None,
        service_mode: Optional[str] = None,
    ):
        self.service_url = service_url or settings.OCR_SERVICE_URL
        self.timeout = timeout or settings.OCR_REQUEST_TIMEOUT
        self.service_mode = service_mode or settings.OCR_SERVICE_MODE
        self.ocr_prompt = settings.OCR_DEFAULT_PROMPT
        self.ocr_max_new_tokens = settings.OCR_MAX_NEW_TOKENS
        self.async_headers = {"Content-Type": "application/json"}

    def _encode_image_to_base64(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode("utf-8")

        ext = Path(image_path).suffix.lower()
        mime_type = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".bmp": "image/bmp",
            ".webp": "image/webp",
        }.get(ext, "image/png")

        return f"data:{mime_type};base64,{image_data}"

    def _create_layout_payload(self, image_path: str) -> Dict[str, Any]:
        return {"images": [self._encode_image_to_base64(image_path)]}

    def _map_image_path_for_service(self, image_path: str) -> str:
        prefix_from = settings.OCR_IMAGE_PATH_PREFIX_FROM
        prefix_to = settings.OCR_IMAGE_PATH_PREFIX_TO

        if not prefix_from or not prefix_to:
            return image_path

        try:
            normalized_path = Path(image_path).resolve(strict=False)
            normalized_from = Path(prefix_from).resolve(strict=False)
        except Exception:
            return image_path

        path_str = normalized_path.as_posix()
        from_str = normalized_from.as_posix().rstrip("/")
        if path_str == from_str or path_str.startswith(f"{from_str}/"):
            suffix = path_str[len(from_str):].lstrip("/")
            mapped = Path(prefix_to) / suffix if suffix else Path(prefix_to)
            return mapped.as_posix()

        return image_path

    def _create_ocr_payload(self, image_path: str, prompt: Optional[str]) -> Dict[str, Any]:
        service_image_path = self._map_image_path_for_service(image_path)
        return {
            "image_path": service_image_path,
            "prompt": prompt or self.ocr_prompt,
            "max_new_tokens": self.ocr_max_new_tokens,
        }

    def _resolve_mode(self, url: str) -> str:
        if self.service_mode != "auto":
            return self.service_mode

        normalized_url = url.rstrip("/").lower()
        if normalized_url.endswith("/ocr"):
            return "ocr_text"
        if normalized_url.endswith("/glmocr/parse"):
            return "layout_json"
        return "auto"

    def _clean_ocr_text(self, content: str) -> str:
        cleaned = content.replace("\r", "").strip()
        cleaned = re.sub(r"^(?:<\|[^>]+\|>\s*)+", "", cleaned)
        cleaned = re.sub(r"(?:\s*<\|[^>]+\|>)+$", "", cleaned)
        return cleaned.strip()

    def _extract_error_message(self, response: httpx.Response) -> str:
        try:
            payload = response.json()
        except Exception:
            payload = response.text

        if isinstance(payload, dict):
            detail = payload.get("detail")
            if isinstance(detail, str) and detail:
                return detail
            error = payload.get("error")
            if isinstance(error, dict):
                message = error.get("message")
                if isinstance(message, str) and message:
                    return message
            return json.dumps(payload, ensure_ascii=False)
        if isinstance(payload, str) and payload:
            return payload
        return f"Service returned status code {response.status_code}"

    def _normalize_layout_result(self, payload: Any) -> List[List[Dict[str, Any]]]:
        content = payload.get("json_result") if isinstance(payload, dict) else payload
        if isinstance(content, str):
            content = json.loads(content)
        if not isinstance(content, list):
            raise ValueError("响应格式错误：期望返回列表")

        for img_result in content:
            if not isinstance(img_result, list):
                continue
            for block in img_result:
                if not isinstance(block, dict):
                    continue
                block.setdefault("index", 0)
                block.setdefault("label", "text")
                block.setdefault("bbox_2d", [0, 0, 0, 0])

        return content

    async def _post_json(self, url: str, payload: Dict[str, Any]) -> httpx.Response:
        try:
            async with httpx.AsyncClient(
                headers=self.async_headers,
                timeout=self.timeout,
                verify=False,
            ) as client:
                return await client.post(url, json=payload)
        except httpx.RequestError as exc:
            error_msg = f"Failed to make request to service: {exc}"
            logger.error(error_msg)
            raise ServiceRequestError(error_msg) from exc

    async def _process_with_layout_service(self, image_path: str, url: str) -> List[Dict[str, Any]]:
        response = await self._post_json(url, self._create_layout_payload(image_path))
        if response.status_code != 200:
            error_msg = self._extract_error_message(response)
            logger.error(f"Layout service error: {error_msg}")
            raise ServiceResponseError(response.status_code, error_msg)

        try:
            result = response.json()
            all_results = self._normalize_layout_result(result)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            error_msg = f"Failed to parse layout service response: {exc}"
            logger.error(error_msg)
            raise ServiceRequestError(error_msg) from exc

        total_blocks = sum(len(img) for img in all_results)
        logger.info(f"Layout service returned {total_blocks} blocks for {image_path}")
        return all_results[0] if all_results else []

    async def _process_with_ocr_service(
        self,
        image_path: str,
        url: str,
        prompt: Optional[str],
    ) -> List[Dict[str, Any]]:
        response = await self._post_json(
            url,
            self._create_ocr_payload(image_path, prompt),
        )
        if response.status_code != 200:
            error_msg = self._extract_error_message(response)
            logger.error(f"OCR service error: {error_msg}")
            raise ServiceResponseError(response.status_code, error_msg)

        try:
            result = response.json()
        except json.JSONDecodeError as exc:
            error_msg = f"Failed to parse OCR service response: {exc}"
            logger.error(error_msg)
            raise ServiceRequestError(error_msg) from exc

        output_text = result.get("output_text") or result.get("text")
        if not isinstance(output_text, str):
            raise ServiceRequestError("OCR service response missing output_text")

        cleaned_text = self._clean_ocr_text(output_text)
        return [
            {
                "index": 0,
                "label": "text",
                "bbox_2d": None,
                "content": cleaned_text,
            }
        ]

    async def process_images(
        self,
        image_paths: Union[str, List[str]],
        prompt: Optional[str] = None,
        custom_url: Optional[str] = None,
    ) -> List[List[Dict[str, Any]]]:
        url = custom_url if custom_url is not None else self.service_url
        if isinstance(image_paths, str):
            image_paths = [image_paths]

        logger.info(f"Processing {len(image_paths)} images with OCR service url={url}")
        results: List[List[Dict[str, Any]]] = []
        for image_path in image_paths:
            results.append(await self.process_single_image(image_path, prompt, url))
        return results

    async def process_single_image(
        self,
        image_path: str,
        prompt: Optional[str] = None,
        custom_url: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        url = custom_url if custom_url is not None else self.service_url
        mode = self._resolve_mode(url)

        if mode == "layout_json":
            return await self._process_with_layout_service(image_path, url)
        if mode == "ocr_text":
            return await self._process_with_ocr_service(image_path, url, prompt)

        try:
            return await self._process_with_ocr_service(image_path, url, prompt)
        except (ServiceRequestError, ServiceResponseError) as first_error:
            logger.warning(
                "OCR-only request failed for %s, falling back to layout JSON mode: %s",
                image_path,
                first_error,
            )
            return await self._process_with_layout_service(image_path, url)
