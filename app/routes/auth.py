"""Rota de autenticação para obtenção do Bearer token da Bedrock API."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.services.bedrock_client import BedrockApiError, BedrockClient
from app.utils.config import get_bedrock_api_url, get_bedrock_model, get_bedrock_timeout_seconds

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_bedrock_client(request: Request) -> BedrockClient:
    text_service = getattr(request.app.state, "text_service", None)
    if text_service is not None and getattr(text_service, "_bedrock_client", None) is not None:
        return text_service._bedrock_client

    eval_service = getattr(request.app.state, "evaluation_service", None)
    if eval_service is not None and getattr(eval_service, "_bedrock_client", None) is not None:
        return eval_service._bedrock_client

    return BedrockClient(
        base_url=get_bedrock_api_url(),
        model=get_bedrock_model(),
        timeout_seconds=get_bedrock_timeout_seconds(),
    )


async def _extract_credentials(request: Request) -> tuple[str, str]:
    content_type = (request.headers.get("content-type") or "").lower()
    if "application/json" in content_type:
        body: Any = await request.json()
        if isinstance(body, dict):
            return str(body.get("access_key") or "").strip(), str(body.get("secret_key") or "").strip()
        return "", ""

    form = await request.form()
    return str(form.get("access_key") or "").strip(), str(form.get("secret_key") or "").strip()


@router.post("/login")
async def login(request: Request) -> JSONResponse:
    """Autentica com `access_key` e `secret_key` na Bedrock API e retorna o Bearer token (válido por 1 hora)."""
    try:
        access_key, secret_key = await _extract_credentials(request)
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "Corpo da requisição inválido."},
        )

    if not access_key or not secret_key:
        return JSONResponse(
            status_code=422,
            content={"success": False, "error": "Os campos 'access_key' e 'secret_key' são obrigatórios."},
        )

    try:
        client = _get_bedrock_client(request)
        payload = client.login(access_key, secret_key)
        return JSONResponse(status_code=200, content=payload)
    except BedrockApiError as exc:
        logger.warning("[auth] falha no login Bedrock: status=%d code=%s", exc.status_code, exc.error_code)
        return JSONResponse(
            status_code=exc.status_code,
            content={"success": False, "error": str(exc), "error_code": exc.error_code},
        )
