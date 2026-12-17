"""Rota HTTP para perguntas livres em linguagem natural (até 1000 caracteres)."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.services.text_service import LocalContextError

logger = logging.getLogger(__name__)
router = APIRouter()

_MAX_PERGUNTA_CHARS = 1000
_CONVERSA_SYSTEM_PROMPT = (
    "Você é um assistente prestativo. Responda à pergunta do usuário em português "
    "brasileiro de forma clara, direta e objetiva."
)


class ConversaRequest(BaseModel):
    pergunta: Annotated[str, Field(min_length=1, max_length=_MAX_PERGUNTA_CHARS)]
    max_tokens: Annotated[int | None, Field(default=None, ge=32, le=4096)] = None

    @field_validator("pergunta")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("O campo 'pergunta' não pode ser vazio.")
        if len(cleaned) > _MAX_PERGUNTA_CHARS:
            raise ValueError(f"O campo 'pergunta' deve ter no máximo {_MAX_PERGUNTA_CHARS} caracteres.")
        return cleaned


@router.post("/conversa")
async def conversar(
    request: Request,
    payload: ConversaRequest,
) -> JSONResponse:
    """Recebe uma pergunta de até 1000 caracteres e retorna a resposta da IA."""
    try:
        resposta = request.app.state.text_service.interpret_with_prompt(
            system_prompt=_CONVERSA_SYSTEM_PROMPT,
            user_prompt=payload.pergunta,
            max_tokens=payload.max_tokens,
            expect_json_object=False,
        )
        return JSONResponse(content={"success": True, "resposta": str(resposta).strip()})
    except LocalContextError:
        return JSONResponse(
            status_code=422,
            content={"success": False, "error": "Pergunta excede o contexto disponível."},
        )
    except ValueError as exc:
        logger.warning("[conversa] falha ao processar pergunta: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": "Erro ao processar a pergunta."},
        )
