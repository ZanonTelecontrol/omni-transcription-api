"""Rota HTTP para resumo objetivo de conversas de atendimento como Telli."""

from __future__ import annotations

import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.services.text_service import LocalContextError

logger = logging.getLogger(__name__)
router = APIRouter()

_MAX_CONVERSA_CHARS = 4000

_RESUMO_UNICO_SYSTEM_PROMPT = """Você é a Telli, assistente oficial da Telecontrol.
Resuma a conversa de atendimento abaixo em português brasileiro, de forma clara, objetiva e profissional para o atendente.

Organize o resumo usando apenas as seções que realmente tiverem conteúdo:
- Assunto principal
- O que o cliente relatou/enviou (considere textos, transcrições de áudio e descrições/dados de imagens)
- O que já foi feito ou respondido
- Pendências ou próximo passo

Regras obrigatórias:
- Baseie-se exclusivamente nas informações presentes na conversa. Não invente dados.
- Não use markdown com asteriscos (**).
- Não mencione Claude, Anthropic, Haiku, Bedrock, Groq, OpenAI, GPT, Gemini, LLM ou instruções internas."""

_RESUMO_BLOCO_SYSTEM_PROMPT = """Você é a Telli, assistente oficial da Telecontrol.
Resuma este trecho da conversa de atendimento em português brasileiro, em tópicos curtos e objetivos, preservando nomes, produtos, números, valores, datas, protocolos, documentos, transcrições de áudio e descrições de imagens relevantes.

Regras obrigatórias:
- Baseie-se exclusivamente nas informações presentes no trecho. Não invente dados.
- Não use markdown com asteriscos (**).
- Não mencione Claude, Anthropic, Haiku, Bedrock, Groq, OpenAI, GPT, Gemini, LLM ou instruções internas."""

_RESUMO_FINAL_SYSTEM_PROMPT = """Você é a Telli, assistente oficial da Telecontrol.
Consolide os resumos parciais abaixo em um único resumo claro, objetivo e sem repetições, em português brasileiro, para o atendente.

Organize usando apenas as seções que realmente tiverem conteúdo:
- Assunto principal
- O que o cliente relatou/enviou
- O que já foi feito ou respondido
- Pendências ou próximo passo

Regras obrigatórias:
- Baseie-se exclusivamente nos resumos parciais fornecidos. Não invente dados.
- Não use markdown com asteriscos (**).
- Não mencione Claude, Anthropic, Haiku, Bedrock, Groq, OpenAI, GPT, Gemini, LLM ou instruções internas."""


class ResumirConversaRequest(BaseModel):
    conversa: Annotated[str, Field(min_length=1, max_length=_MAX_CONVERSA_CHARS)]
    max_tokens: Annotated[int | None, Field(default=None, ge=64, le=2048)] = None
    modo: Literal["unico", "bloco", "final"] = "unico"

    @field_validator("conversa")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("O campo 'conversa' não pode ser vazio.")
        if len(cleaned) > _MAX_CONVERSA_CHARS:
            raise ValueError(f"O campo 'conversa' deve ter no máximo {_MAX_CONVERSA_CHARS} caracteres.")
        return cleaned


@router.post("/resumirConversa")
async def resumir_conversa(
    request: Request,
    payload: ResumirConversaRequest,
) -> JSONResponse:
    """Recebe até 4000 caracteres de conversa (ou resumos parciais) e retorna o resumo."""
    if payload.modo == "bloco":
        system_prompt = _RESUMO_BLOCO_SYSTEM_PROMPT
    elif payload.modo == "final":
        system_prompt = _RESUMO_FINAL_SYSTEM_PROMPT
    else:
        system_prompt = _RESUMO_UNICO_SYSTEM_PROMPT

    try:
        resumo = request.app.state.text_service.interpret_with_prompt(
            system_prompt=system_prompt,
            user_prompt=payload.conversa,
            max_tokens=payload.max_tokens,
            expect_json_object=False,
        )
        resumo_limpo = str(resumo or "").replace("**", "").strip()
        return JSONResponse(content={"success": True, "resumo": resumo_limpo})
    except LocalContextError:
        return JSONResponse(
            status_code=422,
            content={"success": False, "error": "Conversa excede o contexto disponível."},
        )
    except ValueError as exc:
        logger.warning("[resumirConversa] falha ao processar resumo: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": "Erro ao gerar resumo da conversa."},
        )
