"""Interpretação de texto exclusivamente via Bedrock API."""

import json
import logging
from dataclasses import dataclass
from typing import Any

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.services.bedrock_client import (
    BedrockAuthError,
    BedrockClient,
    BedrockConnectionError,
    BedrockTimeoutError,
)
from app.utils.config import (
    get_bedrock_api_url,
    get_bedrock_model,
    get_bedrock_timeout_seconds,
    get_text_max_tokens,
)

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "Você é um assistente especializado em extração de informações estruturadas de textos. "
    "Responda sempre com um JSON válido, sem texto adicional antes ou depois."
)
_USER_PROMPT_TEMPLATE = (
    "Analise o texto abaixo e retorne apenas um JSON válido com as "
    "informações identificáveis organizadas em campos descritivos.\n\n"
    "Regras OBRIGATÓRIAS:\n"
    "- Retorne APENAS o JSON, sem texto antes ou depois, sem blocos markdown.\n"
    "- Use chaves em português e snake_case.\n"
    "- Se um campo aparecer múltiplas vezes com valores DISTINTOS, use uma lista.\n"
    "- Se um campo aparecer múltiplas vezes com valores IGUAIS OU SIMILARES, inclua apenas uma vez.\n"
    "- NÃO repita a mesma chave JSON mais de uma vez.\n"
    "- Retorne no máximo 30 campos relevantes; ao concluir, feche o objeto JSON imediatamente.\n"
    "- Não invente dados que não estão no texto.\n"
    "- Se o texto for ilegível ou sem dados úteis, retorne {{}}.\n\n"
    "Texto:\n{text}"
)


CONTEXT_SAFETY_MARGIN = 64
MINIMUM_OUTPUT_TOKENS = 16


class LocalContextError(ValueError):
    """Erro de limite de contexto de entrada."""


@dataclass(frozen=True)
class TokenBudget:
    dynamic_max_tokens: int
    configured_max_tokens: int
    available_output_tokens: int
    effective_max_tokens: int


def dynamic_max_tokens(input_chars: int) -> int:
    if input_chars <= 1000:
        return 128
    if input_chars <= 4000:
        return 256
    if input_chars <= 10000:
        return 512
    return 1024


def calculate_token_budget(
    input_chars: int,
    input_tokens: int,
    context_size: int,
    configured_max_tokens: int,
    manual_max_tokens: int | None,
    dynamic_enabled: bool,
) -> TokenBudget:
    dynamic_limit = dynamic_max_tokens(input_chars) if dynamic_enabled else configured_max_tokens
    available = context_size - input_tokens - CONTEXT_SAFETY_MARGIN
    if available < MINIMUM_OUTPUT_TOKENS:
        raise LocalContextError(
            f"Contexto insuficiente: entrada={input_tokens} tokens, contexto={context_size}, margem={CONTEXT_SAFETY_MARGIN}."
        )
    requested = manual_max_tokens if manual_max_tokens is not None else dynamic_limit
    effective = min(requested, configured_max_tokens, available)
    return TokenBudget(dynamic_limit, configured_max_tokens, available, effective)


def repair_truncated_json_object(raw: str) -> str | None:
    """Fecha um objeto JSON no último atributo completo, sem inventar conteúdo."""
    text = raw.strip()
    if not text.startswith("{"):
        return None
    in_string = False
    escaped = False
    depth = 0
    last_top_level_comma = -1

    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_string:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return text[: idx + 1]
        elif ch == "," and depth == 1:
            last_top_level_comma = idx

    if last_top_level_comma == -1:
        return "{}"
    candidate = text[:last_top_level_comma].rstrip() + "}"
    try:
        json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return candidate


class TextService:
    """Executa interpretação e prompts estruturados exclusivamente via Bedrock API."""

    def __init__(self, bedrock_client: BedrockClient | None = None) -> None:
        self._bedrock_client = bedrock_client

    def load_model(self) -> None:
        if self.is_available:
            return
        self._bedrock_client = BedrockClient(
            base_url=get_bedrock_api_url(),
            model=get_bedrock_model(),
            timeout_seconds=get_bedrock_timeout_seconds(),
        )
        logger.info(
            "TextService inicializado (backend=bedrock | url=%s | modelo=%s).",
            get_bedrock_api_url(),
            get_bedrock_model() or "padrão",
        )

    def interpret(
        self,
        text: str,
        max_tokens: int | None = None,
        repeat_penalty: float | None = None,
    ) -> str:
        return self.interpret_with_prompt(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=_USER_PROMPT_TEMPLATE.format(text=text),
            max_tokens=max_tokens,
            repeat_penalty=repeat_penalty,
            expect_json_object=True,
        )

    def interpret_with_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        repeat_penalty: float | None = None,
        expect_json_object: bool = True,
    ) -> str:
        """Executa a Bedrock API com prompts customizados."""
        if not self.is_available:
            raise RuntimeError("TextService não disponível.")
        limit = max_tokens if max_tokens is not None else get_text_max_tokens()
        try:
            return self._call_bedrock(system_prompt, user_prompt, limit, expect_json_object)
        except BedrockAuthError:
            raise
        except Exception as exc:
            raise ValueError(f"Erro na chamada à Bedrock API: {exc}") from exc

    @retry(
        retry=retry_if_exception_type((BedrockConnectionError, BedrockTimeoutError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _call_bedrock(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        expect_json_object: bool = True,
    ) -> str:
        if self._bedrock_client is None:
            raise RuntimeError("BedrockClient não inicializado.")
        output = self._bedrock_client.process_ai(
            prompt=user_prompt,
            system=system_prompt,
            expect_json=expect_json_object,
            max_tokens=max_tokens,
            temperature=0.1,
        )
        if isinstance(output, (dict, list)):
            result = json.dumps(output, ensure_ascii=False)
        else:
            result = str(output or "")
        logger.info("Bedrock API respondeu: chars=%d", len(result))
        return result

    @property
    def is_available(self) -> bool:
        return self._bedrock_client is not None
