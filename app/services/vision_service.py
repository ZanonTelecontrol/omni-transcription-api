"""Serviço de visão computacional via Bedrock API (sem modelo local)."""

from __future__ import annotations

import json
import logging
import time

from PIL import Image

from app.services.bedrock_client import BedrockClient
from app.utils.config import (
    get_bedrock_api_url,
    get_bedrock_model,
    get_bedrock_timeout_seconds,
    get_vision_max_image_size,
    get_vision_max_new_tokens,
)

logger = logging.getLogger(__name__)

DEFAULT_PROMPT = (
    "Descreva detalhadamente o conteúdo desta imagem em português brasileiro. "
    "Considere aspectos como objetos principais, pessoas e suas ações, produtos identificáveis, "
    "marcas ou logotipos, ações ou eventos em andamento, danos/avarias aparentes e textos legíveis. "
    "Regras obrigatórias:\n"
    "- Descreva APENAS o que está realmente presente e visível na imagem.\n"
    "- NÃO mencione itens ausentes (não escreva 'não há pessoas', 'não há ações', 'não há danos', 'nenhum' etc.).\n"
    "- Não use markdown com asteriscos (**).\n"
    "- Responda exclusivamente em português brasileiro, de forma clara, organizada e detalhada."
)


def _resize_image(image_path: str, override_size: int | None = None) -> None:
    """Redimensiona a imagem in-place caso exceda o tamanho máximo."""
    size = override_size if override_size is not None else get_vision_max_image_size()
    with Image.open(image_path) as img:
        if img.width > size or img.height > size:
            img.thumbnail((size, size), Image.LANCZOS)
            img.save(image_path)


class VisionService:
    """Executa análise e descrição de imagens diretamente via Bedrock API."""

    def __init__(self, bedrock_client: BedrockClient | None = None) -> None:
        self._bedrock_client = bedrock_client

    @staticmethod
    def build_prompt(tasks: list[str] | None, detalhado: bool = True) -> str:
        """Gera o prompt a partir das tasks solicitadas."""
        if not tasks:
            return DEFAULT_PROMPT

        if not detalhado:
            fields_json = ",\n  ".join(f'"{t}": false' for t in tasks)
            fields_desc = "\n".join(
                f"- {t}: true se existir na imagem, false se não existir" for t in tasks
            )
            return (
                "Analise a imagem e retorne apenas um JSON válido, sem texto adicional.\n\n"
                f"{{\n  {fields_json}\n}}\n\n"
                f"Campos a verificar (responda apenas true ou false para cada):\n{fields_desc}\n\n"
                "Regras:\n"
                "- Responda true se o elemento estiver presente na imagem.\n"
                "- Responda false se o elemento não estiver presente.\n"
                "- Não descreva, não extraia dados, apenas detecte presença.\n"
                "- Responda apenas com o JSON."
            )

        fields_json = ",\n  ".join(f'"{t}": []' for t in tasks)
        fields_desc = "\n".join(f"- {t}" for t in tasks)

        return (
            "Analise a imagem e retorne apenas um JSON válido, sem texto adicional.\n\n"
            f"{{\n  {fields_json}\n}}\n\n"
            f"Campos a preencher:\n{fields_desc}\n\n"
            "Regras:\n"
            "- Não explique seu raciocínio.\n"
            "- Não faça introduções.\n"
            "- Não escreva frases desnecessárias.\n"
            "- Cada campo é uma lista. Se houver um item, retorne lista com um elemento.\n"
            "- Se houver múltiplos itens do mesmo tipo, retorne todos na lista.\n"
            "- Cada item da lista pode ser uma string simples ou um objeto, conforme o campo.\n"
            "- Se um campo não existir na imagem, retorne [].\n"
            "- Responda apenas com o JSON."
        )

    def load_model(self) -> None:
        """Inicializa o cliente Bedrock para análise de imagens."""
        if self.is_available:
            return
        self._bedrock_client = BedrockClient(
            base_url=get_bedrock_api_url(),
            model=get_bedrock_model(),
            timeout_seconds=get_bedrock_timeout_seconds(),
        )
        logger.info(
            "VisionService inicializado (backend=bedrock | url=%s | modelo=%s).",
            get_bedrock_api_url(),
            get_bedrock_model() or "padrão",
        )

    def describe(
        self,
        image_path: str,
        tasks: list[str] | None = None,
        detalhado: bool = True,
        max_image_size: int | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Analisa a imagem diretamente na Bedrock API."""
        if not self.is_available or self._bedrock_client is None:
            raise RuntimeError("Modelo não disponível.")

        try:
            with Image.open(image_path) as img:
                img.verify()
        except Exception as exc:
            raise ValueError(f"Imagem inválida ou corrompida: {exc}") from exc

        _resize_image(image_path, override_size=max_image_size)
        prompt = self.build_prompt(tasks, detalhado=detalhado)
        tokens_limit = max_tokens if max_tokens is not None else get_vision_max_new_tokens()

        t0 = time.monotonic()
        output = self._bedrock_client.process_ai(
            prompt=prompt,
            file_path=image_path,
            expect_json=bool(tasks),
            max_tokens=tokens_limit,
            temperature=0.1,
        )
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info("VisionService Bedrock concluiu em %dms", elapsed_ms)

        if isinstance(output, (dict, list)):
            return json.dumps(output, ensure_ascii=False)
        return str(output or "")

    @property
    def is_available(self) -> bool:
        return self._bedrock_client is not None
