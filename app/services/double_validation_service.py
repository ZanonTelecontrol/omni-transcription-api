"""Dupla validação dos resultados locais usando a Bedrock API."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import Request

from app.services.bedrock_client import BedrockClient
from app.services.nf_ocr_service import parse_json_response
from app.utils.config import get_bedrock_api_url, get_bedrock_model, get_bedrock_timeout_seconds

logger = logging.getLogger(__name__)


def parse_ia_flag(raw: str | bool | None, *, default: bool = True) -> bool:
    """Interpreta o parâmetro `IA` ('true'/'false')."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    normalized = raw.strip().lower()
    if normalized in {"false", "0", "no", "nao", "não", "f"}:
        return False
    if normalized in {"true", "1", "yes", "sim", "t"}:
        return True
    return default


def get_bedrock_client_from_request(request: Request) -> BedrockClient:
    """Obtém o BedrockClient compartilhado no app.state ou cria um cliente leve."""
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


def _as_dict(output: Any) -> dict[str, Any] | None:
    if isinstance(output, dict):
        return output
    if isinstance(output, str):
        try:
            parsed = parse_json_response(output)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def validate_transcription_with_bedrock(bedrock_client: BedrockClient, transcribed_text: str) -> str:
    """Envia a transcrição local do Whisper para correção ortográfica/gramatical na Bedrock."""
    if not transcribed_text or not transcribed_text.strip():
        return transcribed_text

    output = bedrock_client.process_ai(
        system=(
            "Você é um revisor de transcrições de áudio em português brasileiro. "
            "Corrija erros de transcrição, ortografia e pontuação preservando fielmente "
            "o sentido original e quaisquer números, CPFs, CNPJs ou RGs citados. "
            'Responda EXCLUSIVAMENTE em JSON: {"texto_corrigido": "..."}.'
        ),
        prompt="Corrija o texto transcrito abaixo mantendo todas as informações originais:",
        text=transcribed_text,
        expect_json=True,
        temperature=0.1,
    )
    parsed = _as_dict(output)
    if parsed and isinstance(parsed.get("texto_corrigido"), str) and parsed["texto_corrigido"].strip():
        return parsed["texto_corrigido"].strip()
    return transcribed_text


def validate_image_description_with_bedrock(
    bedrock_client: BedrockClient,
    image_path: Path,
    local_result: Any,
    tasks: list[str] | None,
    detalhado: bool,
) -> Any:
    """Valida e refina a descrição local da imagem comparando com a imagem real na Bedrock."""
    tasks_info = f"Tarefas solicitadas: {json.dumps(tasks, ensure_ascii=False)}. " if tasks else ""
    mode_info = (
        "Modo detalhado: extraia informações completas para cada tarefa."
        if detalhado
        else "Modo booleano: retorne true/false por tarefa."
    )
    output = bedrock_client.process_ai(
        system=(
            "Você é um auditor de visão computacional. Compare a imagem enviada com o resultado "
            "gerado localmente abaixo, corrija eventuais erros ou omissões e devolva o resultado "
            "validado mantendo a mesma estrutura JSON. "
            f"{tasks_info}{mode_info}"
        ),
        prompt=(
            "Resultado gerado pelo modelo local:\n"
            f"{json.dumps(local_result, ensure_ascii=False)}\n\n"
            "Valide com base na imagem e retorne o JSON corrigido/confirmado."
        ),
        expect_json=True,
        file_path=image_path,
        temperature=0.1,
    )
    if isinstance(output, (dict, list)):
        return output
    if isinstance(output, str):
        try:
            return parse_json_response(output)
        except Exception:
            return local_result
    return local_result


def validate_classification_with_bedrock(
    bedrock_client: BedrockClient,
    image_path: Path,
    tasks: list[str],
    local_result: Any,
) -> Any:
    """Valida a classificação zero-shot local comparando com a imagem real na Bedrock."""
    output = bedrock_client.process_ai(
        system=(
            "Você é um auditor de classificação de imagens. Analise a imagem e os conceitos "
            "solicitados e valide/corrija o resultado local, retornando um JSON no mesmo formato "
            "(com os conceitos e seus respectivos valores booleanos/scores entre 0.0 e 1.0)."
        ),
        prompt=(
            f"Conceitos solicitados: {json.dumps(tasks, ensure_ascii=False)}\n"
            f"Resultado local: {json.dumps(local_result, ensure_ascii=False)}\n\n"
            "Confirme ou corrija com base na imagem e retorne apenas o JSON."
        ),
        expect_json=True,
        file_path=image_path,
        temperature=0.0,
    )
    if isinstance(output, (dict, list)):
        return output
    if isinstance(output, str):
        try:
            return parse_json_response(output)
        except Exception:
            return local_result
    return local_result


def validate_safety_with_bedrock(
    bedrock_client: BedrockClient,
    image_bytes: bytes,
    filename: str,
    local_result: dict[str, Any],
) -> dict[str, Any]:
    """Valida a análise de segurança (NSFW/NSFL) com a Bedrock API."""
    output = bedrock_client.process_ai(
        system=(
            "Você é um moderador de segurança de imagens. Analise a imagem e confirme ou corrija "
            "se há conteúdo sensível (NSFW, nudez explícita, violência extrema/NSFL). "
            'Responda EXCLUSIVAMENTE em JSON: {"sensivel": true|false, "categoria": "sfw"|"nsfw"|"nsfl", "score": 0.0}.'
        ),
        prompt=(
            f"Resultado local: {json.dumps(local_result, ensure_ascii=False)}\n\n"
            "Confirme ou corrija a avaliação de segurança da imagem."
        ),
        expect_json=True,
        file_bytes=image_bytes,
        file_name=filename,
        temperature=0.0,
    )
    parsed = _as_dict(output)
    if parsed and "sensivel" in parsed:
        merged = dict(local_result)
        merged["sensivel"] = bool(parsed["sensivel"])
        if parsed.get("categoria"):
            merged["categoria"] = str(parsed["categoria"])
        if isinstance(parsed.get("score"), (int, float)):
            merged["score"] = round(float(parsed["score"]), 4)
        return merged
    return local_result


def validate_ocr_with_bedrock(
    bedrock_client: BedrockClient,
    image_path: Path,
    local_text: str,
) -> str:
    """Valida e corrige o texto extraído pelo Tesseract usando a Bedrock API com OCR."""
    output = bedrock_client.process_ai(
        system=(
            "Você é um revisor especialista em OCR de documentos brasileiros. "
            "Compare a imagem com o texto extraído localmente, corrija erros de leitura "
            "preservando fielmente todos os números (CPF, CNPJ, RG, cartão, datas e valores). "
            'Responda EXCLUSIVAMENTE em JSON: {"texto": "..."}.'
        ),
        prompt=(
            "Texto OCR extraído localmente:\n"
            f"{local_text}\n\n"
            "Retorne o texto validado e corrigido no campo 'texto'."
        ),
        expect_json=True,
        file_path=image_path,
        ocr=True,
        temperature=0.0,
    )
    parsed = _as_dict(output)
    if parsed and isinstance(parsed.get("texto"), str) and parsed["texto"].strip():
        return parsed["texto"]
    return local_text
