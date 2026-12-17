"""Endpoint HTTP para correção de redações e avaliações em lote."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError, model_validator
from starlette.datastructures import UploadFile

from app.services.document_analysis_service import DocumentAnalysisError, EmptyDocumentResultError
from app.services.evaluation_service import (
    EvaluationInputError,
    EvaluationProviderError,
    EvaluationResponseError,
)
from app.utils.document_interpretation_context import build_document_interpretation_context
from app.utils.evaluation_document import (
    EvaluationDocumentError,
    evaluation_document_pipeline,
    extract_docx_text,
    extract_pdf_text,
)
from app.utils.config import get_evaluation_document_timeout_seconds

logger = logging.getLogger(__name__)
router = APIRouter()


class EvaluationRequest(BaseModel):
    """Payload JSON usado para redações sem arquivo."""

    model_config = ConfigDict(extra="forbid")

    questao: StrictBool = False
    apenas_nota: StrictBool = False
    texto: str | None = None

    @model_validator(mode="after")
    def validate_mode_fields(self) -> "EvaluationRequest":
        if self.questao:
            raise ValueError("questao=true requer o arquivo 'file'; 'gabarito' é opcional.")
        if self.texto is None or not self.texto.strip():
            raise ValueError("texto é obrigatório quando questao=false.")
        return self


_OPENAPI_REQUEST_BODY = {
    "content": {
        "application/json": {
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "questao": {"type": "boolean", "default": False},
                    "apenas_nota": {"type": "boolean", "default": False},
                    "texto": {"type": "string", "description": "Redação a corrigir."},
                },
                "required": ["texto"],
            },
        },
        "multipart/form-data": {
            "schema": {
                "type": "object",
                "properties": {
                    "questao": {"type": "boolean", "default": True},
                    "apenas_nota": {"type": "boolean", "default": False},
                    "file": {"type": "string", "format": "binary", "description": "PDF ou DOCX com as questões."},
                    "gabarito": {
                        "type": "string",
                        "format": "binary",
                        "description": "PDF opcional com o gabarito oficial.",
                    },
                },
                "required": ["file"],
            },
        },
    }
}

_OPENAPI_ESSAY_REQUEST_BODY = {
    "content": {
        "application/json": {
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "apenas_nota": {"type": "boolean", "default": False},
                    "texto": {"type": "string", "description": "Redação a corrigir."},
                },
                "required": ["texto"],
            },
        },
        "multipart/form-data": {
            "schema": {
                "type": "object",
                "properties": {
                    "apenas_nota": {"type": "boolean", "default": False},
                    "file": {"type": "string", "format": "binary", "description": "PDF ou DOCX com a redação."},
                },
                "required": ["file"],
            },
        },
    }
}


def _validation_response(exc: ValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})


def _provider_error_response(exc: EvaluationProviderError) -> JSONResponse:
    """Expõe apenas um código estável; a mensagem original da Groq fica restrita ao log."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": str(exc), "error_code": exc.error_code},
    )


def _parse_form_bool(value: Any, *, name: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, str) or value not in {"true", "false"}:
        raise EvaluationInputError(f"{name} deve ser 'true' ou 'false'.")
    return value == "true"


async def _uploaded_context(request: Request, context: dict[str, Any]) -> str:
    if context["extension"] == "docx":
        return extract_docx_text(context["content"])

    fast_text = await asyncio.to_thread(extract_pdf_text, context["temp_path"])
    if fast_text:
        return fast_text

    try:
        analysis = await asyncio.wait_for(
            asyncio.to_thread(request.app.state.document_analysis_service.analyze, context["temp_path"]),
            timeout=get_evaluation_document_timeout_seconds(),
        )
    except asyncio.TimeoutError as exc:
        raise EvaluationDocumentError("A extração OCR do PDF excedeu o tempo limite.") from exc
    document = analysis["document"]
    extracted = build_document_interpretation_context(document)
    if not extracted.strip():
        raise EmptyDocumentResultError("Documento sem texto extraível.")
    return extracted


async def _evaluate_question_batch(
    request: Request,
    questions_text: str,
    answer_key_text: str | None,
    apenas_nota: bool,
) -> dict[str, Any]:
    """Envia a prova inteira uma única vez, sem repetir o gabarito em lotes."""
    return await asyncio.to_thread(
        request.app.state.evaluation_service.evaluate_batch,
        questoes=questions_text,
        gabarito=answer_key_text,
        apenas_nota=apenas_nota,
    )


async def _evaluate_json(request: Request) -> JSONResponse:
    try:
        payload = EvaluationRequest.model_validate(await request.json())
    except (json.JSONDecodeError, TypeError, ValidationError) as exc:
        if isinstance(exc, ValidationError):
            return _validation_response(exc)
        return JSONResponse(status_code=422, content={"success": False, "error": "JSON inválido."})

    try:
        result = request.app.state.evaluation_service.evaluate(**payload.model_dump())
        return JSONResponse(content=result)
    except EvaluationInputError as exc:
        return JSONResponse(status_code=400, content={"success": False, "error": str(exc)})
    except EvaluationProviderError as exc:
        return _provider_error_response(exc)
    except EvaluationResponseError:
        return JSONResponse(status_code=502, content={"success": False, "error": "Resposta inválida do serviço de avaliação."})


async def _evaluate_essay_multipart(request: Request) -> JSONResponse:
    """Extrai uma redação em PDF/DOCX e a corrige como texto simples."""
    form = await request.form()
    allowed_fields = {"apenas_nota", "file"}
    if set(form.keys()) - allowed_fields:
        return JSONResponse(status_code=422, content={"success": False, "error": "Campos não suportados no formulário."})

    essay_file = form.get("file")
    if not isinstance(essay_file, UploadFile):
        return JSONResponse(status_code=422, content={"success": False, "error": "Campo 'file' é obrigatório."})

    try:
        apenas_nota = _parse_form_bool(form.get("apenas_nota"), name="apenas_nota", default=False)
    except EvaluationInputError as exc:
        return JSONResponse(status_code=422, content={"success": False, "error": str(exc)})

    async with evaluation_document_pipeline(essay_file) as essay_context:
        if essay_context["error"]:
            return JSONResponse(status_code=400, content={"success": False, "error": essay_context["error"]})
        try:
            essay_text = await _uploaded_context(request, essay_context)
        except EvaluationDocumentError as exc:
            return JSONResponse(status_code=422, content={"success": False, "error": str(exc)})
        except EmptyDocumentResultError:
            return JSONResponse(status_code=422, content={"success": False, "error": "Documento de redação sem texto extraível."})
        except DocumentAnalysisError:
            logger.exception("[evaluation-essay] falha ao extrair redação")
            return JSONResponse(status_code=502, content={"success": False, "error": "Não foi possível extrair o texto da redação."})

        try:
            result = await asyncio.to_thread(
                request.app.state.evaluation_service.evaluate,
                questao=False,
                apenas_nota=apenas_nota,
                texto=essay_text,
            )
            return JSONResponse(content=result)
        except EvaluationInputError as exc:
            return JSONResponse(status_code=400, content={"success": False, "error": str(exc)})
        except EvaluationProviderError as exc:
            return _provider_error_response(exc)
        except EvaluationResponseError:
            return JSONResponse(status_code=502, content={"success": False, "error": "Resposta inválida do serviço de avaliação."})


async def _evaluate_multipart(request: Request) -> JSONResponse:
    form = await request.form()
    allowed_fields = {"questao", "apenas_nota", "file", "gabarito"}
    if set(form.keys()) - allowed_fields:
        return JSONResponse(status_code=422, content={"success": False, "error": "Campos não suportados no formulário."})

    question_file = form.get("file")
    answer_key_file = form.get("gabarito")
    if not isinstance(question_file, UploadFile):
        return JSONResponse(status_code=422, content={"success": False, "error": "Campo 'file' é obrigatório."})
    if answer_key_file is not None and not isinstance(answer_key_file, UploadFile):
        return JSONResponse(status_code=422, content={"success": False, "error": "Campo 'gabarito' deve ser um arquivo PDF."})

    try:
        questao = _parse_form_bool(form.get("questao"), name="questao", default=True)
        apenas_nota = _parse_form_bool(form.get("apenas_nota"), name="apenas_nota", default=False)
        if not questao:
            raise EvaluationInputError("O envio de arquivos exige questao=true.")
    except EvaluationInputError as exc:
        return JSONResponse(status_code=422, content={"success": False, "error": str(exc)})

    async with evaluation_document_pipeline(question_file) as questions_context:
        if questions_context["error"]:
            return JSONResponse(status_code=400, content={"success": False, "error": questions_context["error"]})
        try:
            questions_text = await _uploaded_context(request, questions_context)
        except EvaluationDocumentError as exc:
            return JSONResponse(status_code=422, content={"success": False, "error": str(exc)})
        except EmptyDocumentResultError:
            return JSONResponse(status_code=422, content={"success": False, "error": "Documento de questões sem texto extraível."})
        except DocumentAnalysisError:
            logger.exception("[evaluation-document] falha ao extrair documento de questões")
            return JSONResponse(status_code=502, content={"success": False, "error": "Não foi possível extrair o texto do documento de questões."})

        answer_key_text: str | None = None
        if isinstance(answer_key_file, UploadFile):
            async with evaluation_document_pipeline(answer_key_file, allowed_extensions={"pdf"}) as answer_key_context:
                if answer_key_context["error"]:
                    return JSONResponse(status_code=400, content={"success": False, "error": answer_key_context["error"]})
                try:
                    answer_key_text = await _uploaded_context(request, answer_key_context)
                except EvaluationDocumentError as exc:
                    return JSONResponse(status_code=422, content={"success": False, "error": str(exc)})
                except EmptyDocumentResultError:
                    return JSONResponse(status_code=422, content={"success": False, "error": "Gabarito sem texto extraível."})
                except DocumentAnalysisError:
                    logger.exception("[evaluation-document] falha ao extrair gabarito")
                    return JSONResponse(status_code=502, content={"success": False, "error": "Não foi possível extrair o texto do gabarito."})

        try:
            result = await _evaluate_question_batch(
                request,
                questions_text=questions_text,
                answer_key_text=answer_key_text,
                apenas_nota=apenas_nota,
            )
            return JSONResponse(content=result)
        except EvaluationInputError as exc:
            return JSONResponse(status_code=400, content={"success": False, "error": str(exc)})
        except EvaluationProviderError as exc:
            return _provider_error_response(exc)
        except EvaluationResponseError:
            return JSONResponse(status_code=502, content={"success": False, "error": "Resposta inválida do serviço de avaliação."})


@router.post(
    "/corrigirRedacao",
    tags=["Avaliação"],
    summary="Corrige uma redação em JSON, PDF ou DOCX",
    openapi_extra={"requestBody": _OPENAPI_ESSAY_REQUEST_BODY},
)
async def corrigir_redacao(request: Request) -> JSONResponse:
    """Corrige uma redação via JSON ou arquivo PDF/DOCX, exclusivamente com Groq."""
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("multipart/form-data"):
        return await _evaluate_essay_multipart(request)
    if content_type.startswith("application/json"):
        return await _evaluate_json(request)
    return JSONResponse(
        status_code=415,
        content={"success": False, "error": "Use JSON ou multipart/form-data com o campo 'file'."},
    )


@router.post(
    "/corrigirAvaliacao",
    tags=["Avaliação"],
    openapi_extra={"requestBody": _OPENAPI_REQUEST_BODY},
)
async def corrigir_avaliacao(request: Request) -> JSONResponse:
    """Corrige uma redação em JSON ou compara questões e gabarito em PDF/DOCX."""
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("multipart/form-data"):
        return await _evaluate_multipart(request)
    if content_type.startswith("application/json"):
        return await _evaluate_json(request)
    return JSONResponse(status_code=415, content={"success": False, "error": "Use JSON ou multipart/form-data."})


@router.post(
    "/correcaoTexto",
    tags=["Avaliação"],
    summary="Corrige uma avaliação ou redação enviada apenas em JSON",
)
async def correcao_texto(request: Request) -> JSONResponse:
    """Corrige uma avaliação enviada exclusivamente em application/json."""
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("application/json"):
        return await _evaluate_json(request)
    return JSONResponse(status_code=415, content={"success": False, "error": "Use application/json."})


@router.post(
    "/correcaoDocumento",
    tags=["Avaliação"],
    summary="Corrige uma avaliação enviada apenas como documento (PDF/DOCX)",
)
async def correcao_documento(request: Request) -> JSONResponse:
    """Corrige uma avaliação enviada exclusivamente em multipart/form-data."""
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("multipart/form-data"):
        return await _evaluate_multipart(request)
    return JSONResponse(status_code=415, content={"success": False, "error": "Use multipart/form-data."})
