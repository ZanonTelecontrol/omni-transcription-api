"""Rotas HTTP dedicadas para verificação, extração e análise de Notas Fiscais."""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.services.document_analysis_service import DocumentAnalysisError, EmptyDocumentResultError
from app.services.nf_ocr_service import (
    EmptyNfReadingError,
    InvalidXmlError,
    NfOcrError,
    analyze_nf_products,
    extract_nf_from_document,
    extract_nf_from_xml,
    verify_nf_document,
)
from app.services.text_service import LocalContextError
from app.utils.upload_handler import document_pipeline, extract_extension, read_and_validate_size

logger = logging.getLogger(__name__)
router = APIRouter()
_MAX_XML_CHARS = 512_000


class AnalyzeProductsRequest(BaseModel):
    produto: dict[str, Any]
    catalogo: list[dict[str, Any]] = Field(default_factory=list)
    max_tokens: int | None = Field(default=None, ge=32, le=4096)


def _get_optional_state_service(request: Request, name: str) -> Any | None:
    return getattr(request.app.state, name, None)


def _decode_xml_bytes(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("latin-1")


@router.post("/verificarNotaFiscal")
async def verificar_nota_fiscal(
    request: Request,
    file: UploadFile | None = File(default=None),
) -> JSONResponse:
    """Verifica se uma imagem ou PDF corresponde a uma Nota Fiscal."""
    try:
        async with document_pipeline(file) as context:
            if context["response"]:
                return context["response"]

            ext = extract_extension(file.filename if file else None) or ""
            result = verify_nf_document(
                context["temp_path"],
                ext,
                ocr_service=_get_optional_state_service(request, "ocr_service"),
                document_analysis_service=_get_optional_state_service(
                    request, "document_analysis_service"
                ),
                text_service=request.app.state.text_service,
            )
            return JSONResponse(content={"success": True, **result})
    except (EmptyDocumentResultError, LocalContextError) as exc:
        logger.warning("[nf-ocr] verificarNotaFiscal sem conteúdo suficiente: %s", exc)
        return JSONResponse(
            content={"success": True, "match": False, "motivo": "Conteúdo insuficiente para identificar nota fiscal."}
        )
    except (DocumentAnalysisError, NfOcrError, json.JSONDecodeError, ValueError) as exc:
        logger.exception("[nf-ocr] falha em verificarNotaFiscal: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": "Erro ao verificar a Nota Fiscal."},
        )


@router.post("/extrairNotaFiscal")
async def extrair_nota_fiscal(
    request: Request,
    file: UploadFile | None = File(default=None),
    xml: Annotated[str | None, Form()] = None,
    max_tokens: Annotated[int | None, Form()] = None,
) -> JSONResponse:
    """Extrai dados estruturados de Nota Fiscal a partir de imagem, PDF ou XML."""
    try:
        if xml is not None and xml.strip():
            if len(xml) > _MAX_XML_CHARS:
                return JSONResponse(
                    status_code=413,
                    content={"success": False, "error": f"Campo 'xml' excede o limite de {_MAX_XML_CHARS} caracteres."},
                )
            result = extract_nf_from_xml(
                xml,
                text_service=request.app.state.text_service,
                max_tokens=max_tokens,
            )
            return JSONResponse(content={"success": True, **result})

        if file is not None and extract_extension(file.filename) == "xml":
            content = await read_and_validate_size(file)
            xml_text = _decode_xml_bytes(content)
            result = extract_nf_from_xml(
                xml_text,
                text_service=request.app.state.text_service,
                max_tokens=max_tokens,
            )
            return JSONResponse(content={"success": True, **result})

        if file is None:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Envie um arquivo (imagem, PDF ou XML) ou o campo 'xml'."},
            )

        async with document_pipeline(file) as context:
            if context["response"]:
                return context["response"]

            ext = extract_extension(file.filename) or ""
            result = extract_nf_from_document(
                context["temp_path"],
                ext,
                ocr_service=_get_optional_state_service(request, "ocr_service"),
                document_analysis_service=_get_optional_state_service(
                    request, "document_analysis_service"
                ),
                text_service=request.app.state.text_service,
                max_tokens=max_tokens,
            )
            return JSONResponse(content={"success": True, **result})
    except InvalidXmlError as exc:
        return JSONResponse(status_code=400, content={"success": False, "error": str(exc)})
    except (EmptyNfReadingError, EmptyDocumentResultError) as exc:
        return JSONResponse(status_code=422, content={"success": False, "error": str(exc)})
    except LocalContextError:
        return JSONResponse(
            status_code=422,
            content={"success": False, "error": "Documento excede o contexto disponível para interpretação local."},
        )
    except ValueError as exc:
        logger.warning("[nf-ocr] validação falhou em extrairNotaFiscal: %s", exc)
        return JSONResponse(status_code=400, content={"success": False, "error": str(exc)})
    except (DocumentAnalysisError, NfOcrError, json.JSONDecodeError) as exc:
        logger.exception("[nf-ocr] falha em extrairNotaFiscal: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": "Erro ao extrair dados da Nota Fiscal."},
        )


@router.post("/analisarProdutosNf")
async def analisar_produtos_nf(
    request: Request,
    payload: AnalyzeProductsRequest,
) -> JSONResponse:
    """Cruza um produto extraído da NF com candidatos do catálogo."""
    try:
        matches = analyze_nf_products(
            payload.produto,
            payload.catalogo,
            text_service=request.app.state.text_service,
            max_tokens=payload.max_tokens,
        )
        return JSONResponse(content={"success": True, "matches": matches})
    except LocalContextError:
        return JSONResponse(
            status_code=422,
            content={"success": False, "error": "Catálogo excede o contexto disponível para interpretação local."},
        )
    except (NfOcrError, json.JSONDecodeError, ValueError) as exc:
        logger.exception("[nf-ocr] falha em analisarProdutosNf: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": "Erro ao analisar produtos da Nota Fiscal."},
        )
