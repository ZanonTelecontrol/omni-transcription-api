import logging

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from typing import Annotated

from app.services.bedrock_client import BedrockAuthError
from app.services.double_validation_service import (
    get_bedrock_client_from_request,
    parse_ia_flag,
    validate_ocr_with_bedrock,
)
from app.utils.document_extractor import extract_documents
from app.utils.error_handlers import image_error_response
from app.utils.image_type import classify_image_type
from app.utils.config import get_ocr_document_min_chars
from app.utils.upload_handler import image_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/extrairTextoImagem")
async def extrair_texto_imagem(
    request: Request,
    image: UploadFile | None = File(default=None),
    usar_safety: Annotated[str | None, Form()] = None,
    IA: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """
    POST /extrairTextoImagem

    Executa OCR na imagem, classifica o tipo e extrai CPF/CNPJ/RG/cartão.

    Returns:
        200: {"success": true, "sensivel": false, "tipo": ..., "texto": ...,
              "cpf": [...], "cnpj": [...], "rg": [...], "cartao": [...]}
        200: {"success": true, "sensivel": true, "categoria": ..., "score": ...}
        400: {"success": false, "error": "Arquivo inválido."}
        500/507: {"success": false, "sensivel": false, "error": "Erro ao analisar a imagem."}
        503: {"success": false, "sensivel": true, "error": ...}
    """
    try:
        async with image_pipeline(image, request.app.state.safety_service,
                                   usar_safety=usar_safety is None or usar_safety.strip().lower() not in ("false", "0", "no")) as ctx:
            if ctx["response"]:
                return ctx["response"]

            temp_path = ctx["temp_path"]

            texto = request.app.state.ocr_service.extract_text(str(temp_path))
            logger.info("OCR concluído: comprimento=%d", len(texto))

            use_ia = parse_ia_flag(IA, default=True)
            if use_ia:
                bedrock_client = get_bedrock_client_from_request(request)
                texto = validate_ocr_with_bedrock(bedrock_client, temp_path, texto)

            documentos = extract_documents(texto)
            tipo = classify_image_type(texto, documentos, get_ocr_document_min_chars())

            return JSONResponse(content={
                "success": True,
                "sensivel": False,
                "tipo": tipo,
                "texto": texto,
                "cpf": documentos.get("cpf", []),
                "cnpj": documentos.get("cnpj", []),
                "rg": documentos.get("rg", []),
                "cartao": documentos.get("cartao", []),
                "dupla_validacao": use_ia,
            })

    except BedrockAuthError:
        raise
    except Exception:
        logger.exception("Falha no processamento pós-gate")
        return image_error_response(500)
