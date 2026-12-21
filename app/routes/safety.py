"""
Rota POST /verificarSeguranca

Verifica se uma imagem contém conteúdo sensível (NSFW/NSFL)
sem processar o conteúdo — apenas executa o Gate de Segurança.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from app.services.bedrock_client import BedrockAuthError
from app.services.double_validation_service import (
    get_bedrock_client_from_request,
    parse_ia_flag,
    validate_safety_with_bedrock,
)
from app.services.safety_service import CATEGORY_SFW
from app.utils.config import get_safety_threshold
from app.utils.error_handlers import MSG_IMAGE_INVALID, image_error_response
from app.utils.safety_gate import (
    GateStatus,
    _CATEGORY_LABELS,
    gate_failure_response,
    run_safety_gate,
)
from app.utils.upload_handler import (
    read_and_validate_size,
    validate_image_extension,
    validate_magic_bytes,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/verificarSeguranca")
async def verificar_seguranca(
    request: Request,
    image: UploadFile | None = File(default=None),
    threshold: Annotated[float | None, Form()] = None,
    IA: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """
    POST /verificarSeguranca

    Executa apenas o Gate de Segurança na imagem, sem OCR nem análise de conteúdo.

    Parâmetros:
      - image: arquivo de imagem (jpg, jpeg, png, webp, máx 100 MB)
      - threshold: limiar de sensibilidade (0.0–1.0). Sobrescreve SAFETY_THRESHOLD
                   do .env apenas para esta requisição. Se omitido, usa o padrão do .env.

    Returns:
        200: {"success": true, "sensivel": bool, "categoria": str, "score": float,
              "threshold_usado": float}
        400: {"success": false, "error": "Arquivo inválido."}
        500/503: {"success": false, "error": "..."}
    """
    # Valida threshold se fornecido
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "threshold deve ser um valor entre 0.0 e 1.0."},
        )

    # Validação da imagem (sem salvar em disco)
    try:
        validate_image_extension(image.filename if image else None)
        content = await read_and_validate_size(image)
        validate_magic_bytes(content)
    except ValueError as exc:
        logger.warning("Validação de imagem falhou: %s", exc)
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": MSG_IMAGE_INVALID},
        )

    # Gate de Segurança — única etapa, sem arquivo temporário
    try:
        gate = await run_safety_gate(request.app.state.safety_service, content)
    except Exception:
        logger.exception("Falha no Gate de Segurança")
        return image_error_response(500)

    if gate.status is GateStatus.FAILED:
        return gate_failure_response()

    # Threshold efetivo: parâmetro da requisição ou padrão do .env
    thr = threshold if threshold is not None else get_safety_threshold()

    # Recalcula sensivel com o threshold efetivo:
    # se a categoria for sensível e o score >= threshold → sensivel=true
    sensivel = gate.category != CATEGORY_SFW and gate.score >= thr

    logger.info(
        "verificarSeguranca: categoria=%s score=%.4f threshold=%.4f sensivel=%s",
        gate.category, gate.score, thr, sensivel,
    )

    result = {
        "success": True,
        "sensivel": sensivel,
        "categoria": _CATEGORY_LABELS.get(gate.category, gate.category),
        "score": round(gate.score, 4),
        "threshold_usado": round(thr, 4),
    }

    use_ia = parse_ia_flag(IA, default=True)
    if use_ia:
        bedrock_client = get_bedrock_client_from_request(request)
        result = validate_safety_with_bedrock(
            bedrock_client,
            content,
            image.filename if image and image.filename else "imagem.jpg",
            result,
        )
    result["dupla_validacao"] = use_ia

    return JSONResponse(content=result)
