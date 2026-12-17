import json
import logging
import time
from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from app.services.bedrock_client import BedrockAuthError
from app.services.double_validation_service import (
    get_bedrock_client_from_request,
    parse_ia_flag,
    validate_classification_with_bedrock,
)
from app.utils.error_handlers import image_error_response
from app.utils.upload_handler import image_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()


def _ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


@router.post("/classificarImagem")
async def classificar_imagem(
    request: Request,
    image: UploadFile | None = File(default=None),
    tasks: Annotated[str | None, Form()] = None,
    threshold: Annotated[float | None, Form()] = None,
    usar_safety: Annotated[str | None, Form()] = None,
    IA: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """
    POST /classificarImagem

    Detecção zero-shot via CLIP. Retorna true/false por conceito (~300ms).
    Tasks devem estar em inglês para melhor precisão.

    Parâmetros:
      - image: jpg, jpeg, png, webp (máx 100 MB)
      - tasks: JSON array, ex: ["credit card", "document"]
      - threshold: 0.0–1.0 (padrão: CLIP_THRESHOLD do .env)
    """
    if not tasks:
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "Campo 'tasks' é obrigatório. Ex: [\"credit card\",\"damage\"]"},
        )
    try:
        parsed = json.loads(tasks)
        if not isinstance(parsed, list) or not parsed:
            raise ValueError
        task_list = [str(t).strip() for t in parsed if str(t).strip()]
    except (json.JSONDecodeError, ValueError):
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "Campo 'tasks' deve ser um JSON array não vazio."},
        )

    t0 = time.monotonic()
    logger.info("[T0] classificarImagem | tasks=%s", task_list)

    try:
        async with image_pipeline(image, request.app.state.safety_service,
                                   usar_safety=usar_safety is None or usar_safety.strip().lower() not in ("false", "0", "no")) as ctx:
            if ctx["response"]:
                return ctx["response"]

            resultado = request.app.state.classification_service.classify(
                str(ctx["temp_path"]),
                task_list,
                threshold=threshold,
            )
            use_ia = parse_ia_flag(IA, default=True)
            if use_ia:
                bedrock_client = get_bedrock_client_from_request(request)
                resultado = validate_classification_with_bedrock(
                    bedrock_client,
                    ctx["temp_path"],
                    task_list,
                    resultado,
                )

        logger.info("[T1] classificação concluída: %dms | resultado=%s", _ms(t0), resultado)
        return JSONResponse(content={"success": True, "sensivel": False, "resultado": resultado, "dupla_validacao": use_ia})

    except BedrockAuthError:
        raise
    except Exception:
        logger.exception("Falha no processamento de classificação")
        return image_error_response(500)
