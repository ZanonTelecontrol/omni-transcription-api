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
    validate_image_description_with_bedrock,
)
from app.utils.error_handlers import image_error_response
from app.utils.upload_handler import image_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()


def _ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


def _parse_json_result(resposta_bruta: str) -> object:
    """Limpa markdown e faz parse do JSON retornado pelo modelo."""
    texto = resposta_bruta.strip()
    if texto.startswith("```"):
        texto = texto.split("\n", 1)[-1]
        if "```" in texto:
            texto = texto.rsplit("```", 1)[0]
        texto = texto.strip()
    try:
        return json.loads(texto)
    except (json.JSONDecodeError, ValueError):
        return resposta_bruta


@router.post("/descreverImagem")
async def descrever_imagem(
    request: Request,
    image: UploadFile | None = File(default=None),
    tasks: Annotated[str | None, Form()] = None,
    detalhado: Annotated[str | None, Form()] = None,
    max_image_size: Annotated[int | None, Form()] = None,
    max_tokens: Annotated[int | None, Form()] = None,
    usar_safety: Annotated[str | None, Form()] = None,
    IA: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """
    POST /descreverImagem

    Parâmetros:
      - image: jpg, jpeg, png, webp (máx 100 MB)
      - tasks: JSON array de campos, ex: ["produtos","danos","cartao_credito"]
      - detalhado: "true" (padrão) extrai dados completos; "false" retorna true/false por campo
      - max_image_size: sobrescreve VISION_MAX_IMAGE_SIZE para esta requisição (px)
      - max_tokens: sobrescreve VISION_MAX_NEW_TOKENS para esta requisição
    """
    task_list: list[str] | None = None
    if tasks:
        try:
            parsed = json.loads(tasks)
            if isinstance(parsed, list):
                task_list = [str(t) for t in parsed]
        except (json.JSONDecodeError, TypeError):
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Campo 'tasks' deve ser um JSON array, ex: [\"produtos\",\"danos\"]"},
            )

    _detalhado = detalhado is None or detalhado.strip().lower() not in ("false", "0", "no")

    t0 = time.monotonic()
    logger.info("[T0] descreverImagem recebida")

    try:
        async with image_pipeline(image, request.app.state.safety_service,
                                   usar_safety=usar_safety is None or usar_safety.strip().lower() not in ("false", "0", "no")) as ctx:
            if ctx["response"]:
                return ctx["response"]

            logger.info("[T1] pipeline OK: %dms | %d bytes", _ms(t0), len(ctx["content"]))

            resposta_bruta = request.app.state.vision_service.describe(
                str(ctx["temp_path"]),
                task_list,
                detalhado=_detalhado,
                max_image_size=max_image_size,
                max_tokens=max_tokens,
            )

            if not resposta_bruta.strip():
                logger.error("VisionService retornou resposta vazia")
                return image_error_response(500)

            resultado = _parse_json_result(resposta_bruta)
            use_ia = parse_ia_flag(IA, default=True)
            if use_ia:
                bedrock_client = get_bedrock_client_from_request(request)
                resultado = validate_image_description_with_bedrock(
                    bedrock_client,
                    ctx["temp_path"],
                    resultado,
                    task_list,
                    _detalhado,
                )

        logger.info("[T2] retorno ao cliente: %dms", _ms(t0))

        return JSONResponse(content={"success": True, "sensivel": False, "resultado": resultado, "dupla_validacao": use_ia})

    except BedrockAuthError:
        raise
    except Exception:
        logger.exception("Falha no processamento pós-gate")
        return image_error_response(500)
