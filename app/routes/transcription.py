from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
import logging

from app.services.bedrock_client import BedrockAuthError
from app.services.double_validation_service import (
    get_bedrock_client_from_request,
    parse_ia_flag,
    validate_transcription_with_bedrock,
)
from app.utils.api_token import require_api_token
from app.utils.upload_handler import (
    validate_extension, read_and_validate_size, save_temp_file, remove_temp_file
)
from app.utils.error_handlers import (
    error_response,
    MSG_FORMAT_INVALID, MSG_TOO_LARGE, MSG_AUDIO_CORRUPT,
    MSG_DISK_FULL, MSG_SERVICE_UNAVAIL, MSG_INTERNAL_ERROR
)
from app.utils.document_extractor import extract_documents

logger = logging.getLogger(__name__)
router = APIRouter(dependencies=[Depends(require_api_token)])


@router.post("/transcreverAudio")
async def transcrever_audio(
    request: Request,
    audio: UploadFile = File(...),
    IA: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """
    Recebe arquivo de áudio, valida, transcreve e retorna texto.

    Returns:
        200: {"success": true, "texto": str}
        413: {"success": false, "erro": str}  — arquivo muito grande
        415: {"success": false, "erro": str}  — extensão não suportada
        422: {"success": false, "erro": str}  — campo ausente ou áudio corrompido
        500: {"success": false, "erro": str}  — erro inesperado
        503: {"success": false, "erro": str}  — modelo indisponível
        507: {"success": false, "erro": str}  — falha de escrita em disco
    """
    temp_path = None
    try:
        # 1. Validate extension → ValueError → 415
        file_extension = validate_extension(audio.filename)

        # 2. Read and validate size → ValueError → 413
        file_content = await read_and_validate_size(audio)

        # 3. Save temp file → OSError → 507
        temp_path = save_temp_file(file_content, file_extension)

        # 4. Check model availability → RuntimeError → 503
        transcription_service = request.app.state.transcription_service
        if not transcription_service.is_available:
            raise RuntimeError("modelo indisponível")

        # 5. Transcribe → ValueError → 422 (corrupt), RuntimeError → 503
        transcribed_text = transcription_service.transcribe(str(temp_path))
        use_ia = parse_ia_flag(IA, default=True)
        final_text = transcribed_text
        if use_ia:
            try:
                bedrock_client = get_bedrock_client_from_request(request)
                final_text = validate_transcription_with_bedrock(bedrock_client, transcribed_text)
            except BedrockAuthError:
                # Sem token válido da Bedrock, devolve o texto do Whisper.
                logger.warning(
                    "Dupla validação da Bedrock sem autenticação válida; "
                    "retornando a transcrição do Whisper."
                )
                use_ia = False
                final_text = transcribed_text

        # 6. Return success
        documents = extract_documents(final_text)
        payload = {
            "success": True,
            "texto": final_text,
            "cpf": documents["cpf"],
            "cnpj": documents["cnpj"],
            "rg": documents["rg"],
            "dupla_validacao": use_ia,
        }
        if use_ia:
            payload["transcricao_original"] = transcribed_text
        return JSONResponse(content=payload)

    except BedrockAuthError:
        raise

    except ValueError as exc:
        logger.exception("Erro de validação: %s", exc)
        # Distinguish: extension error vs size error vs audio corrupt
        error_message = str(exc)
        if "Extensão" in error_message or "extensão" in error_message:
            return error_response(415, MSG_FORMAT_INVALID)
        elif "100 MB" in error_message or "excede" in error_message:
            return error_response(413, MSG_TOO_LARGE)
        else:
            return error_response(422, MSG_AUDIO_CORRUPT)

    except OSError as exc:
        logger.exception("Erro de disco: %s", exc)
        return error_response(507, MSG_DISK_FULL)

    except RuntimeError as exc:
        logger.exception("Erro de runtime: %s", exc)
        return error_response(503, MSG_SERVICE_UNAVAIL)

    except Exception as exc:
        logger.exception("Erro inesperado: %s", exc)
        return error_response(500, MSG_INTERNAL_ERROR)

    finally:
        remove_temp_file(temp_path)
