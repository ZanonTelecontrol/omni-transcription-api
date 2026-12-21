from contextlib import asynccontextmanager
import asyncio
import hmac
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.routes.auth import router as auth_router
from app.routes.health import router as health_router
from app.services.bedrock_client import (
    BedrockAuthError,
    reset_current_bedrock_token,
    set_current_bedrock_token,
)
from app.utils.api_token import (
    ApiTokenDocsMiddleware,
    ensure_api_key_configured,
    register_api_token_exception_handler,
)
from app.utils.config import get_cors_allowed_origins, get_enabled_service_names, get_uploads_dir
from app.utils.error_handlers import MSG_DOCUMENT_INVALID, MSG_IMAGE_INVALID
from app.utils.uploads_cleanup import uploads_cleanup_loop

load_dotenv()  # carrega variáveis do .env antes de selecionar o perfil
ensure_api_key_configured()  # token obrigatório — falha o boot se ausente/vazio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# O perfil é definido uma vez por processo. Assim, as rotas e o lifecycle
# carregam exatamente o mesmo conjunto de serviços durante um cold start.
ENABLED_SERVICE_NAMES = frozenset(get_enabled_service_names())
_SERVICE_DEFINITIONS = []

if "transcription" in ENABLED_SERVICE_NAMES:
    from app.routes import router as transcription_router
    from app.services.transcription_service import TranscriptionService

    _SERVICE_DEFINITIONS.append(("transcription", "transcription_service", "TranscriptionService", "modelo de transcrição"))
if "safety" in ENABLED_SERVICE_NAMES:
    from app.routes.safety import router as safety_router
    from app.services.safety_service import SafetyService

    _SERVICE_DEFINITIONS.append(("safety", "safety_service", "SafetyService", "SafetyService"))
if "ocr" in ENABLED_SERVICE_NAMES:
    from app.routes.analysis import router as analysis_router
    from app.services.ocr_service import OcrService

    _SERVICE_DEFINITIONS.append(("ocr", "ocr_service", "OcrService", "OcrService"))
if "document_analysis" in ENABLED_SERVICE_NAMES:
    from app.routes.document_analysis import router as document_analysis_router
    from app.services.document_analysis_service import DocumentAnalysisService

    _SERVICE_DEFINITIONS.append(("document_analysis", "document_analysis_service", "DocumentAnalysisService", "PP-StructureV3"))
if "vision" in ENABLED_SERVICE_NAMES:
    from app.routes.vision import router as vision_router
    from app.services.vision_service import VisionService

    _SERVICE_DEFINITIONS.append(("vision", "vision_service", "VisionService", "VisionService"))
if "classification" in ENABLED_SERVICE_NAMES:
    from app.routes.classification import router as classification_router
    from app.services.classification_service import ClassificationService

    _SERVICE_DEFINITIONS.append(("classification", "classification_service", "ClassificationService", "ClassificationService"))
if "text" in ENABLED_SERVICE_NAMES:
    from app.routes.conversa import router as conversa_router
    from app.routes.nf_ocr import router as nf_ocr_router
    from app.routes.resumir_conversa import router as resumir_conversa_router
    from app.routes.text_interpretation import router as text_interpretation_router
    from app.services.text_service import TextService

    _SERVICE_DEFINITIONS.append(("text", "text_service", "TextService", "TextService"))
if "async_jobs" in ENABLED_SERVICE_NAMES:
    from app.routes.async_document_jobs import router as async_document_jobs_router
    from app.services.document_job_service import DocumentJobService

    _SERVICE_DEFINITIONS.append(("async_jobs", "document_job_service", "DocumentJobService", "DocumentJobService"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega somente os serviços definidos para o perfil deste processo."""
    app.state.enabled_service_names = ENABLED_SERVICE_NAMES

    for _, state_name, factory_name, display_name in _SERVICE_DEFINITIONS:
        service = globals()[factory_name]()
        try:
            service.load_model()
        except Exception:
            logger.exception("Falha crítica ao carregar %s.", display_name)
            raise
        setattr(app.state, state_name, service)

    _ensure_uploads_dir()
    stop_cleanup = asyncio.Event()
    cleanup_task = asyncio.create_task(
        uploads_cleanup_loop(stop_cleanup),
        name="uploads-cleanup",
    )
    try:
        yield
    finally:
        stop_cleanup.set()
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass
        for service_attr in ("text_service", "vision_service"):
            service = getattr(app.state, service_attr, None)
            bedrock_client = getattr(service, "_bedrock_client", None)
            if bedrock_client is not None and hasattr(bedrock_client, "close"):
                bedrock_client.close()


def _ensure_uploads_dir() -> None:
    """Cria o diretório temporário configurado, incluindo /tmp no Lambda."""
    Path(get_uploads_dir()).mkdir(parents=True, exist_ok=True)


app = FastAPI(
    title="omni-transcription-api",
    description="API de transcrição de áudio (PT-BR). Perfis legados de mídia/documentos podem coexistir conforme serviços habilitados no startup.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url=None,
)

register_api_token_exception_handler(app)
app.add_middleware(ApiTokenDocsMiddleware)
# Somente as origens explicitamente listadas em CORS_ALLOWED_ORIGINS (ou o
# padrão local http://localhost:4200) podem chamar a API a partir de um
# navegador. Não usamos "*" em allow_origins porque isso permitiria qualquer
# site remoto. allow_headers="*" apenas libera cabeçalhos de requisição
# (Accept, Authorization, cabeçalhos customizados do cliente); a origem
# continua sendo o controle de acesso real.
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(get_cors_allowed_origins()),
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Bedrock-Token", "Accept"],
)

app.include_router(health_router, tags=["Sistema"])
app.include_router(auth_router, tags=["Autenticação"])
if "transcription" in ENABLED_SERVICE_NAMES:
    app.include_router(transcription_router, tags=["Áudio"])
if "vision" in ENABLED_SERVICE_NAMES:
    app.include_router(vision_router, tags=["Imagem"])
if "ocr" in ENABLED_SERVICE_NAMES:
    app.include_router(analysis_router, tags=["Imagem"])
if "document_analysis" in ENABLED_SERVICE_NAMES:
    app.include_router(document_analysis_router, tags=["Documentos"])
if "classification" in ENABLED_SERVICE_NAMES:
    app.include_router(classification_router, tags=["Imagem"])
if "safety" in ENABLED_SERVICE_NAMES:
    app.include_router(safety_router, tags=["Imagem"])
if "text" in ENABLED_SERVICE_NAMES:
    app.include_router(text_interpretation_router, tags=["Texto"])
    app.include_router(nf_ocr_router, tags=["Nota Fiscal"])
    app.include_router(conversa_router, tags=["Conversa"])
    app.include_router(resumir_conversa_router, tags=["Conversa"])
if "async_jobs" in ENABLED_SERVICE_NAMES:
    app.include_router(async_document_jobs_router)


_IMAGE_ROUTE_PATHS = {"/extrairTextoImagem", "/descreverImagem", "/classificarImagem"}
_DOCUMENT_ROUTE_PATHS = {"/analisarDocumento", "/verificarNotaFiscal"}


@app.middleware("http")
async def _bedrock_token_middleware(request: Request, call_next):
    """Propaga o Bearer token Bedrock (sem vazar TRANSCRIPTION_API_KEY) e adiciona headers de segurança."""
    bedrock_header = request.headers.get("X-Bedrock-Token", "").strip()
    token = None
    if bedrock_header:
        token = bedrock_header
    else:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            candidate = auth_header[7:].strip() or None
            api_key = os.getenv("TRANSCRIPTION_API_KEY", "").strip()
            # Evita encaminhar a chave interna de transcrição para a Bedrock API.
            if candidate and not (api_key and hmac.compare_digest(candidate, api_key)):
                token = candidate
    reset_token = set_current_bedrock_token(token)
    try:
        response = await call_next(request)
    finally:
        reset_current_bedrock_token(reset_token)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


@app.exception_handler(BedrockAuthError)
async def _bedrock_auth_exception_handler(request: Request, exc: BedrockAuthError):
    """Retorna 401/403 padronizado quando o token Bedrock está ausente, inválido ou expirado."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": str(exc), "error_code": exc.error_code},
    )


@app.exception_handler(RequestValidationError)
async def _image_validation_exception_handler(request: Request, exc: RequestValidationError):
    """Padroniza erros de multipart das rotas de imagem e documentos."""
    if request.url.path in _IMAGE_ROUTE_PATHS:
        return JSONResponse(status_code=400, content={"success": False, "error": MSG_IMAGE_INVALID})
    if request.url.path in _DOCUMENT_ROUTE_PATHS:
        return JSONResponse(status_code=400, content={"success": False, "error": MSG_DOCUMENT_INVALID})
    return await request_validation_exception_handler(request, exc)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
