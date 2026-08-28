"""Rota GET /health para os serviços habilitados no perfil atual."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter(tags=["Sistema"])

_SERVICE_STATES = {
    "transcription": ("transcricao", "transcription_service"),
    "safety": ("seguranca", "safety_service"),
    "ocr": ("ocr", "ocr_service"),
    "document_analysis": ("analise_documento", "document_analysis_service"),
    "vision": ("visao", "vision_service"),
    "classification": ("classificacao", "classification_service"),
    "text": ("texto", "text_service"),
    "evaluation": ("avaliacao", "evaluation_service"),
    "async_jobs": ("jobs_assincronos", "document_job_service"),
}


@router.get(
    "/health",
    summary="Status da API",
    description="Retorna o status dos serviços habilitados no startup.",
    response_description="Status de cada serviço habilitado e disponibilidade geral.",
)
async def health(request: Request) -> JSONResponse:
    """Verifica somente os serviços previstos pelo perfil ativo."""
    enabled = getattr(request.app.state, "enabled_service_names", tuple(_SERVICE_STATES))
    servicos = {
        public_name: getattr(request.app.state, state_name, None)
        for service_name, (public_name, state_name) in _SERVICE_STATES.items()
        if service_name in enabled
    }
    status_servicos = {
        nome: "ok" if svc is not None and getattr(svc, "is_available", True) else "indisponivel"
        for nome, svc in servicos.items()
    }
    todos_ok = bool(status_servicos) and all(status == "ok" for status in status_servicos.values())

    return JSONResponse(
        status_code=200 if todos_ok else 503,
        content={
            "status": "ok" if todos_ok else "degradado",
            "servicos": status_servicos,
        },
    )
