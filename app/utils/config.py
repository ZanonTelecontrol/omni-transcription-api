"""
Leitura e validação das variáveis de ambiente da feature de moderação de imagem.

Todas as funções deste módulo são **totais**: qualquer conteúdo de ambiente
(ausente, vazio, texto arbitrário, notação científica, negativo, fracionário ou
fora de intervalo) produz um valor válido do domínio documentado, registrando
`logger.warning` sempre que o valor padrão é aplicado (R8.2, R8.4, R8.6).

O ambiente é lido em **tempo de uso**, não em tempo de import: o Threshold é
lido a cada `classify()` e o `min_chars` a cada requisição, o que permite
recalibrar sem reiniciar a Application.

Este módulo é consumido por `SafetyService` e `OcrService` e por isso não
importa nenhum símbolo de `fastapi` ou `starlette`.
"""

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_SAFETY_THRESHOLD = 0.5
DEFAULT_SAFETY_MODEL_VARIANT = "s"
VALID_MODEL_VARIANTS = frozenset({"xs", "s", "m", "l"})
DEFAULT_SAFETY_TIMEOUT_MS = 5000
DEFAULT_OCR_DOCUMENT_MIN_CHARS = 40
DEFAULT_OCR_LANGUAGE = "por"
DEFAULT_DOCUMENT_ANALYSIS_ENGINE = "pp-structure-v3"
DEFAULT_DOCUMENT_ANALYSIS_DEVICE = "cpu"
DEFAULT_DOCUMENT_ANALYSIS_ENABLE_MKLDNN = False
VALID_APP_RUNTIMES = frozenset({"local", "local_audio", "lambda", "lambda_api", "lambda_worker"})
LOCAL_ENABLED_SERVICES = (
    "transcription",
    "safety",
    "ocr",
    "document_analysis",
    "vision",
    "classification",
    "text",
)
LOCAL_AUDIO_ENABLED_SERVICES = ("transcription",)
LAMBDA_ENABLED_SERVICES = ("document_analysis", "text")
LAMBDA_API_ENABLED_SERVICES = ("async_jobs",)
LAMBDA_WORKER_ENABLED_SERVICES = ("document_analysis", "text")
# Nomes aceitos em ENABLED_SERVICES, na ordem estável usada para o resultado.
VALID_SERVICE_NAMES = (
    "transcription",
    "safety",
    "ocr",
    "document_analysis",
    "vision",
    "classification",
    "text",
    "async_jobs",
)
ENV_ENABLED_SERVICES = "ENABLED_SERVICES"


DEFAULT_CORS_ALLOWED_ORIGINS = ("http://localhost:4200",)


def get_cors_allowed_origins() -> tuple[str, ...]:
    """
    Lê `CORS_ALLOWED_ORIGINS` como lista separada por vírgulas de origens
    exatas (protocolo + host + porta), sem caminho.

    Ausente ou vazio resulta no padrão local `http://localhost:4200`. Um
    valor presente, mesmo que só contenha entradas inválidas, não usa o
    padrão silenciosamente: entradas inválidas são descartadas e avisadas
    no log, e apenas as origens válidas restantes são aplicadas.
    """
    raw = os.getenv("CORS_ALLOWED_ORIGINS")
    if raw is None or not raw.strip():
        return DEFAULT_CORS_ALLOWED_ORIGINS

    origins: list[str] = []
    for candidate in raw.split(","):
        origin = candidate.strip().rstrip("/")
        if not origin:
            continue
        if origin == "*":
            logger.warning("CORS_ALLOWED_ORIGINS contém '*'; ignorando entrada por ser insegura com credenciais.")
            continue
        if not (origin.startswith("http://") or origin.startswith("https://")):
            logger.warning("CORS_ALLOWED_ORIGINS contém origem inválida (%r); ignorando.", origin)
            continue
        origins.append(origin)

    if not origins:
        logger.warning("CORS_ALLOWED_ORIGINS sem origens válidas; usando padrão %r", DEFAULT_CORS_ALLOWED_ORIGINS)
        return DEFAULT_CORS_ALLOWED_ORIGINS
    return tuple(origins)


def get_app_runtime() -> str:
    """Retorna o perfil de execução da aplicação."""
    runtime = os.getenv("APP_RUNTIME", "local_audio").strip().lower()
    if runtime not in VALID_APP_RUNTIMES:
        logger.warning("APP_RUNTIME inválido (%r), usando perfil local_audio", runtime)
        return "local_audio"
    return runtime


def get_enabled_service_names() -> tuple[str, ...]:
    """Seleciona os serviços carregados no startup para o perfil ativo."""
    runtime = get_app_runtime()
    if runtime == "lambda_api":
        return LAMBDA_API_ENABLED_SERVICES
    if runtime == "lambda":
        return LAMBDA_ENABLED_SERVICES
    if runtime == "lambda_worker":
        return LAMBDA_WORKER_ENABLED_SERVICES

    # Override por ENABLED_SERVICES vale só para perfis locais; os perfis Lambda
    # o ignoram para evitar configuração acidental em produção.
    override = _parse_enabled_services_env()
    if override:
        return override
    if runtime == "local_audio":
        return LOCAL_AUDIO_ENABLED_SERVICES
    return LOCAL_ENABLED_SERVICES


def _parse_enabled_services_env() -> tuple[str, ...]:
    """Lê `ENABLED_SERVICES` (lista separada por vírgula); vazio se ausente ou sem nomes válidos."""
    raw = os.getenv(ENV_ENABLED_SERVICES, "").strip()
    if not raw:
        return ()
    requested = {name.strip().lower() for name in raw.split(",") if name.strip()}
    unknown = sorted(requested - set(VALID_SERVICE_NAMES))
    if unknown:
        logger.warning("%s contém serviços desconhecidos, ignorando: %s", ENV_ENABLED_SERVICES, ", ".join(unknown))
    valid = tuple(name for name in VALID_SERVICE_NAMES if name in requested)
    if not valid:
        logger.warning("%s sem nomes válidos (%r), usando o padrão do perfil", ENV_ENABLED_SERVICES, raw)
    return valid


def get_uploads_dir() -> str:
    """Retorna diretório gravável para uploads temporários."""
    default = "/tmp/uploads" if get_app_runtime() in {"lambda", "lambda_worker", "local_audio"} else "uploads"
    return os.getenv("UPLOADS_DIR", default).strip() or default


def get_max_upload_size_bytes() -> int:
    """Retorna o limite do upload síncrono, adequado ao tipo de execução."""
    runtime = get_app_runtime()
    if runtime in {"lambda", "lambda_worker"}:
        default_mb = 5
    elif runtime == "local_audio":
        default_mb = 25
    else:
        default_mb = 100
    raw = os.getenv("MAX_UPLOAD_SIZE_MB")
    if raw is None:
        return default_mb * 1024 * 1024
    value = _parse_int(raw)
    if value is None or not 1 <= value <= 100:
        logger.warning(
            "MAX_UPLOAD_SIZE_MB inválido (%r), usando padrão %d MB", raw, default_mb
        )
        return default_mb * 1024 * 1024
    return value * 1024 * 1024


def get_uploads_cleanup_interval_seconds() -> int:
    """Intervalo entre varreduras de limpeza de uploads (0 desliga a rotina periódica)."""
    default = 1800  # 30 minutos
    raw = os.getenv("UPLOADS_CLEANUP_INTERVAL_SECONDS")
    if raw is None:
        return default
    value = _parse_int(raw)
    if value is None or value < 0:
        logger.warning(
            "UPLOADS_CLEANUP_INTERVAL_SECONDS inválido (%r), usando padrão %d",
            raw,
            default,
        )
        return default
    return value


def get_uploads_cleanup_max_age_seconds() -> int:
    """Idade mínima (mtime) para um arquivo em uploads ser removido pela limpeza."""
    default = 3600  # 60 minutos
    raw = os.getenv("UPLOADS_CLEANUP_MAX_AGE_SECONDS")
    if raw is None:
        return default
    value = _parse_int(raw)
    if value is None or value < 1:
        logger.warning(
            "UPLOADS_CLEANUP_MAX_AGE_SECONDS inválido (%r), usando padrão %d",
            raw,
            default,
        )
        return default
    return value


ENV_SAFETY_THRESHOLD = "SAFETY_THRESHOLD"
ENV_SAFETY_MODEL_VARIANT = "SAFETY_MODEL_VARIANT"
ENV_SAFETY_TIMEOUT_MS = "SAFETY_TIMEOUT_MS"
ENV_OCR_DOCUMENT_MIN_CHARS = "OCR_DOCUMENT_MIN_CHARS"
ENV_OCR_LANGUAGE = "OCR_LANGUAGE"
ENV_DOCUMENT_ANALYSIS_ENGINE = "DOCUMENT_ANALYSIS_ENGINE"
ENV_DOCUMENT_ANALYSIS_DEVICE = "DOCUMENT_ANALYSIS_DEVICE"
ENV_DOCUMENT_ANALYSIS_ENABLE_MKLDNN = "DOCUMENT_ANALYSIS_ENABLE_MKLDNN"


def get_safety_threshold() -> float:
    """
    Lê `SAFETY_THRESHOLD` como float em [0.0, 1.0] (R8.1).

    Valor ausente, não convertível para float, `nan`, infinito ou fora do
    intervalo resulta em `DEFAULT_SAFETY_THRESHOLD` com aviso no log (R8.2).
    """
    raw = os.getenv(ENV_SAFETY_THRESHOLD)
    if raw is None:
        return _default(ENV_SAFETY_THRESHOLD, DEFAULT_SAFETY_THRESHOLD, "ausente")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _default(
            ENV_SAFETY_THRESHOLD, DEFAULT_SAFETY_THRESHOLD, f"inválido ({raw!r})"
        )
    # A comparação encadeada descarta nan (toda comparação é falsa) e infinitos.
    if not 0.0 <= value <= 1.0:
        return _default(
            ENV_SAFETY_THRESHOLD,
            DEFAULT_SAFETY_THRESHOLD,
            f"fora do intervalo [0.0, 1.0] ({raw!r})",
        )
    return value


def get_safety_model_variant() -> str:
    """
    Lê `SAFETY_MODEL_VARIANT` restrito a `{"xs", "s", "m", "l"}` (R8.3).

    Valor ausente ou fora do conjunto resulta em
    `DEFAULT_SAFETY_MODEL_VARIANT` com aviso no log (R8.4).
    """
    raw = os.getenv(ENV_SAFETY_MODEL_VARIANT)
    if raw is None:
        return _default(
            ENV_SAFETY_MODEL_VARIANT, DEFAULT_SAFETY_MODEL_VARIANT, "ausente"
        )
    if raw not in VALID_MODEL_VARIANTS:
        return _default(
            ENV_SAFETY_MODEL_VARIANT,
            DEFAULT_SAFETY_MODEL_VARIANT,
            f"fora de {{xs, s, m, l}} ({raw!r})",
        )
    return raw


def get_safety_timeout_ms() -> int:
    """
    Lê `SAFETY_TIMEOUT_MS` como inteiro maior que zero (R8.5).

    Valor ausente, não convertível para inteiro (inclusive fracionário ou em
    notação científica) ou menor ou igual a zero resulta em
    `DEFAULT_SAFETY_TIMEOUT_MS` com aviso no log (R8.6).
    """
    raw = os.getenv(ENV_SAFETY_TIMEOUT_MS)
    if raw is None:
        return _default(ENV_SAFETY_TIMEOUT_MS, DEFAULT_SAFETY_TIMEOUT_MS, "ausente")
    value = _parse_int(raw)
    if value is None or value <= 0:
        return _default(
            ENV_SAFETY_TIMEOUT_MS,
            DEFAULT_SAFETY_TIMEOUT_MS,
            f"não é inteiro maior que zero ({raw!r})",
        )
    return value


def get_ocr_document_min_chars() -> int:
    """
    Lê `OCR_DOCUMENT_MIN_CHARS` como inteiro maior ou igual a zero (R8.7).

    Valor ausente, não convertível para inteiro ou negativo resulta em
    `DEFAULT_OCR_DOCUMENT_MIN_CHARS` com aviso no log.
    """
    raw = os.getenv(ENV_OCR_DOCUMENT_MIN_CHARS)
    if raw is None:
        return _default(
            ENV_OCR_DOCUMENT_MIN_CHARS, DEFAULT_OCR_DOCUMENT_MIN_CHARS, "ausente"
        )
    value = _parse_int(raw)
    if value is None or value < 0:
        return _default(
            ENV_OCR_DOCUMENT_MIN_CHARS,
            DEFAULT_OCR_DOCUMENT_MIN_CHARS,
            f"não é inteiro maior ou igual a zero ({raw!r})",
        )
    return value


def get_ocr_language() -> str:
    """
    Lê `OCR_LANGUAGE`, com padrão `"por"` (R8.8).

    Um código de idioma configurado é repassado exatamente como veio do
    ambiente. Valor ausente, vazio ou composto apenas de espaços em branco
    resulta em `DEFAULT_OCR_LANGUAGE` com aviso no log.
    """
    raw = os.getenv(ENV_OCR_LANGUAGE)
    if raw is None:
        return _default(ENV_OCR_LANGUAGE, DEFAULT_OCR_LANGUAGE, "ausente")
    if not raw.strip():
        return _default(ENV_OCR_LANGUAGE, DEFAULT_OCR_LANGUAGE, "vazio")
    return raw


def get_document_analysis_engine() -> str:
    """Retorna o motor suportado para análise estrutural de documentos."""
    raw = os.getenv(ENV_DOCUMENT_ANALYSIS_ENGINE, DEFAULT_DOCUMENT_ANALYSIS_ENGINE).strip().lower()
    if raw != DEFAULT_DOCUMENT_ANALYSIS_ENGINE:
        return _default(
            ENV_DOCUMENT_ANALYSIS_ENGINE,
            DEFAULT_DOCUMENT_ANALYSIS_ENGINE,
            f"não suportado ({raw!r})",
        )
    return raw


def get_document_analysis_device() -> str:
    """Retorna o dispositivo do Paddle; CPU é o padrão seguro da API."""
    raw = os.getenv(ENV_DOCUMENT_ANALYSIS_DEVICE, DEFAULT_DOCUMENT_ANALYSIS_DEVICE).strip().lower()
    if not raw:
        return _default(ENV_DOCUMENT_ANALYSIS_DEVICE, DEFAULT_DOCUMENT_ANALYSIS_DEVICE, "vazio")
    return raw


def get_document_analysis_enable_mkldnn() -> bool:
    """Desativa oneDNN por padrão para compatibilidade do PP-StructureV3 em CPU."""
    raw = os.getenv(ENV_DOCUMENT_ANALYSIS_ENABLE_MKLDNN, "false").strip().lower()
    if raw in {"true", "1", "yes", "sim"}:
        return True
    if raw in {"false", "0", "no", "nao", "não"}:
        return False
    return _default(
        ENV_DOCUMENT_ANALYSIS_ENABLE_MKLDNN,
        DEFAULT_DOCUMENT_ANALYSIS_ENABLE_MKLDNN,
        f"inválido ({raw!r})",
    )


def _parse_int(raw: str) -> int | None:
    """Converte `raw` para `int`, retornando `None` quando não é um inteiro."""
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _default(name: str, default_value, reason: str):
    """Registra o aviso exigido pelo R8 e devolve o valor padrão da variável."""
    logger.warning("%s %s: usando padrão %r", name, reason, default_value)
    return default_value


# ---------------------------------------------------------------------------
# Jobs assíncronos de documentos (S3 + SQS + DynamoDB)
# ---------------------------------------------------------------------------

def _get_required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} deve ser configurada no ambiente assíncrono.")
    return value


def get_aws_region() -> str | None:
    """Permite ao SDK usar a região do runtime quando AWS_REGION não estiver definida."""
    return os.getenv("AWS_REGION", "").strip() or None


def get_async_document_bucket() -> str:
    return _get_required_env("ASYNC_DOCUMENT_BUCKET")


def get_async_document_job_table() -> str:
    return _get_required_env("ASYNC_DOCUMENT_JOB_TABLE")


def get_async_document_queue_url() -> str:
    return _get_required_env("ASYNC_DOCUMENT_QUEUE_URL")


def get_async_document_webhook_queue_url() -> str:
    return _get_required_env("ASYNC_DOCUMENT_WEBHOOK_QUEUE_URL")


def get_async_document_upload_prefix() -> str:
    return os.getenv("ASYNC_DOCUMENT_UPLOAD_PREFIX", "inputs").strip().strip("/") or "inputs"


def get_async_document_result_prefix() -> str:
    return os.getenv("ASYNC_DOCUMENT_RESULT_PREFIX", "results").strip().strip("/") or "results"


def get_async_max_upload_size_bytes() -> int:
    value = _get_positive_int_env("ASYNC_DOCUMENT_MAX_UPLOAD_SIZE_MB", 25)
    if value > 1024:
        logger.warning("ASYNC_DOCUMENT_MAX_UPLOAD_SIZE_MB excede 1024 MB; usando padrão 25 MB")
        value = 25
    return value * 1024 * 1024


def get_async_document_url_expiration_seconds() -> int:
    value = _get_positive_int_env("ASYNC_DOCUMENT_URL_EXPIRATION_SECONDS", 900)
    if not 60 <= value <= 3600:
        logger.warning("ASYNC_DOCUMENT_URL_EXPIRATION_SECONDS fora do intervalo [60, 3600]; usando 900")
        return 900
    return value


def get_async_job_ttl_seconds() -> int:
    days = _get_positive_int_env("ASYNC_DOCUMENT_JOB_TTL_DAYS", 7)
    if days > 90:
        logger.warning("ASYNC_DOCUMENT_JOB_TTL_DAYS excede 90; usando 7")
        days = 7
    return days * 24 * 60 * 60


def get_async_document_lease_seconds() -> int:
    value = _get_positive_int_env("ASYNC_DOCUMENT_LEASE_SECONDS", 870)
    if not 60 <= value <= 900:
        logger.warning("ASYNC_DOCUMENT_LEASE_SECONDS fora do intervalo [60, 900]; usando 870")
        return 870
    return value


def get_async_document_webhook_signing_secret() -> str:
    return os.getenv("WEBHOOK_SIGNING_SECRET", "").strip()


# ---------------------------------------------------------------------------
# VisionService
# ---------------------------------------------------------------------------

def get_vision_model_name() -> str:
    return os.getenv("VISION_MODEL_NAME", "Qwen/Qwen2-VL-2B-Instruct").strip()


def get_vision_max_image_size() -> int:
    raw = os.getenv("VISION_MAX_IMAGE_SIZE")
    if raw is None:
        return 384
    v = _parse_int(raw)
    if v is None or v <= 0:
        logger.warning("VISION_MAX_IMAGE_SIZE inválido (%r), usando padrão 384", raw)
        return 384
    return v


def get_vision_max_new_tokens() -> int:
    raw = os.getenv("VISION_MAX_NEW_TOKENS")
    if raw is None:
        return 128
    v = _parse_int(raw)
    if v is None or v <= 0:
        logger.warning("VISION_MAX_NEW_TOKENS inválido (%r), usando padrão 128", raw)
        return 128
    return v


def get_vision_num_threads() -> int:
    import os as _os
    default = _os.cpu_count() or 4
    raw = os.getenv("VISION_NUM_THREADS")
    if raw is None:
        return default
    v = _parse_int(raw)
    if v is None or v <= 0:
        logger.warning("VISION_NUM_THREADS inválido (%r), usando padrão %d", raw, default)
        return default
    return v


# ---------------------------------------------------------------------------
# ClassificationService (CLIP)
# ---------------------------------------------------------------------------

def get_clip_model_name() -> str:
    return os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32").strip()


def get_clip_threshold() -> float:
    raw = os.getenv("CLIP_THRESHOLD")
    if raw is None:
        return 0.25
    try:
        v = float(raw)
        if not 0.0 <= v <= 1.0:
            raise ValueError
        return v
    except ValueError:
        logger.warning("CLIP_THRESHOLD inválido (%r), usando padrão 0.25", raw)
        return 0.25


# ---------------------------------------------------------------------------
# TextService
# ---------------------------------------------------------------------------

_TEXT_BACKENDS = frozenset({"bedrock", "local"})


def _get_text_backend_env(name: str, default: str) -> str:
    value = os.getenv(name, default).strip().lower()
    if value == "groq":
        logger.warning("%s='groq' foi substituído por 'bedrock'; usando 'bedrock'.", name)
        return "bedrock"
    if value not in _TEXT_BACKENDS:
        logger.warning("%s inválido (%r), usando padrão %s", name, value, default)
        return default
    return value


def get_text_backend() -> str:
    """Backend primário: Bedrock API ou modelo local."""
    return _get_text_backend_env("TEXT_BACKEND", "bedrock")


def get_text_fallback_backend() -> str:
    """Backend de contingência usado quando o primário falha."""
    return _get_text_backend_env("TEXT_FALLBACK_BACKEND", "local")


def _get_positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = _parse_int(raw)
    if value is None or value <= 0:
        logger.warning("%s inválido (%r), usando padrão %d", name, raw, default)
        return default
    return value


def get_evaluation_max_new_tokens(*, apenas_nota: bool) -> int:
    """Define o orçamento Groq da avaliação; listas de notas precisam de margem."""
    full_default = 2048
    full_limit = _get_positive_int_env("EVALUATION_MAX_NEW_TOKENS", full_default)
    if apenas_nota:
        return min(_get_positive_int_env("EVALUATION_NOTE_MAX_NEW_TOKENS", 1024), 4096)
    return full_limit


def get_evaluation_max_chars() -> int:
    """Limita o material de redação enviado à Groq para controlar custo e contexto."""
    value = _get_positive_int_env("EVALUATION_MAX_CHARS", 30000)
    if value > 100000:
        logger.warning("EVALUATION_MAX_CHARS excede 100000; usando padrão 30000")
        return 30000
    return value


def get_evaluation_batch_max_chars() -> int:
    """Limita uma prova completa para uma única chamada à Groq."""
    value = _get_positive_int_env("EVALUATION_BATCH_MAX_CHARS", 220000)
    if value > 300000:
        logger.warning("EVALUATION_BATCH_MAX_CHARS excede 300000; usando padrão 220000")
        return 220000
    return value


def get_evaluation_groq_timeout_seconds() -> int:
    """Impede que uma chamada à Groq mantenha a requisição aberta indefinidamente."""
    value = _get_positive_int_env("EVALUATION_GROQ_TIMEOUT_SECONDS", 120)
    if not 10 <= value <= 300:
        logger.warning("EVALUATION_GROQ_TIMEOUT_SECONDS fora do intervalo [10, 300]; usando 120")
        return 120
    return value


def get_evaluation_document_timeout_seconds() -> int:
    """Limita o OCR de PDFs digitalizados no modo de avaliação."""
    value = _get_positive_int_env("EVALUATION_DOCUMENT_TIMEOUT_SECONDS", 90)
    if not 10 <= value <= 180:
        logger.warning("EVALUATION_DOCUMENT_TIMEOUT_SECONDS fora do intervalo [10, 180]; usando 90")
        return 90
    return value


def get_text_max_tokens() -> int:
    """Limite padrão do Groq; o runtime local usa 128 quando não configurado."""
    return _get_positive_int_env("TEXT_MAX_NEW_TOKENS", 512)


def get_text_local_max_tokens() -> int:
    """Teto absoluto de tokens de saída do runtime local."""
    return _get_positive_int_env("TEXT_MAX_NEW_TOKENS", 1024)


def get_text_local_repeat_penalty(override: float | None = None) -> float:
    """Retorna a penalidade local, priorizando o override de uma requisição."""
    raw = override if override is not None else os.getenv("TEXT_LOCAL_REPEAT_PENALTY", "1.15")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning("TEXT_LOCAL_REPEAT_PENALTY inválido (%r), usando padrão 1.15", raw)
        return 1.15
    if not 1.0 <= value <= 2.0:
        logger.warning("TEXT_LOCAL_REPEAT_PENALTY fora do intervalo [1.0, 2.0] (%r), usando padrão 1.15", raw)
        return 1.15
    return value


def get_text_dynamic_tokens() -> bool:
    raw = os.getenv("TEXT_DYNAMIC_TOKENS", "true").strip().lower()
    if raw in {"true", "1", "yes", "sim"}:
        return True
    if raw in {"false", "0", "no", "nao", "não"}:
        return False
    logger.warning("TEXT_DYNAMIC_TOKENS inválido (%r), usando padrão true", raw)
    return True


def get_bedrock_api_url() -> str:
    return os.getenv("BEDROCK_API_URL", "https://apia.telecontrol.com.br/api/v1").strip().rstrip("/")


def get_bedrock_model() -> str | None:
    model = os.getenv("BEDROCK_MODEL", "").strip()
    return model or None


def get_bedrock_timeout_seconds() -> int:
    raw = os.getenv("BEDROCK_TIMEOUT_SECONDS") or os.getenv("EVALUATION_GROQ_TIMEOUT_SECONDS")
    if raw is None:
        return 120
    value = _parse_int(raw)
    if value is None or not 10 <= value <= 300:
        logger.warning("BEDROCK_TIMEOUT_SECONDS fora do intervalo [10, 300]; usando 120")
        return 120
    return value


def get_groq_model() -> str:
    return os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()


def get_text_local_model() -> str:
    return os.getenv("TEXT_MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct").strip()


def get_text_local_runtime() -> str:
    value = os.getenv("TEXT_LOCAL_RUNTIME", "transformers").strip().lower()
    if value not in {"transformers", "llamacpp"}:
        logger.warning("TEXT_LOCAL_RUNTIME inválido (%r), usando padrão transformers", value)
        return "transformers"
    return value


def get_text_local_dtype() -> str:
    value = os.getenv("TEXT_LOCAL_DTYPE", "float32").strip().lower()
    if value not in {"float32", "bfloat16"}:
        logger.warning("TEXT_LOCAL_DTYPE inválido (%r), usando padrão float32", value)
        return "float32"
    return value


def get_text_num_threads() -> int:
    # Limita o padrão a 8 para não ocupar todas as threads lógicas em CPU.
    default = min(os.cpu_count() or 4, 8)
    return _get_positive_int_env("TEXT_NUM_THREADS", default)


def get_text_num_interop_threads() -> int:
    # A geração é sequencial por token; um único pool inter-op evita sobrecarga.
    return _get_positive_int_env("TEXT_NUM_INTEROP_THREADS", 1)


def get_text_local_model_path() -> str:
    return os.getenv("TEXT_LOCAL_MODEL_PATH", "").strip()


def get_text_local_context_size() -> int:
    return _get_positive_int_env("TEXT_LOCAL_CONTEXT_SIZE", 2048)


# ---------------------------------------------------------------------------
# TranscriptionService
# ---------------------------------------------------------------------------

def get_whisper_model() -> str:
    valid = {"tiny", "base", "small", "medium", "large"}
    value = os.getenv("WHISPER_MODEL", "small").strip()
    if value not in valid:
        logger.warning("WHISPER_MODEL inválido (%r), usando padrão 'small'", value)
        return "small"
    return value
