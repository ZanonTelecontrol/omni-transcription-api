"""Cliente HTTP para a Bedrock API (https://apia.telecontrol.com.br/api/v1)."""

from __future__ import annotations

from contextvars import ContextVar, Token
import logging
import mimetypes
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_MAX_SYSTEM_CHARS = 4000
_bedrock_token_var: ContextVar[str | None] = ContextVar("bedrock_token", default=None)


def set_current_bedrock_token(token: str | None) -> Token[str | None]:
    """Define o Bearer token da requisição atual no contexto."""
    return _bedrock_token_var.set(token)


def reset_current_bedrock_token(reset_token: Token[str | None]) -> None:
    """Restaura o contexto do Bearer token ao fim da requisição."""
    _bedrock_token_var.reset(reset_token)


def get_current_bedrock_token() -> str | None:
    """Obtém o Bearer token da requisição atual, se presente."""
    return _bedrock_token_var.get()


class BedrockApiError(RuntimeError):
    """Erro base na comunicação com a Bedrock API."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 503,
        error_code: str = "bedrock_unavailable",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class BedrockTimeoutError(BedrockApiError):
    """Timeout ao aguardar resposta da Bedrock API."""


class BedrockConnectionError(BedrockApiError):
    """Falha de rede/conexão com a Bedrock API."""


class BedrockRateLimitError(BedrockApiError):
    """Limite de requisições (429) atingido na Bedrock API."""


class BedrockAuthError(BedrockApiError):
    """Token ausente, inválido, expirado ou credenciais inválidas (401/403)."""


class BedrockValidationError(BedrockApiError):
    """Parâmetros recusados pela Bedrock API (422)."""


class BedrockClient:
    """Cliente HTTP para autenticação `/login` e chamadas `/ai/process` na Bedrock API."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str | None = None,
        timeout_seconds: float = 120.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model.strip() if model and model.strip() else None
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client or httpx.Client(timeout=timeout_seconds)

    def close(self) -> None:
        """Fecha o cliente HTTP subjacente."""
        self._http_client.close()

    def login(self, access_key: str, secret_key: str) -> dict[str, Any]:
        """Autentica em `POST /login` e retorna o payload com o Bearer token (válido por 1h)."""
        url = f"{self._base_url}/login"
        try:
            response = self._http_client.post(
                url,
                headers={"Accept": "application/json"},
                data={
                    "access_key": access_key,
                    "secret_key": secret_key,
                },
                timeout=self._timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise BedrockTimeoutError(
                "Timeout ao autenticar na Bedrock API.",
                error_code="bedrock_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise BedrockConnectionError(
                f"Falha de conexão ao autenticar na Bedrock API: {exc}",
                error_code="bedrock_connection",
            ) from exc

        self._raise_for_status(response)
        payload = response.json()
        token = ((payload.get("data") or {}).get("token") or "").strip()
        if not token:
            raise BedrockApiError(
                "Resposta de login Bedrock sem token.",
                error_code="bedrock_login_invalid",
            )
        return payload

    def process_ai(
        self,
        *,
        prompt: str,
        system: str | None = None,
        text: str | None = None,
        expect_json: bool = True,
        max_tokens: int | None = None,
        temperature: float | None = 0.1,
        model: str | None = None,
        timeout_seconds: float | None = None,
        auth_token: str | None = None,
        file_path: str | Path | None = None,
        file_bytes: bytes | None = None,
        file_name: str | None = None,
        ocr: bool | None = None,
    ) -> Any:
        """Envia requisição para `POST /ai/process` (JSON ou multipart com arquivo)."""
        token = (auth_token or get_current_bedrock_token() or "").strip()
        if not token:
            raise BedrockAuthError(
                "Token de autenticação ausente. Faça login em POST /login e envie Authorization: Bearer <token>.",
                status_code=401,
                error_code="bedrock_authentication",
            )

        body: dict[str, Any] = {
            "prompt": prompt,
            "json": "t" if expect_json else "f",
        }
        if system:
            if len(system) <= _MAX_SYSTEM_CHARS:
                body["system"] = system
            else:
                body["prompt"] = f"{system}\n\n{prompt}"
        if text is not None:
            body["text"] = text
        if max_tokens is not None:
            body["maxTokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        if ocr is not None:
            body["ocr"] = "t" if ocr else "f"
        selected_model = model or self._model
        if selected_model:
            body["model"] = selected_model

        return self._send_multipart_or_json(
            "/ai/process",
            body=body,
            token=token,
            file_path=file_path,
            file_bytes=file_bytes,
            file_name=file_name,
            timeout_seconds=timeout_seconds,
        )

    def extract_ocr(
        self,
        *,
        file_path: str | Path | None = None,
        file_bytes: bytes | None = None,
        file_name: str | None = None,
        ocr_format: str = "minimal",
        timeout_seconds: float | None = None,
        auth_token: str | None = None,
    ) -> dict[str, Any]:
        """Envia imagem ou PDF para `POST /ocr/extract` na Bedrock API."""
        token = (auth_token or get_current_bedrock_token() or "").strip()
        if not token:
            raise BedrockAuthError(
                "Token de autenticação ausente. Faça login em POST /login e envie Authorization: Bearer <token>.",
                status_code=401,
                error_code="bedrock_authentication",
            )
        data = self._send_multipart_or_json(
            "/ocr/extract",
            body={"format": ocr_format, "json": "t"},
            token=token,
            file_path=file_path,
            file_bytes=file_bytes,
            file_name=file_name,
            timeout_seconds=timeout_seconds,
            extract_output=False,
        )
        if not isinstance(data, dict):
            raise BedrockApiError(
                "Resposta de OCR da Bedrock API inválida.",
                error_code="bedrock_invalid_response",
            )
        return data

    def _send_multipart_or_json(
        self,
        path: str,
        *,
        body: dict[str, Any],
        token: str,
        file_path: str | Path | None = None,
        file_bytes: bytes | None = None,
        file_name: str | None = None,
        timeout_seconds: float | None = None,
        extract_output: bool = True,
    ) -> Any:
        url = f"{self._base_url}{path}"
        timeout = timeout_seconds if timeout_seconds is not None else self._timeout_seconds
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }

        try:
            if file_path is not None or file_bytes is not None:
                raw_bytes, resolved_name, mime = self._resolve_upload(file_path, file_bytes, file_name)
                form_data = {k: str(v) for k, v in body.items()}
                response = self._http_client.post(
                    url,
                    headers=headers,
                    data=form_data,
                    files={"file": (resolved_name, raw_bytes, mime)},
                    timeout=timeout,
                )
            else:
                response = self._http_client.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=timeout,
                )
        except httpx.TimeoutException as exc:
            raise BedrockTimeoutError(
                "Bedrock API excedeu o tempo limite.",
                error_code="bedrock_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise BedrockConnectionError(
                f"Falha de conexão com a Bedrock API: {exc}",
                error_code="bedrock_connection",
            ) from exc

        self._raise_for_status(response)
        payload = response.json()
        data = payload.get("data")
        if not extract_output:
            return data
        if not isinstance(data, dict) or "output" not in data:
            raise BedrockApiError(
                "Resposta da Bedrock API sem campo data.output.",
                error_code="bedrock_invalid_response",
            )
        return data["output"]

    @staticmethod
    def _resolve_upload(
        file_path: str | Path | None,
        file_bytes: bytes | None,
        file_name: str | None,
    ) -> tuple[bytes, str, str]:
        if file_bytes is not None:
            resolved_name = file_name or "arquivo.jpg"
            raw_bytes = file_bytes
        else:
            path = Path(file_path)  # type: ignore[arg-type]
            resolved_name = file_name or path.name
            raw_bytes = path.read_bytes()

        mime, _ = mimetypes.guess_type(resolved_name)
        return raw_bytes, resolved_name, mime or "application/octet-stream"

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        status = response.status_code
        if status < 400:
            return

        detail = ""
        try:
            payload = response.json()
            detail = str(payload.get("message") or "")
        except Exception:
            detail = response.text[:200]

        if status in {401, 403}:
            raise BedrockAuthError(
                detail or "Token ausente, inválido ou expirado na Bedrock API.",
                status_code=status,
                error_code="bedrock_authentication",
            )
        if status == 422:
            raise BedrockValidationError(
                detail or "Parâmetros inválidos na Bedrock API.",
                status_code=422,
                error_code="bedrock_validation_error",
            )
        if status == 429:
            raise BedrockRateLimitError(
                detail or "Limite de requisições atingido na Bedrock API.",
                status_code=429,
                error_code="bedrock_rate_limit",
            )
        raise BedrockApiError(
            detail or f"Erro na Bedrock API (HTTP {status}).",
            status_code=status,
            error_code="bedrock_unavailable",
        )
