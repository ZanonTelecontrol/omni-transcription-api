"""Testes unitários da autenticação por API token."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes import router as transcription_router
from app.routes.health import router as health_router
from app.utils.api_token import (
    ENV_TRANSCRIPTION_API_KEY,
    MSG_API_TOKEN_INVALID,
    ApiTokenDocsMiddleware,
    ensure_api_key_configured,
    extract_token_from_headers,
    get_required_api_key,
    register_api_token_exception_handler,
    token_matches,
)
from tests.conftest import API_KEY_HEADERS, TEST_API_KEY


@pytest.fixture(autouse=True)
def bedrock_devolve_transcricao_original():
    """A dupla validação padrão chama a Bedrock. Aqui ela devolve o texto do Whisper."""
    with patch(
        "app.routes.transcription.validate_transcription_with_bedrock",
        side_effect=lambda _client, text: text,
    ):
        yield


@pytest.fixture
def auth_app(mock_service: MagicMock) -> FastAPI:
    app = FastAPI(docs_url="/docs", redoc_url=None)
    register_api_token_exception_handler(app)
    app.add_middleware(ApiTokenDocsMiddleware)
    app.include_router(health_router)
    app.include_router(transcription_router)
    app.state.transcription_service = mock_service
    app.state.enabled_service_names = frozenset({"transcription"})
    return app


class TestGetRequiredApiKey:
    def test_absent_raises(self, monkeypatch):
        monkeypatch.delenv(ENV_TRANSCRIPTION_API_KEY, raising=False)
        with pytest.raises(RuntimeError, match="TRANSCRIPTION_API_KEY"):
            get_required_api_key()

    @pytest.mark.parametrize("blank", ["", "   ", "\t"])
    def test_blank_raises(self, monkeypatch, blank):
        monkeypatch.setenv(ENV_TRANSCRIPTION_API_KEY, blank)
        with pytest.raises(RuntimeError, match="TRANSCRIPTION_API_KEY"):
            get_required_api_key()

    def test_returns_stripped_value(self, monkeypatch):
        monkeypatch.setenv(ENV_TRANSCRIPTION_API_KEY, f"  {TEST_API_KEY}  ")
        assert get_required_api_key() == TEST_API_KEY

    def test_ensure_api_key_configured_ok(self, monkeypatch):
        monkeypatch.setenv(ENV_TRANSCRIPTION_API_KEY, TEST_API_KEY)
        assert ensure_api_key_configured() == TEST_API_KEY


class TestExtractAndCompare:
    def test_x_api_key_header(self):
        request = MagicMock()
        request.headers.get.side_effect = lambda name: {
            "x-api-key": "abc",
            "authorization": None,
        }.get(name)
        assert extract_token_from_headers(request) == "abc"

    def test_bearer_header(self):
        request = MagicMock()
        request.headers.get.side_effect = lambda name: {
            "x-api-key": None,
            "authorization": "Bearer xyz",
        }.get(name)
        assert extract_token_from_headers(request) == "xyz"

    def test_compare_digest_match_and_mismatch(self):
        assert token_matches("same", "same") is True
        assert token_matches("a", "b") is False
        assert token_matches(None, "b") is False


class TestProtectedRoutes:
    def test_health_without_token_ok(self, auth_app: FastAPI, monkeypatch):
        monkeypatch.setenv(ENV_TRANSCRIPTION_API_KEY, TEST_API_KEY)
        with TestClient(auth_app) as client:
            response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] in {"ok", "degradado"}

    def test_transcrever_without_token_401(self, auth_app: FastAPI, monkeypatch):
        monkeypatch.setenv(ENV_TRANSCRIPTION_API_KEY, TEST_API_KEY)
        with TestClient(auth_app) as client:
            response = client.post(
                "/transcreverAudio",
                files={"audio": ("a.wav", b"RIFF", "audio/wav")},
            )
        assert response.status_code == 401
        body = response.json()
        assert body == {"success": False, "erro": MSG_API_TOKEN_INVALID}

    def test_transcrever_invalid_token_401(self, auth_app: FastAPI, monkeypatch):
        monkeypatch.setenv(ENV_TRANSCRIPTION_API_KEY, TEST_API_KEY)
        with TestClient(auth_app) as client:
            response = client.post(
                "/transcreverAudio",
                headers={"X-API-Key": "wrong-key"},
                files={"audio": ("a.wav", b"RIFF", "audio/wav")},
            )
        assert response.status_code == 401
        assert response.json()["erro"] == MSG_API_TOKEN_INVALID

    def test_transcrever_x_api_key_ok(
        self, auth_app: FastAPI, mock_service: MagicMock, monkeypatch
    ):
        monkeypatch.setenv(ENV_TRANSCRIPTION_API_KEY, TEST_API_KEY)
        mock_service.transcribe.return_value = "ok"
        with TestClient(auth_app) as client:
            response = client.post(
                "/transcreverAudio",
                headers=API_KEY_HEADERS,
                files={"audio": ("a.wav", b"RIFF....WAVEfmt ", "audio/wav")},
            )
        assert response.status_code == 200
        assert response.json()["success"] is True

    def test_transcrever_bearer_ok(
        self, auth_app: FastAPI, mock_service: MagicMock, monkeypatch
    ):
        monkeypatch.setenv(ENV_TRANSCRIPTION_API_KEY, TEST_API_KEY)
        mock_service.transcribe.return_value = "ok"
        with TestClient(auth_app) as client:
            response = client.post(
                "/transcreverAudio",
                headers={"Authorization": f"Bearer {TEST_API_KEY}"},
                files={"audio": ("a.wav", b"RIFF....WAVEfmt ", "audio/wav")},
            )
        assert response.status_code == 200
        assert response.json()["texto"] == "ok"

    def test_docs_without_token_401(self, auth_app: FastAPI, monkeypatch):
        monkeypatch.setenv(ENV_TRANSCRIPTION_API_KEY, TEST_API_KEY)
        with TestClient(auth_app) as client:
            response = client.get("/docs")
        assert response.status_code == 401
        assert response.json()["erro"] == MSG_API_TOKEN_INVALID

    def test_docs_with_token_ok(self, auth_app: FastAPI, monkeypatch):
        monkeypatch.setenv(ENV_TRANSCRIPTION_API_KEY, TEST_API_KEY)
        with TestClient(auth_app) as client:
            response = client.get("/docs", headers=API_KEY_HEADERS)
        assert response.status_code == 200

    def test_openapi_without_token_401(self, auth_app: FastAPI, monkeypatch):
        monkeypatch.setenv(ENV_TRANSCRIPTION_API_KEY, TEST_API_KEY)
        with TestClient(auth_app) as client:
            response = client.get("/openapi.json")
        assert response.status_code == 401
