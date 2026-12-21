"""
Testes de integração para o endpoint POST /transcreverAudio.

Usa o fixture `app_client` (TestClient com mock do TranscriptionService) e
`mock_service` definidos em tests/conftest.py.
"""
import io
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.utils.config import get_uploads_dir
from app.utils.error_handlers import (
    MSG_FORMAT_INVALID,
    MSG_TOO_LARGE,
    MSG_DISK_FULL,
    MSG_SERVICE_UNAVAIL,
    MSG_INTERNAL_ERROR,
)

ENDPOINT = "/transcreverAudio"


@pytest.fixture(autouse=True)
def bedrock_devolve_transcricao_original():
    """A dupla validação padrão chama a Bedrock. Aqui ela devolve o texto do Whisper."""
    with patch(
        "app.routes.transcription.validate_transcription_with_bedrock",
        side_effect=lambda _client, text: text,
    ):
        yield

# ---------------------------------------------------------------------------
# 1. Happy path
# ---------------------------------------------------------------------------

def test_full_happy_path(app_client: TestClient, mock_service: MagicMock) -> None:
    """
    Enviar arquivo WAV válido com mock de transcribe retornando texto →
    espera HTTP 200 e corpo {"success": true, "texto": "Hello World"}.
    Requirements: 1.1, 2.3, 2.4
    """
    mock_service.transcribe.return_value = "Hello World"

    response = app_client.post(
        ENDPOINT,
        files={"audio": ("test.wav", b"RIFF....WAVEfmt ", "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["texto"] == "Hello World"


# ---------------------------------------------------------------------------
# 2. Extensão inválida → 415
# ---------------------------------------------------------------------------

def test_invalid_extension_end_to_end(app_client: TestClient) -> None:
    """
    Enviar arquivo com extensão .txt → espera HTTP 415 e mensagem
    MSG_FORMAT_INVALID.
    Requirements: 1.3, 1.4, 3.2
    """
    response = app_client.post(
        ENDPOINT,
        files={"audio": ("document.txt", b"some text content", "text/plain")},
    )

    assert response.status_code == 415
    body = response.json()
    assert body["success"] is False
    assert body["erro"] == MSG_FORMAT_INVALID


def test_oga_extension_not_format_415(
    app_client: TestClient, mock_service: MagicMock
) -> None:
    """
    Filename .oga não deve retornar 415 de formato (Telezap / WhatsApp).
    Mock do serviço evita depender de decode real.
    """
    mock_service.transcribe.return_value = "ola"

    response = app_client.post(
        ENDPOINT,
        files={"audio": ("whatsapp.oga", b"OggSfake", "audio/ogg")},
    )

    assert response.status_code != 415
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["texto"] == "ola"


# ---------------------------------------------------------------------------
# 3. Arquivo muito grande → 413
# ---------------------------------------------------------------------------

def test_oversized_file_end_to_end(app_client: TestClient) -> None:
    """
    Simular arquivo > 100 MB via mock de read_and_validate_size levantando
    ValueError → espera HTTP 413 e mensagem MSG_TOO_LARGE.
    Requirements: 1.5, 3.3
    """
    with patch(
        "app.routes.transcription.read_and_validate_size",
        side_effect=ValueError("Arquivo excede 100 MB."),
    ):
        response = app_client.post(
            ENDPOINT,
            files={"audio": ("big.wav", b"fake_wav_data", "audio/wav")},
        )

    assert response.status_code == 413
    body = response.json()
    assert body["success"] is False
    assert body["erro"] == MSG_TOO_LARGE


# ---------------------------------------------------------------------------
# 4. Campo `audio` ausente → 422
# ---------------------------------------------------------------------------

def test_missing_audio_field(app_client: TestClient) -> None:
    """
    Requisição POST sem o campo 'audio' → FastAPI retorna 422 automaticamente.
    Requirements: 3.1
    """
    response = app_client.post(ENDPOINT)

    assert response.status_code == 422


# ---------------------------------------------------------------------------
# 5. Modelo indisponível → 503
# ---------------------------------------------------------------------------

def test_model_unavailable(app_client: TestClient, mock_service: MagicMock) -> None:
    """
    Setar is_available = False no mock → espera HTTP 503 e mensagem
    MSG_SERVICE_UNAVAIL.
    Requirements: 3.6
    """
    mock_service.is_available = False

    response = app_client.post(
        ENDPOINT,
        files={"audio": ("test.wav", b"RIFF....WAVEfmt ", "audio/wav")},
    )

    assert response.status_code == 503
    body = response.json()
    assert body["success"] is False
    assert body["erro"] == MSG_SERVICE_UNAVAIL


# ---------------------------------------------------------------------------
# 6. Falha de escrita em disco → 507
# ---------------------------------------------------------------------------

def test_disk_write_failure(app_client: TestClient) -> None:
    """
    Mock save_temp_file levantando OSError → espera HTTP 507 e mensagem
    MSG_DISK_FULL.
    Requirements: 3.4
    """
    with patch(
        "app.routes.transcription.save_temp_file",
        side_effect=OSError("disk full"),
    ):
        response = app_client.post(
            ENDPOINT,
            files={"audio": ("test.wav", b"RIFF....WAVEfmt ", "audio/wav")},
        )

    assert response.status_code == 507
    body = response.json()
    assert body["success"] is False
    assert body["erro"] == MSG_DISK_FULL


# ---------------------------------------------------------------------------
# 7. Startup cria diretório uploads/
# ---------------------------------------------------------------------------

def test_startup_creates_uploads_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    _ensure_uploads_dir() deve criar o diretório uploads/ se ele não existir.
    Requirements: 4.3
    """
    from app.main import _ensure_uploads_dir

    # Redirecionar para um diretório temporário para não poluir o workspace
    target = tmp_path / "uploads"
    assert not target.exists()

    # Patch Path dentro de main para apontar para tmp_path
    with patch("app.main.Path") as mock_path_cls:
        mock_path_instance = MagicMock()
        mock_path_cls.return_value = mock_path_instance
        mock_path_instance.mkdir = MagicMock()

        _ensure_uploads_dir()

        mock_path_cls.assert_called_once_with(get_uploads_dir())
        mock_path_instance.mkdir.assert_called_once_with(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 8. logger.exception chamado em exceção inesperada
# ---------------------------------------------------------------------------

def test_error_logged_on_exception(
    app_client: TestClient, mock_service: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Quando transcribe lança uma Exception inesperada, o endpoint deve:
      - Retornar HTTP 500 com MSG_INTERNAL_ERROR
      - Ter chamado logger.exception (verificado via caplog)
    Requirements: 3.7, 3.8
    """
    mock_service.transcribe.side_effect = Exception("unexpected boom")

    with caplog.at_level(logging.ERROR, logger="app.routes.transcription"):
        response = app_client.post(
            ENDPOINT,
            files={"audio": ("test.wav", b"RIFF....WAVEfmt ", "audio/wav")},
        )

    assert response.status_code == 500
    body = response.json()
    assert body["success"] is False
    assert body["erro"] == MSG_INTERNAL_ERROR

    # Verificar que algum log de nível ERROR/CRITICAL foi emitido em app.routes.transcription
    assert any(
        record.levelno >= logging.ERROR and record.name == "app.routes.transcription"
        for record in caplog.records
    ), "Esperava um log de nível ERROR em app.routes.transcription ao ocorrer exceção inesperada"
