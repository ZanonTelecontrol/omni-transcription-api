"""Fallback da transcrição quando a dupla validação da Bedrock não autentica."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.bedrock_client import BedrockApiError, BedrockAuthError
from app.utils.api_token import MSG_API_TOKEN_INVALID
from tests.conftest import API_KEY_HEADERS, TEST_API_KEY

ENDPOINT = "/transcreverAudio"
TEXTO_WHISPER = "Aúdio de teste."
AUDIO = {"audio": ("audio.ogg", b"OggSfake", "audio/ogg")}


@pytest.fixture
def transcription_mock():
    service = MagicMock(is_available=True)
    service.transcribe.return_value = TEXTO_WHISPER
    previous = getattr(app.state, "transcription_service", None)
    app.state.transcription_service = service
    yield service
    app.state.transcription_service = previous


@pytest.fixture
def client():
    # Sem o gerenciador de contexto, o startup não substitui o serviço simulado.
    return TestClient(app)


def test_x_api_key_sem_token_bedrock_devolve_texto_do_whisper(transcription_mock, client):
    response = client.post(ENDPOINT, headers=API_KEY_HEADERS, files=AUDIO)

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["texto"] == TEXTO_WHISPER
    assert body["dupla_validacao"] is False
    assert "transcricao_original" not in body
    assert {"cpf", "cnpj", "rg"} <= body.keys()


@pytest.mark.parametrize("status_code", [401, 403])
def test_bearer_recusado_pela_bedrock_devolve_texto_do_whisper(
    transcription_mock, client, status_code
):
    erro = BedrockAuthError(
        "Token ausente, inválido ou expirado na Bedrock API.",
        status_code=status_code,
        error_code="bedrock_authentication",
    )
    with patch(
        "app.routes.transcription.validate_transcription_with_bedrock",
        side_effect=erro,
    ):
        response = client.post(
            ENDPOINT,
            headers={"Authorization": f"Bearer {TEST_API_KEY}"},
            files=AUDIO,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["texto"] == TEXTO_WHISPER
    assert body["dupla_validacao"] is False
    assert "transcricao_original" not in body


def test_validacao_bedrock_bem_sucedida_mantem_texto_revisado(transcription_mock, client):
    with patch(
        "app.routes.transcription.validate_transcription_with_bedrock",
        return_value="Áudio de teste.",
    ):
        response = client.post(
            ENDPOINT,
            headers={"Authorization": f"Bearer {TEST_API_KEY}"},
            files=AUDIO,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["texto"] == "Áudio de teste."
    assert body["dupla_validacao"] is True
    assert body["transcricao_original"] == TEXTO_WHISPER


def test_ia_false_nao_chama_bedrock(transcription_mock, client):
    with patch(
        "app.routes.transcription.validate_transcription_with_bedrock",
    ) as validacao:
        response = client.post(
            ENDPOINT,
            headers=API_KEY_HEADERS,
            data={"IA": "false"},
            files=AUDIO,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["texto"] == TEXTO_WHISPER
    assert body["dupla_validacao"] is False
    validacao.assert_not_called()


def test_chave_da_api_ausente_continua_401(transcription_mock, client):
    response = client.post(ENDPOINT, files=AUDIO)

    assert response.status_code == 401
    assert response.json() == {"success": False, "erro": MSG_API_TOKEN_INVALID}
    transcription_mock.transcribe.assert_not_called()


def test_chave_da_api_invalida_continua_401(transcription_mock, client):
    response = client.post(
        ENDPOINT,
        headers={"X-API-Key": "chave-invalida"},
        files=AUDIO,
    )

    assert response.status_code == 401
    assert response.json() == {"success": False, "erro": MSG_API_TOKEN_INVALID}
    transcription_mock.transcribe.assert_not_called()


def test_indisponibilidade_da_bedrock_continua_503(transcription_mock, client):
    with patch(
        "app.routes.transcription.validate_transcription_with_bedrock",
        side_effect=BedrockApiError("Bedrock API indisponível."),
    ):
        response = client.post(ENDPOINT, headers=API_KEY_HEADERS, files=AUDIO)

    assert response.status_code == 503
