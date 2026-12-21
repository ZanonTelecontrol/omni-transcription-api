"""Testes unitários da dupla validação com Bedrock (parâmetro IA=true/false)."""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import httpx
from PIL import Image

from app.main import app
from app.services.bedrock_client import BedrockClient
from app.services.safety_service import CATEGORY_SFW
from app.utils.api_token import require_api_token


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_bedrock_client_process_ai_with_file_bytes() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["content_type"] = request.headers.get("Content-Type", "")
        captured["auth"] = request.headers.get("Authorization")
        return httpx.Response(200, json={"status": "success", "code": 200, "data": {"output": {"texto": "ok"}}})

    client = BedrockClient(
        base_url="https://apia.telecontrol.com.br/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    out = client.process_ai(
        prompt="Validar",
        file_bytes=_png_bytes(),
        file_name="teste.png",
        ocr=True,
        auth_token="tok-file",
    )
    assert out == {"texto": "ok"}
    assert "multipart/form-data" in str(captured["content_type"])
    assert captured["auth"] == "Bearer tok-file"


def test_transcrever_audio_dupla_validacao_true_e_false() -> None:
    transcription_svc = MagicMock(is_available=True)
    transcription_svc.transcribe.return_value = "meu cep é zero um e cpf 12345678900"
    bedrock_mock = MagicMock()
    bedrock_mock.process_ai.return_value = {"texto_corrigido": "Meu CPF é 123.456.789-00."}
    text_svc = MagicMock(_bedrock_client=bedrock_mock)

    app.state.transcription_service = transcription_svc
    app.state.text_service = text_svc
    app.dependency_overrides[require_api_token] = lambda: None
    client = TestClient(app)

    try:
        resp_ia = client.post(
            "/transcreverAudio",
            headers={"Authorization": "Bearer tok"},
            files={"audio": ("audio.mp3", b"ID3fake", "audio/mpeg")},
        )
        assert resp_ia.status_code == 200
        body = resp_ia.json()
        assert body["dupla_validacao"] is True
        assert body["texto"] == "Meu CPF é 123.456.789-00."
        assert body["transcricao_original"] == "meu cep é zero um e cpf 12345678900"

        bedrock_mock.process_ai.reset_mock()
        resp_local = client.post(
            "/transcreverAudio",
            data={"IA": "false"},
            files={"audio": ("audio.mp3", b"ID3fake", "audio/mpeg")},
        )
        assert resp_local.status_code == 200
        assert resp_local.json()["dupla_validacao"] is False
        assert resp_local.json()["texto"] == "meu cep é zero um e cpf 12345678900"
        bedrock_mock.process_ai.assert_not_called()
    finally:
        app.dependency_overrides.pop(require_api_token, None)


def test_rotas_imagem_dupla_validacao_true_e_false() -> None:
    safety_svc = MagicMock(is_available=True)
    safety_svc.classify.return_value = (CATEGORY_SFW, 0.01)

    vision_svc = MagicMock(is_available=True)
    vision_svc.describe.return_value = '{"produto": "geladeira"}'

    classification_svc = MagicMock(is_available=True)
    classification_svc.classify.return_value = {"credit card": {"presente": False, "score": 0.1}}

    ocr_svc = MagicMock(is_available=True)
    ocr_svc.extract_text.return_value = "CPF 12345678900"

    bedrock_mock = MagicMock()
    text_svc = MagicMock(_bedrock_client=bedrock_mock)

    app.state.safety_service = safety_svc
    app.state.vision_service = vision_svc
    app.state.classification_service = classification_svc
    app.state.ocr_service = ocr_svc
    app.state.text_service = text_svc
    client = TestClient(app)

    # /descreverImagem chama VisionService (Bedrock direto, 1 chamada)
    r_vis = client.post(
        "/descreverImagem",
        headers={"Authorization": "Bearer tok"},
        data={"usar_safety": "false"},
        files={"image": ("img.png", _png_bytes(), "image/png")},
    )
    assert r_vis.status_code == 200
    assert r_vis.json()["resultado"] == {"produto": "geladeira"}
    assert "dupla_validacao" not in r_vis.json()

    # /classificarImagem IA=true
    bedrock_mock.process_ai.return_value = {"credit card": {"presente": True, "score": 0.92}}
    r_cls = client.post(
        "/classificarImagem",
        headers={"Authorization": "Bearer tok"},
        data={"tasks": '["credit card"]', "usar_safety": "false"},
        files={"image": ("img.png", _png_bytes(), "image/png")},
    )
    assert r_cls.status_code == 200
    assert r_cls.json()["dupla_validacao"] is True
    assert r_cls.json()["resultado"]["credit card"]["presente"] is True

    # /verificarSeguranca IA=true
    bedrock_mock.process_ai.return_value = {"sensivel": False, "categoria": "sfw", "score": 0.02}
    r_saf = client.post(
        "/verificarSeguranca",
        headers={"Authorization": "Bearer tok"},
        files={"image": ("img.png", _png_bytes(), "image/png")},
    )
    assert r_saf.status_code == 200
    assert r_saf.json()["dupla_validacao"] is True
    assert r_saf.json()["sensivel"] is False

    # /extrairTextoImagem IA=true
    bedrock_mock.process_ai.return_value = {"texto": "CPF 123.456.789-00"}
    r_ocr = client.post(
        "/extrairTextoImagem",
        headers={"Authorization": "Bearer tok"},
        data={"usar_safety": "false"},
        files={"image": ("img.png", _png_bytes(), "image/png")},
    )
    assert r_ocr.status_code == 200
    assert r_ocr.json()["dupla_validacao"] is True
    assert r_ocr.json()["texto"] == "CPF 123.456.789-00"

    # /extrairTextoImagem IA=false
    bedrock_mock.process_ai.reset_mock()
    r_ocr_local = client.post(
        "/extrairTextoImagem",
        data={"usar_safety": "false", "IA": "false"},
        files={"image": ("img.png", _png_bytes(), "image/png")},
    )
    assert r_ocr_local.status_code == 200
    assert r_ocr_local.json()["dupla_validacao"] is False
    bedrock_mock.process_ai.assert_not_called()
