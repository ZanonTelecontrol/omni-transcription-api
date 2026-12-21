"""Testes unitários de hardening (headers, isolamento de token, limite XML e fechamento HTTP)."""

from __future__ import annotations

from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.main import app
from app.services.bedrock_client import BedrockClient, get_current_bedrock_token


def test_security_headers_are_set() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "no-referrer"


def test_middleware_does_not_leak_transcription_api_key_to_bedrock(monkeypatch) -> None:
    monkeypatch.setenv("TRANSCRIPTION_API_KEY", "internal-secret-key")
    captured: list[str | None] = []

    text_svc = MagicMock()
    text_svc.interpret_with_prompt.side_effect = lambda **_: (
        captured.append(get_current_bedrock_token()) or "Resposta segura"
    )
    app.state.text_service = text_svc
    client = TestClient(app)

    client.post(
        "/conversa",
        headers={"Authorization": "Bearer internal-secret-key"},
        json={"pergunta": "Olá"},
    )
    assert captured == [None]

    client.post(
        "/conversa",
        headers={
            "Authorization": "Bearer internal-secret-key",
            "X-Bedrock-Token": "bedrock-tok-123",
        },
        json={"pergunta": "Olá"},
    )
    assert captured == [None, "bedrock-tok-123"]


def test_extrair_nota_fiscal_rejects_oversized_xml() -> None:
    app.state.text_service = MagicMock()
    client = TestClient(app)
    huge_xml = "<NFe>" + ("a" * 512_001) + "</NFe>"
    resp = client.post("/extrairNotaFiscal", data={"xml": huge_xml})
    assert resp.status_code == 413


def test_bedrock_client_close_closes_http_client() -> None:
    http_mock = MagicMock()
    client = BedrockClient(base_url="https://apia.telecontrol.com.br/api/v1", http_client=http_mock)
    client.close()
    http_mock.close.assert_called_once()
