"""Testes unitários do BedrockClient e da rota POST /login + propagação Bearer."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import httpx
import pytest

from app.main import app
from app.services.bedrock_client import (
    BedrockAuthError,
    BedrockClient,
    BedrockRateLimitError,
    reset_current_bedrock_token,
    set_current_bedrock_token,
)


def test_bedrock_client_login_and_process_ai_with_context_token() -> None:
    calls: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, request.headers.get("Authorization")))
        if request.url.path == "/api/v1/login":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "code": 200,
                    "message": "Autenticação realizada com sucesso",
                    "data": {"token": "tok-123", "expires_at": "2026-12-17T15:00:00+00:00"},
                },
            )
        if request.url.path == "/api/v1/ai/process":
            body = json.loads(request.content.decode("utf-8"))
            assert body["json"] == "t"
            return httpx.Response(200, json={"status": "success", "code": 200, "data": {"output": {"ok": True}}})
        return httpx.Response(404)

    client = BedrockClient(
        base_url="https://apia.telecontrol.com.br/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    login_payload = client.login("ak", "sk")
    assert login_payload["data"]["token"] == "tok-123"

    # Sem token no contexto, deve falhar com 401
    with pytest.raises(BedrockAuthError) as exc_info:
        client.process_ai(prompt="Teste sem token")
    assert exc_info.value.status_code == 401

    # Com token no contexto, envia Bearer token
    reset = set_current_bedrock_token("tok-123")
    try:
        assert client.process_ai(prompt="Teste com token") == {"ok": True}
    finally:
        reset_current_bedrock_token(reset)

    assert calls == [
        ("/api/v1/login", None),
        ("/api/v1/ai/process", "Bearer tok-123"),
    ]


def test_bedrock_client_maps_429_and_403() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"status": "error", "message": "Rate limit"})

    client = BedrockClient(
        base_url="https://apia.telecontrol.com.br/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(BedrockRateLimitError):
        client.process_ai(prompt="Teste", auth_token="tok-123")

    def forbidden_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"status": "error", "message": "Forbidden"})

    client_403 = BedrockClient(
        base_url="https://apia.telecontrol.com.br/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(forbidden_handler)),
    )
    with pytest.raises(BedrockAuthError) as exc_403:
        client_403.process_ai(prompt="Teste", auth_token="tok-123")
    assert exc_403.value.status_code == 403


def test_login_route_and_bearer_middleware() -> None:
    mock_bedrock = MagicMock()
    mock_bedrock.login.return_value = {
        "status": "success",
        "code": 200,
        "data": {"token": "tok-route"},
    }
    mock_text_service = MagicMock()
    mock_text_service._bedrock_client = mock_bedrock
    app.state.text_service = mock_text_service

    client = TestClient(app)

    # POST /login aceita form-urlencoded e JSON
    resp_form = client.post("/login", data={"access_key": "ak", "secret_key": "sk"})
    assert resp_form.status_code == 200
    assert resp_form.json()["data"]["token"] == "tok-route"

    resp_json = client.post("/login", json={"access_key": "ak", "secret_key": "sk"})
    assert resp_json.status_code == 200

    # Validação de campos obrigatórios
    resp_missing = client.post("/login", json={"access_key": "ak"})
    assert resp_missing.status_code == 422
