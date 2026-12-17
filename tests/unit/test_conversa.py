"""Testes unitários da rota POST /conversa."""

from __future__ import annotations

from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.main import app
from app.services.bedrock_client import BedrockAuthError


def test_conversa_valida_e_propagacao_bearer() -> None:
    text_svc = MagicMock()
    text_svc.interpret_with_prompt.return_value = "Brasília é a capital do Brasil."
    app.state.text_service = text_svc

    client = TestClient(app)
    resp = client.post(
        "/conversa",
        headers={"Authorization": "Bearer tok-xyz"},
        json={"pergunta": "Qual é a capital do Brasil?"},
    )
    assert resp.status_code == 200
    assert resp.json() == {"success": True, "resposta": "Brasília é a capital do Brasil."}
    text_svc.interpret_with_prompt.assert_called_once()
    kwargs = text_svc.interpret_with_prompt.call_args.kwargs
    assert kwargs["user_prompt"] == "Qual é a capital do Brasil?"
    assert kwargs["expect_json_object"] is False


def test_conversa_rejeita_pergunta_vazia_ou_acima_de_1000_chars() -> None:
    app.state.text_service = MagicMock()
    client = TestClient(app)

    assert client.post("/conversa", json={"pergunta": "   "}).status_code == 422
    assert client.post("/conversa", json={"pergunta": "a" * 1001}).status_code == 422
    assert client.post("/conversa", json={"pergunta": "a" * 1000}).status_code == 200


def test_conversa_retorna_401_quando_token_ausente() -> None:
    text_svc = MagicMock()
    text_svc.interpret_with_prompt.side_effect = BedrockAuthError(
        "Token de autenticação ausente.", status_code=401
    )
    app.state.text_service = text_svc

    client = TestClient(app)
    resp = client.post("/conversa", json={"pergunta": "Olá?"})
    assert resp.status_code == 401
    assert resp.json()["success"] is False
