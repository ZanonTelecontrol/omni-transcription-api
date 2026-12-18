"""Testes do TextService exclusivamente com Bedrock API."""

from unittest.mock import MagicMock
import pytest

from app.services.bedrock_client import BedrockAuthError
from app.services.text_service import TextService


def test_text_service_uses_bedrock_client() -> None:
    mock_client = MagicMock()
    mock_client.process_ai.return_value = {"origem": "bedrock"}
    service = TextService(bedrock_client=mock_client)

    assert service.is_available is True
    assert service.interpret("texto", max_tokens=100) == '{"origem": "bedrock"}'
    mock_client.process_ai.assert_called_once()


def test_text_service_propagates_auth_error() -> None:
    mock_client = MagicMock()
    mock_client.process_ai.side_effect = BedrockAuthError("Sem token", status_code=401)
    service = TextService(bedrock_client=mock_client)

    with pytest.raises(BedrockAuthError):
        service.interpret("texto")
