"""Testes unitários da rota POST /extrairTextoImagem."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.utils.error_handlers import MSG_IMAGE_ERROR

VALID_JPEG = b"\xFF\xD8\xFF" + b"\x00" * 100
ENDPOINT = "/extrairTextoImagem"
_UPLOAD_HANDLER = "app.utils.upload_handler"


@pytest.fixture
def mock_safety_service() -> MagicMock:
    service = MagicMock()
    service.is_available = True
    service.classify.return_value = ("sfw", 0.1)
    return service


@pytest.fixture
def mock_ocr_service() -> MagicMock:
    service = MagicMock()
    service.extract_text.return_value = ""
    return service


@pytest.fixture
def analysis_client(mock_safety_service: MagicMock, mock_ocr_service: MagicMock) -> TestClient:
    from app.routes.analysis import router

    app = FastAPI()
    app.include_router(router)
    app.state.safety_service = mock_safety_service
    app.state.ocr_service = mock_ocr_service
    with TestClient(app) as client:
        yield client


def _post(client: TestClient):
    return client.post(
        ENDPOINT,
        data={"IA": "false"},
        files={"image": ("photo.jpg", VALID_JPEG, "image/jpeg")},
    )


def _temporary_file_mocks():
    return (
        patch(f"{_UPLOAD_HANDLER}.save_temp_file", return_value=MagicMock()),
        patch(f"{_UPLOAD_HANDLER}.remove_temp_file"),
    )


def test_success_with_document_returns_tipo_documento(analysis_client: TestClient, mock_ocr_service: MagicMock) -> None:
    mock_ocr_service.extract_text.return_value = "CPF: 123.456.789-09"
    save, remove = _temporary_file_mocks()
    with patch("app.routes.analysis.extract_documents", return_value={"cpf": ["12345678909"], "cnpj": [], "rg": []}) as extract, save, remove:
        response = _post(analysis_client)

    assert response.status_code == 200
    assert response.json() == {
        "success": True, "sensivel": False, "tipo": "documento",
        "texto": "CPF: 123.456.789-09", "cpf": ["12345678909"],
        "cnpj": [], "rg": [], "cartao": [], "dupla_validacao": False,
    }
    extract.assert_called_once_with("CPF: 123.456.789-09")


def test_success_with_common_image_returns_tipo_imagem(analysis_client: TestClient, mock_ocr_service: MagicMock) -> None:
    mock_ocr_service.extract_text.return_value = "abc"
    save, remove = _temporary_file_mocks()
    with patch("app.routes.analysis.extract_documents", return_value={"cpf": [], "cnpj": [], "rg": []}), save, remove:
        response = _post(analysis_client)

    assert response.status_code == 200
    assert response.json()["tipo"] == "imagem"
    assert response.json()["texto"] == "abc"


def test_empty_ocr_text_returns_tipo_imagem_and_empty_lists(analysis_client: TestClient, mock_ocr_service: MagicMock) -> None:
    save, remove = _temporary_file_mocks()
    with patch("app.routes.analysis.extract_documents", return_value={"cpf": [], "cnpj": [], "rg": []}) as extract, save, remove:
        response = _post(analysis_client)

    assert response.status_code == 200
    assert response.json()["tipo"] == "imagem"
    assert response.json()["texto"] == ""
    assert response.json()["cpf"] == []
    extract.assert_called_once_with("")


def test_save_temp_file_oserror_returns_507(analysis_client: TestClient) -> None:
    with patch(f"{_UPLOAD_HANDLER}.save_temp_file", side_effect=OSError("No space left on device")):
        response = _post(analysis_client)

    assert response.status_code == 507
    assert response.json() == {"success": False, "sensivel": False, "error": MSG_IMAGE_ERROR}


def test_ocr_exception_returns_500(analysis_client: TestClient, mock_ocr_service: MagicMock) -> None:
    mock_ocr_service.extract_text.side_effect = RuntimeError("Falha no OCR.")
    save, remove = _temporary_file_mocks()
    with save, remove:
        response = _post(analysis_client)

    assert response.status_code == 500
    assert response.json() == {"success": False, "sensivel": False, "error": MSG_IMAGE_ERROR}


def test_extract_documents_exception_returns_500(analysis_client: TestClient, mock_ocr_service: MagicMock) -> None:
    mock_ocr_service.extract_text.return_value = "algum texto"
    save, remove = _temporary_file_mocks()
    with patch("app.routes.analysis.extract_documents", side_effect=RuntimeError("Falha na extração.")), save, remove:
        response = _post(analysis_client)

    assert response.status_code == 500
    body = response.json()
    assert body == {"success": False, "sensivel": False, "error": MSG_IMAGE_ERROR}
    assert not {"tipo", "texto", "cpf", "cnpj", "rg"}.intersection(body)
