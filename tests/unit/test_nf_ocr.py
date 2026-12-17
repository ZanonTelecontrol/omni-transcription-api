"""Testes unitários das rotas e serviços de NF-OCR."""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app.routes.nf_ocr import router as nf_ocr_router


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (60, 60), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _make_client(*, ocr_service=None, document_analysis_service=None, text_service=None) -> TestClient:
    test_app = FastAPI()
    test_app.include_router(nf_ocr_router)
    test_app.state.ocr_service = ocr_service
    test_app.state.document_analysis_service = document_analysis_service
    test_app.state.text_service = text_service or MagicMock()
    return TestClient(test_app)


def test_verificar_nota_fiscal_image_match_true() -> None:
    ocr = MagicMock(is_available=True)
    ocr.extract_text.return_value = "DANFE DOCUMENTO AUXILIAR DA NOTA FISCAL ELETRONICA CHAVE 3525..."
    text_svc = MagicMock()
    text_svc.interpret_with_prompt.return_value = json.dumps({"match": True, "motivo": "Contém DANFE e chave NF-e"})

    client = _make_client(ocr_service=ocr, text_service=text_svc)
    resp = client.post(
        "/verificarNotaFiscal",
        files={"file": ("nf.png", _make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["match"] is True


def test_verificar_nota_fiscal_insufficient_text() -> None:
    ocr = MagicMock(is_available=True)
    ocr.extract_text.return_value = "abc"
    text_svc = MagicMock()

    client = _make_client(ocr_service=ocr, text_service=text_svc)
    resp = client.post(
        "/verificarNotaFiscal",
        files={"file": ("nf.png", _make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    assert resp.json()["match"] is False
    text_svc.interpret_with_prompt.assert_not_called()


def test_extrair_nota_fiscal_xml_file_and_form() -> None:
    chave_exemplo = "35250177941490034211550010000631411000000019"
    xml_str = f"<nfeProc><NFe><infNFe Id=\"NFe{chave_exemplo}\"><ide><nNF>63141</nNF></ide></infNFe></NFe></nfeProc>"
    expected_json = {
        "emitente": {"cnpj": "77941490034211", "razao_social": "LOJA TESTE"},
        "destinatario": {"cpf_cnpj": "80789927187", "nome": "JOAO"},
        "nota": {"numero": "63141", "serie": "1", "data_emissao": "21/01/2025", "chave_acesso": chave_exemplo, "valor_total": "100,00"},
        "produtos": [{"codigo": "123", "descricao": "LIQUIDIFICADOR", "voltagem": "127V"}],
    }
    text_svc = MagicMock()
    text_svc.interpret_with_prompt.return_value = json.dumps(expected_json)

    client = _make_client(text_service=text_svc)

    resp_file = client.post(
        "/extrairNotaFiscal",
        files={"file": ("nota.xml", xml_str.encode("utf-8"), "application/xml")},
    )
    assert resp_file.status_code == 200
    body = resp_file.json()
    assert body["success"] is True
    assert body["source"] == "xml"
    assert body["dados"]["nota"]["numero"] == "63141"
    assert body["dados"]["nota"]["chave_acesso"] == chave_exemplo

    resp_form = client.post("/extrairNotaFiscal", data={"xml": xml_str})
    assert resp_form.status_code == 200
    assert resp_form.json()["source"] == "xml"


def test_extrair_nota_fiscal_image_retries_empty_ocr() -> None:
    ocr = MagicMock(is_available=True)
    ocr.extract_text.side_effect = ["   ", "NOTA FISCAL ELETRONICA NUMERO 000063141 CNPJ 77941490034211"]
    text_svc = MagicMock()
    text_svc.interpret_with_prompt.return_value = json.dumps(
        {
            "emitente": {"cnpj": "77941490034211"},
            "destinatario": {},
            "nota": {"numero": "000063141", "chave_acesso": ""},
            "produtos": [],
        }
    )

    client = _make_client(ocr_service=ocr, text_service=text_svc)
    resp = client.post(
        "/extrairNotaFiscal",
        files={"file": ("nf.png", _make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    assert ocr.extract_text.call_count == 2
    assert resp.json()["source"] == "ocr"


def test_extrair_nota_fiscal_empty_ocr_returns_422() -> None:
    ocr = MagicMock(is_available=True)
    ocr.extract_text.return_value = ""
    client = _make_client(ocr_service=ocr, text_service=MagicMock())
    resp = client.post(
        "/extrairNotaFiscal",
        files={"file": ("nf.png", _make_png_bytes(), "image/png")},
    )
    assert resp.status_code == 422


def test_extrair_nota_fiscal_pdf_uses_document_analysis() -> None:
    doc_svc = MagicMock(is_available=True)
    doc_svc.analyze.return_value = {
        "document": {"text": "DANFE NF-E NUMERO 12345 VALOR TOTAL 250,00 EMITENTE LOJA"},
        "processing": {},
    }
    text_svc = MagicMock()
    text_svc.interpret_with_prompt.return_value = json.dumps(
        {"emitente": {}, "destinatario": {}, "nota": {"numero": "12345"}, "produtos": []}
    )

    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF"
    client = _make_client(document_analysis_service=doc_svc, text_service=text_svc)
    resp = client.post(
        "/extrairNotaFiscal",
        files={"file": ("nf.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    assert resp.json()["source"] == "ocr"
    doc_svc.analyze.assert_called_once()


def test_analisar_produtos_nf() -> None:
    text_svc = MagicMock()
    text_svc.interpret_with_prompt.return_value = json.dumps(
        [{"referencia": "LIQ-1000", "confianca": "alta", "motivo": "Modelo e voltagem conferem"}]
    )

    client = _make_client(text_service=text_svc)
    resp = client.post(
        "/analisarProdutosNf",
        json={
            "produto": {"codigo": "999", "descricao": "LIQUIDIF LIQ-1000 127V", "voltagem": "127V"},
            "catalogo": [
                {"referencia": "LIQ-1000", "descricao": "LIQUIDIFICADOR LIQ-1000", "voltagem": "127V", "marca": "WAP", "familia": "ELETRO"}
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert len(body["matches"]) == 1
    assert body["matches"][0]["referencia"] == "LIQ-1000"


def test_analisar_produtos_nf_empty_catalog() -> None:
    text_svc = MagicMock()
    client = _make_client(text_service=text_svc)
    resp = client.post(
        "/analisarProdutosNf",
        json={"produto": {"descricao": "TESTE"}, "catalogo": []},
    )
    assert resp.status_code == 200
    assert resp.json() == {"success": True, "matches": []}
    text_svc.interpret_with_prompt.assert_not_called()
