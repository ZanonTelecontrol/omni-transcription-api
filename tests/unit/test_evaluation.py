"""Testes da rota /corrigirAvaliacao sem chamadas reais à Bedrock API."""

from __future__ import annotations

import io
import zipfile
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes.evaluation import router
from app.services.bedrock_client import (
    BedrockRateLimitError,
    BedrockTimeoutError,
    BedrockValidationError,
)
from app.services.evaluation_service import EvaluationService


def _bedrock_client(content: str | None = None, side_effect=None) -> MagicMock:
    client = MagicMock()
    client.process_ai.side_effect = side_effect
    if side_effect is None:
        client.process_ai.return_value = content
    return client


def _docx_with_text(text: str = "Questão 1: Qual é a capital do Brasil?") -> bytes:
    document_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body>
</w:document>'''
    content_types = '''<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>'''
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("word/document.xml", document_xml)
    return output.getvalue()


def _pdf() -> bytes:
    return b"%PDF-1.7\nconteudo\n%%EOF"


def _client_with_response(content: str | None = None, side_effect=None) -> tuple[TestClient, MagicMock, MagicMock]:
    app = FastAPI()
    app.include_router(router)
    bedrock_client = _bedrock_client(content, side_effect)
    document_service = MagicMock()
    document_service.analyze.return_value = {
        "document": {
            "pages": 1,
            "text": "Questão 1: Qual é a capital do Brasil?",
            "blocks": [],
            "tables": [],
            "markdown": "",
        }
    }
    app.state.evaluation_service = EvaluationService(bedrock_client=bedrock_client)
    app.state.document_analysis_service = document_service
    return TestClient(app), bedrock_client, document_service


def _question_files() -> dict:
    return {
        "file": ("questoes.docx", _docx_with_text(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        "gabarito": ("gabarito.pdf", _pdf(), "application/pdf"),
    }


def test_essay_complete_preserves_original_and_returns_relevant_corrections() -> None:
    client, bedrock, _ = _client_with_response(
        '{"tipo":"redacao","nota":8.24,"texto_original":"alterado","texto_corrigido":"Os alunos estudam.","avaliacao":{"pontos_positivos":["Boa ideia."],"pontos_a_melhorar":["Concordância."]},"correcoes":[{"trecho_original":"Os aluno","trecho_corrigido":"Os alunos","tipo":"concordancia"}]}'
    )

    response = client.post("/corrigirAvaliacao", json={"texto": "Os aluno estudam."})

    assert response.status_code == 200
    assert response.json()["texto_original"] == "Os aluno estudam."
    assert response.json()["nota"] == 8.2
    assert bedrock.process_ai.call_args.kwargs["max_tokens"] == 2048


def test_question_accepts_questions_file_and_pdf_answer_key() -> None:
    client, bedrock, document_service = _client_with_response(
        '{"tipo":"questoes","questoes":[{"numero":1,"enunciado":"Qual é a capital do Brasil?","gabarito":"Brasília","nota":10.0,"correta":true,"avaliacao":"Correta.","erros":[]}]}'
    )

    response = client.post(
        "/corrigirAvaliacao",
        data={"questao": "true", "apenas_nota": "false"},
        files=_question_files(),
    )

    assert response.status_code == 200
    assert response.json()["tipo"] == "questoes"
    assert response.json()["questoes"][0]["numero"] == 1
    assert document_service.analyze.call_count == 1
    assert "documento_gabarito" in bedrock.process_ai.call_args.kwargs["prompt"]


def test_only_note_returns_correctness_and_total_score() -> None:
    client, bedrock, _ = _client_with_response(
        '{"tipo":"questoes","questoes":[{"numero":1,"correta":true},{"numero":2,"correta":false}]}'
    )

    response = client.post(
        "/corrigirAvaliacao",
        data={"questao": "true", "apenas_nota": "true"},
        files=_question_files(),
    )

    assert response.status_code == 200
    assert response.json() == {
        "tipo": "questoes",
        "questoes": [{"numero": 1, "correta": True}, {"numero": 2, "correta": False}],
        "acertos": 1,
        "nota": 1,
    }
    assert bedrock.process_ai.call_args.kwargs["max_tokens"] == 1024


def test_gabarito_is_optional_but_must_be_pdf_when_sent() -> None:
    client, bedrock, _ = _client_with_response('{"tipo":"questoes","questoes":[{"numero":1,"correta":true}]}')

    without_answer_key = client.post(
        "/corrigirAvaliacao",
        data={"questao": "true", "apenas_nota": "true"},
        files={"file": _question_files()["file"]},
    )
    invalid = client.post(
        "/corrigirAvaliacao",
        data={"questao": "true"},
        files={
            "file": _question_files()["file"],
            "gabarito": ("gabarito.docx", _docx_with_text(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        },
    )

    assert without_answer_key.status_code == 200
    assert invalid.status_code == 400
    prompt = bedrock.process_ai.call_args.kwargs["prompt"]
    assert "Não há gabarito fornecido" in prompt
    assert "documento_gabarito" not in prompt


def test_old_resposta_and_enunciado_fields_are_rejected() -> None:
    client, _, _ = _client_with_response('{"nota":1.0}')

    assert client.post("/corrigirAvaliacao", json={"texto": "texto", "resposta": "x"}).status_code == 422
    assert client.post("/corrigirAvaliacao", json={"questao": True, "enunciado": "Pergunta"}).status_code == 422


def test_invalid_json_and_invalid_score_are_rejected() -> None:
    invalid_json_client, _, _ = _client_with_response("não é JSON")
    invalid_score_client, _, _ = _client_with_response('{"nota":11}')

    assert invalid_json_client.post("/corrigirAvaliacao", json={"texto": "texto"}).status_code == 502
    assert invalid_score_client.post("/corrigirAvaliacao", json={"texto": "texto"}).status_code == 502


def test_timeout_and_rate_limit_do_not_use_local_fallback() -> None:
    timeout_client, timeout_bedrock, _ = _client_with_response(
        side_effect=BedrockTimeoutError("timeout", error_code="bedrock_timeout")
    )
    rate_client, rate_bedrock, _ = _client_with_response(
        side_effect=BedrockRateLimitError("rate", status_code=429, error_code="bedrock_rate_limit")
    )

    assert timeout_client.post("/corrigirAvaliacao", json={"texto": "texto"}).status_code == 503
    assert rate_client.post("/corrigirAvaliacao", json={"texto": "texto"}).status_code == 503
    timeout_bedrock.process_ai.assert_called_once()
    rate_bedrock.process_ai.assert_called_once()


def test_large_batch_uses_one_bedrock_call_and_rejects_only_above_batch_limit(monkeypatch) -> None:
    client = _bedrock_client('{"tipo":"questoes","questoes":[{"numero":1,"correta":true}]}')
    service = EvaluationService(bedrock_client=client)
    monkeypatch.setenv("EVALUATION_BATCH_MAX_CHARS", "220000")

    result = service.evaluate_batch(
        questoes="Questão 1. " + ("conteúdo " * 19000),
        gabarito=None,
        apenas_nota=True,
    )

    assert result == {"tipo": "questoes", "questoes": [{"numero": 1, "correta": True}], "acertos": 1, "nota": 1}
    client.process_ai.assert_called_once()


def test_batch_bedrock_timeout_is_forwarded(monkeypatch) -> None:
    client = _bedrock_client('{"tipo":"questoes","questoes":[{"numero":1,"correta":true}]}')
    service = EvaluationService(bedrock_client=client)
    monkeypatch.setenv("BEDROCK_TIMEOUT_SECONDS", "45")

    service.evaluate_batch(questoes="Questão 1", gabarito=None, apenas_nota=True)

    request_args = client.process_ai.call_args.kwargs
    assert request_args["timeout_seconds"] == 45


def test_bedrock_request_rejection_returns_safe_diagnostic_code() -> None:
    bedrock_error = BedrockValidationError(
        "Bedrock request rejected", status_code=422, error_code="bedrock_request_rejected"
    )
    client, _, _ = _client_with_response(side_effect=bedrock_error)

    result = client.post(
        "/corrigirAvaliacao",
        data={"questao": "true", "apenas_nota": "true"},
        files={"file": _question_files()["file"]},
    )

    assert result.status_code == 422
    assert result.json()["error_code"] == "bedrock_request_rejected"
    assert "excede a capacidade" not in result.json()["error"]


def test_correcao_texto_accepts_only_json() -> None:
    client, _, _ = _client_with_response(
        '{"tipo":"redacao","nota":9.0,"texto_corrigido":"Os alunos estudam.","avaliacao":{"pontos_positivos":["Bom"],"pontos_a_melhorar":[]},"correcoes":[]}'
    )

    ok_resp = client.post("/correcaoTexto", json={"texto": "Os aluno estudam."})
    assert ok_resp.status_code == 200
    assert ok_resp.json()["nota"] == 9.0

    rejected = client.post("/correcaoTexto", files={"file": _question_files()["file"]})
    assert rejected.status_code == 415


def test_correcao_documento_accepts_only_multipart() -> None:
    client, _, _ = _client_with_response(
        '{"tipo":"questoes","questoes":[{"numero":1,"correta":true}]}'
    )

    ok_resp = client.post(
        "/correcaoDocumento",
        data={"questao": "true", "apenas_nota": "true"},
        files=_question_files(),
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["acertos"] == 1

    rejected = client.post("/correcaoDocumento", json={"texto": "texto"})
    assert rejected.status_code == 415
