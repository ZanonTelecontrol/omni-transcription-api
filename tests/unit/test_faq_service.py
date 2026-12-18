"""Testes unitários do FaqService."""

from __future__ import annotations

from app.services.faq_service import format_faq_context, load_faq, search_faq


def test_load_faq_carrega_topicos_do_sistema() -> None:
    items = load_faq()
    assert len(items) >= 20
    categorias = {item["categoria"] for item in items}
    assert "Ordem de Serviço" in categorias
    assert "Callcenter" in categorias
    assert "Financeiro e Extratos" in categorias
    assert "Módulo IA" in categorias
    assert "TeleZap" in categorias


def test_search_faq_retorna_itens_telezap() -> None:
    results = search_faq("como funciona o disparo em massa e a regra de 24h no telezap?")
    assert results
    ids = [item["id"] for item in results]
    assert "telezap-disparo-massa" in ids or "telezap-regra-24h" in ids


def test_search_faq_retorna_itens_relevantes_com_ou_sem_acento() -> None:
    results = search_faq("como funciona a auditoria de troca e fraude na nota fiscal?")
    assert results
    ids = [item["id"] for item in results]
    assert any(i in ids for i in ("auditorias-gerais", "ia-leitor-nf"))

    formatted = format_faq_context(results)
    assert "Resposta oficial:" in formatted


def test_search_faq_pergunta_sem_relacao_retorna_vazio() -> None:
    assert search_faq("qual a receita de bolo de cenoura?") == []
