"""Serviço leve de busca no FAQ institucional da Telecontrol."""

from __future__ import annotations

from functools import lru_cache
import json
import logging
from pathlib import Path
import re
import unicodedata
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_FAQ_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_FAQ_PATH = DEFAULT_FAQ_DIR / "faq_telecontrol.json"

_STOPWORDS = frozenset({
    "a", "o", "os", "as", "um", "uma", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "por", "para", "com", "sem", "que",
    "qual", "quais", "como", "onde", "quando", "porque", "se", "ou", "e",
    "é", "sao", "tem", "pode", "fazer", "funciona", "funcionam", "existe",
})


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9_]{2,}", _normalize(text)))
    return tokens - _STOPWORDS


@lru_cache(maxsize=4)
def load_faq(faq_path: Path | None = None) -> tuple[dict[str, Any], ...]:
    """Carrega os itens de um arquivo específico ou de todos os `faq_*.json` em `app/data/`."""
    paths = [faq_path] if faq_path is not None else sorted(DEFAULT_FAQ_DIR.glob("faq_*.json"))
    items: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            logger.warning("Arquivo de FAQ não encontrado: %s", path)
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            items.extend(item for item in raw if isinstance(item, dict))
    return tuple(items)


def search_faq(
    question: str,
    *,
    top_k: int = 4,
    faq_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Retorna os até `top_k` itens de FAQ mais relevantes para a pergunta."""
    items = load_faq(faq_path)
    if not items or not question.strip():
        return []

    norm_question = _normalize(question)
    q_tokens = _tokenize(question)
    if not q_tokens:
        return []

    scored: list[tuple[int, dict[str, Any]]] = []
    for item in items:
        score = 0
        keywords = item.get("palavras_chave") or []
        for kw in keywords:
            norm_kw = _normalize(str(kw))
            if norm_kw and re.search(rf"\b{re.escape(norm_kw)}\b", norm_question):
                score += 4
            else:
                score += 3 * len(q_tokens & _tokenize(norm_kw))

        score += 2 * len(q_tokens & _tokenize(str(item.get("pergunta") or "")))
        score += len(q_tokens & _tokenize(str(item.get("categoria") or "")))
        score += len(q_tokens & _tokenize(str(item.get("resposta") or "")))

        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def format_faq_context(items: list[dict[str, Any]]) -> str:
    """Formata os itens selecionados do FAQ para envio no contexto da IA."""
    if not items:
        return ""
    blocks = []
    for item in items:
        categoria = item.get("categoria", "")
        pergunta = item.get("pergunta", "")
        resposta = item.get("resposta", "")
        blocks.append(f"[{categoria}] {pergunta}\nResposta oficial: {resposta}")
    return "\n\n".join(blocks)
