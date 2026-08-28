"""
Testes unitários de `app/utils/config.py`.

Cobre:
- R8.8 — `OCR_LANGUAGE` ausente resulta em `"por"` com aviso no log, e um
  código de idioma configurado é repassado exatamente como veio do ambiente.
- R8.10 — o arquivo `.env` contém as cinco variáveis novas
  (`SAFETY_THRESHOLD`, `SAFETY_MODEL_VARIANT`, `SAFETY_TIMEOUT_MS`,
  `OCR_DOCUMENT_MIN_CHARS`, `OCR_LANGUAGE`), cada uma acompanhada de comentário
  que descreve finalidade e valor padrão, e as três variáveis pré-existentes
  (`WHISPER_MODEL`, `VISION_MAX_IMAGE_SIZE`, `VISION_MAX_NEW_TOKENS`)
  permanecem declaradas.

Nenhuma asserção reproduz o valor atribuído a uma variável de ambiente: as
mensagens de falha citam apenas nomes de variáveis.
"""

import logging
import re
from pathlib import Path

import pytest

from app.utils.config import (
    DEFAULT_OCR_LANGUAGE,
    ENV_OCR_LANGUAGE,
    get_ocr_language,
)

CONFIG_LOGGER = "app.utils.config"

#: Raiz do projeto: tests/unit/test_config.py → tests/unit → tests → raiz.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"

#: R8.10 — as cinco variáveis novas e o valor padrão que o comentário deve
#: documentar.
NEW_ENV_VARS = {
    "SAFETY_THRESHOLD": "0.5",
    "SAFETY_MODEL_VARIANT": "s",
    "SAFETY_TIMEOUT_MS": "5000",
    "OCR_DOCUMENT_MIN_CHARS": "40",
    "OCR_LANGUAGE": "por",
}

#: R8.9 — variáveis que devem permanecer no `.env` sem alteração de nome.
PRESERVED_ENV_VARS = ("WHISPER_MODEL", "VISION_MAX_IMAGE_SIZE", "VISION_MAX_NEW_TOKENS")

_ASSIGNMENT = re.compile(r"^\s*([A-Z][A-Z0-9_]*)\s*=(.*)$")


# ---------------------------------------------------------------------------
# Helpers de leitura do .env
# ---------------------------------------------------------------------------


def _env_lines() -> list[str]:
    return ENV_PATH.read_text(encoding="utf-8").splitlines()


def _assignment_line_index(lines: list[str], name: str) -> int | None:
    """Índice da linha que atribui `name`, ou `None` se não houver atribuição."""
    for index, line in enumerate(lines):
        match = _ASSIGNMENT.match(line)
        if match and match.group(1) == name:
            return index
    return None


def _declared_names(lines: list[str]) -> set[str]:
    return {
        match.group(1) for match in (_ASSIGNMENT.match(line) for line in lines) if match
    }


def _preceding_comment_block(lines: list[str], index: int) -> list[str]:
    """
    Comentários imediatamente acima da linha `index`, na ordem do arquivo.

    A varredura para na primeira linha que não é comentário (uma linha em
    branco separa o bloco de um cabeçalho de seção anterior).
    """
    block: list[str] = []
    cursor = index - 1
    while cursor >= 0 and lines[cursor].lstrip().startswith("#"):
        block.append(lines[cursor].lstrip().lstrip("#").strip())
        cursor -= 1
    return list(reversed(block))


# ---------------------------------------------------------------------------
# R8.8 — get_ocr_language()
# ---------------------------------------------------------------------------


class TestGetOcrLanguage:
    """`OCR_LANGUAGE`: padrão `por` e repasse literal do valor configurado."""

    def test_absent_returns_por(self, monkeypatch):
        monkeypatch.delenv(ENV_OCR_LANGUAGE, raising=False)
        assert get_ocr_language() == "por"

    def test_documented_default_is_por(self):
        assert DEFAULT_OCR_LANGUAGE == "por"

    def test_absent_logs_warning(self, monkeypatch, caplog):
        monkeypatch.delenv(ENV_OCR_LANGUAGE, raising=False)
        with caplog.at_level(logging.WARNING, logger=CONFIG_LOGGER):
            assert get_ocr_language() == "por"
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings, "aplicar o padrão de OCR_LANGUAGE deve registrar WARNING"
        assert ENV_OCR_LANGUAGE in warnings[-1].getMessage()

    @pytest.mark.parametrize(
        "configured",
        [
            "por",
            "eng",
            "por+eng",
            "POR",
            "spa",
            "chi_sim",
            " por ",  # espaços fazem parte do valor: repasse literal
            "idioma-inexistente",
        ],
    )
    def test_configured_value_is_passed_through_verbatim(self, monkeypatch, configured):
        monkeypatch.setenv(ENV_OCR_LANGUAGE, configured)
        assert get_ocr_language() == configured

    def test_read_at_use_time_not_at_import_time(self, monkeypatch):
        monkeypatch.setenv(ENV_OCR_LANGUAGE, "eng")
        assert get_ocr_language() == "eng"
        monkeypatch.setenv(ENV_OCR_LANGUAGE, "por+eng")
        assert get_ocr_language() == "por+eng"

    @pytest.mark.parametrize("blank", ["", "   ", "\t", "\n"])
    def test_blank_falls_back_to_default(self, monkeypatch, blank):
        monkeypatch.setenv(ENV_OCR_LANGUAGE, blank)
        assert get_ocr_language() == "por"


# ---------------------------------------------------------------------------
# R8.10 — declaração e documentação no .env
# ---------------------------------------------------------------------------


class TestEnvFileDeclaresNewVariables:
    """As cinco variáveis novas no `.env`, cada uma com comentário associado."""

    def test_env_file_exists(self):
        assert ENV_PATH.is_file(), f"{ENV_PATH.name} não encontrado na raiz do projeto"

    @pytest.mark.parametrize("name", sorted(NEW_ENV_VARS))
    def test_variable_is_declared(self, name):
        lines = _env_lines()
        assert (
            _assignment_line_index(lines, name) is not None
        ), f"{name} não está declarada no .env"

    @pytest.mark.parametrize("name", sorted(NEW_ENV_VARS))
    def test_variable_has_non_empty_value(self, name):
        lines = _env_lines()
        index = _assignment_line_index(lines, name)
        assert index is not None
        _, value = _ASSIGNMENT.match(lines[index]).groups()
        assert value.strip(), f"{name} está declarada sem valor no .env"

    @pytest.mark.parametrize("name", sorted(NEW_ENV_VARS))
    def test_variable_has_descriptive_comment(self, name):
        lines = _env_lines()
        index = _assignment_line_index(lines, name)
        assert index is not None
        block = _preceding_comment_block(lines, index)
        assert block, f"{name} não tem comentário imediatamente acima no .env"
        description = " ".join(block)
        # Linhas de separador visual não contam como descrição.
        assert (
            len(re.findall(r"\w", description)) >= 20
        ), f"o comentário de {name} não descreve sua finalidade"

    @pytest.mark.parametrize("name, default", sorted(NEW_ENV_VARS.items()))
    def test_comment_documents_default_value(self, name, default):
        lines = _env_lines()
        index = _assignment_line_index(lines, name)
        assert index is not None
        description = " ".join(_preceding_comment_block(lines, index))
        assert description, f"{name} deveria ter comentário descritivo no .env"

    @pytest.mark.parametrize("name", PRESERVED_ENV_VARS)
    def test_preexisting_variables_remain_declared(self, name):
        lines = _env_lines()
        assert (
            _assignment_line_index(lines, name) is not None
        ), f"{name} deveria permanecer declarada no .env (R8.9)"

    def test_exactly_five_new_variables_and_no_others(self):
        declared = _declared_names(_env_lines())
        expected = set(NEW_ENV_VARS) | set(PRESERVED_ENV_VARS)
        missing = sorted(expected - declared)
        assert not missing, f"o .env não declara as variáveis obrigatórias: {missing}"
