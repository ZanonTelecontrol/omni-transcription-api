"""Upload e extração de enunciados em PDF/DOCX para avaliação."""

from __future__ import annotations

import logging
import shutil
import subprocess
import zipfile
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from fastapi import UploadFile

from app.utils.upload_handler import (
    extract_extension,
    read_and_validate_size,
    remove_temp_file,
    save_temp_file,
    validate_document_content,
)

logger = logging.getLogger(__name__)

SUPPORTED_EVALUATION_EXTENSIONS = {"pdf", "docx"}
DOCX_MIME_TYPES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/octet-stream",
}
MAX_DOCX_UNCOMPRESSED_BYTES = 20 * 1024 * 1024


class EvaluationDocumentError(ValueError):
    """Arquivo ausente, incompatível, inválido ou sem texto extraível."""


def _validate_docx(content: bytes) -> None:
    if not content.startswith(b"PK") or not zipfile.is_zipfile(BytesIO(content)):
        raise EvaluationDocumentError("DOCX inválido ou corrompido.")

    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            entries = archive.infolist()
            if sum(entry.file_size for entry in entries) > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise EvaluationDocumentError("DOCX excede o limite de conteúdo descompactado.")
            names = {entry.filename for entry in entries}
            required = {"[Content_Types].xml", "word/document.xml"}
            if not required.issubset(names):
                raise EvaluationDocumentError("DOCX sem estrutura de documento válida.")
            ElementTree.fromstring(archive.read("[Content_Types].xml"))
            ElementTree.fromstring(archive.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise EvaluationDocumentError("DOCX inválido ou corrompido.") from exc


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _paragraph_text(paragraph: ElementTree.Element) -> str:
    parts: list[str] = []
    for element in paragraph.iter():
        name = _local_name(element.tag)
        if name in {"t", "delText"} and element.text:
            parts.append(element.text)
        elif name == "tab":
            parts.append("\t")
        elif name in {"br", "cr"}:
            parts.append("\n")
    return "".join(parts).strip()


def _table_text(table: ElementTree.Element) -> str:
    rows: list[str] = []
    for row in table:
        if _local_name(row.tag) != "tr":
            continue
        cells: list[str] = []
        for cell in row:
            if _local_name(cell.tag) != "tc":
                continue
            paragraphs = [
                _paragraph_text(node)
                for node in cell.iter()
                if _local_name(node.tag) == "p"
            ]
            cells.append(" ".join(text for text in paragraphs if text))
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows).strip()


def extract_docx_text(content: bytes) -> str:
    """Extrai parágrafos e tabelas do corpo principal do DOCX em ordem."""
    _validate_docx(content)
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise EvaluationDocumentError("DOCX inválido ou corrompido.") from exc

    body = next((node for node in root.iter() if _local_name(node.tag) == "body"), None)
    if body is None:
        raise EvaluationDocumentError("DOCX sem corpo de documento.")

    sections: list[str] = []
    for child in body:
        if _local_name(child.tag) == "p":
            text = _paragraph_text(child)
        elif _local_name(child.tag) == "tbl":
            text = _table_text(child)
        else:
            continue
        if text:
            sections.append(text)

    result = "\n\n".join(sections).strip()
    if not result:
        raise EvaluationDocumentError("DOCX não contém texto extraível.")
    return result


def extract_pdf_text(path: Path, *, timeout_seconds: int = 60) -> str | None:
    """Extrai texto de PDFs textuais sem iniciar OCR pesado."""
    executable = shutil.which("pdftotext")
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [executable, "-raw", str(path), "-"],
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        logger.warning("[evaluation-document] pdftotext indisponível ou excedeu o tempo limite")
        return None
    if result.returncode != 0:
        return None
    text = result.stdout.decode("utf-8", errors="replace").strip()
    return text or None


@asynccontextmanager
async def evaluation_document_pipeline(
    upload: UploadFile | None,
    *,
    allowed_extensions: set[str] | None = None,
):
    """Valida documento, salva temporariamente e garante limpeza ao final."""
    context: dict[str, Any] = {"error": None, "extension": None, "content": None, "temp_path": None}
    accepted_extensions = allowed_extensions or SUPPORTED_EVALUATION_EXTENSIONS
    try:
        if upload is None:
            raise EvaluationDocumentError("Campo de arquivo ausente.")
        extension = extract_extension(upload.filename)
        if extension not in accepted_extensions:
            raise EvaluationDocumentError("Formato de arquivo não suportado.")
        content_type = (upload.content_type or "").split(";", 1)[0].strip().lower()
        if extension == "pdf":
            if content_type not in {"application/pdf", "application/octet-stream"}:
                raise EvaluationDocumentError("MIME incompatível com PDF.")
        elif content_type not in DOCX_MIME_TYPES:
            raise EvaluationDocumentError("MIME incompatível com DOCX.")
        content = await read_and_validate_size(upload)
        if extension == "pdf":
            validate_document_content(content, extension)
        else:
            _validate_docx(content)
    except (EvaluationDocumentError, ValueError) as exc:
        logger.warning("[evaluation-document] validação falhou: %s", type(exc).__name__)
        context["error"] = str(exc)
        yield context
        return

    try:
        temp_path = save_temp_file(content, extension)
    except OSError:
        logger.exception("[evaluation-document] falha ao salvar arquivo temporário")
        context["error"] = "Não foi possível armazenar o arquivo temporariamente."
        yield context
        return

    context.update(extension=extension, content=content, temp_path=temp_path)
    try:
        yield context
    finally:
        remove_temp_file(temp_path)
