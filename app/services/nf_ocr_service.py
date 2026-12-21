"""Serviço de análise, extração e cruzamento de catálogo para Notas Fiscais."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class NfOcrError(RuntimeError):
    """Erro de processamento de Nota Fiscal."""


class EmptyNfReadingError(NfOcrError):
    """Leitura de OCR ou documento retornou texto insuficiente."""


class InvalidXmlError(ValueError):
    """XML inválido ou vazio."""


NF_OUTPUT_FORMAT_JSON = json.dumps(
    {
        "emitente": {
            "cnpj": "",
            "razao_social": "",
            "endereco": {
                "rua": "",
                "numero": "",
                "bairro": "",
                "municipio": "",
                "uf": "",
                "cep": "",
                "complemento": "",
            },
            "telefone": "",
            "inscricao_estadual": "",
        },
        "destinatario": {
            "cpf_cnpj": "",
            "nome": "",
            "endereco": {
                "rua": "",
                "numero": "",
                "bairro": "",
                "municipio": "",
                "uf": "",
                "cep": "",
                "complemento": "",
            },
            "telefone": "",
            "inscricao_estadual": "",
        },
        "nota": {
            "numero": "",
            "serie": "",
            "data_emissao": "",
            "chave_acesso": "",
            "valor_total": "",
        },
        "produtos": [
            {
                "codigo": "",
                "descricao": "",
                "voltagem": "",
                "ncm": "",
                "quantidade": "",
                "valor_unitario": "",
                "valor_total": "",
            }
        ],
    },
    ensure_ascii=False,
    indent=2,
)

_CHECK_NF_SYSTEM_PROMPT = (
    "Você é um classificador especializado em documentos fiscais brasileiros. "
    "Analise o texto extraído de um arquivo e informe se o documento é uma Nota Fiscal "
    "(NF-e, DANFE, NFC-e, NFS-e ou cupom fiscal). "
    "Responda EXCLUSIVAMENTE com um objeto JSON válido: "
    '{"match": true|false, "motivo": "explicação curta em português"}.'
)

_EXTRACT_NF_XML_SYSTEM_PROMPT = f"""Você é um especialista em documentos fiscais eletrônicos brasileiros.
Você receberá o XML de um documento fiscal (NF-e, NFC-e, NFS-e Padrão Nacional ou NFS-e de layout municipal, como ABRASF/GINFES/Betha/ISSNet) e deve extrair os dados dele preenchendo EXATAMENTE a estrutura do formato de saída abaixo.

Regras:
1. Use somente o que está no XML. Nunca invente ou calcule um valor ausente. Se um campo não existir, devolva "" ou [], mantendo a chave.
2. Devolva TODAS as chaves do formato de saída, na mesma estrutura, respondendo apenas com JSON válido sem texto adicional ou bloco markdown.
3. Formatos:
   - Datas em dd/mm/aaaa (ex: "2026-08-06T12:21:13-03:00" -> "06/08/2026").
   - Valores monetários com vírgula decimal e sem separador de milhar (ex: "1767.21" -> "1767,21").
   - CNPJ, CPF, CEP e chave de acesso somente com dígitos.
4. Papéis:
   - Emitente = "emit" (NF-e), "prest" (NFS-e Nacional) ou "PrestadorServico"/"Prestador" (municipal).
   - Destinatário/tomador = "dest" (NF-e), "toma" (NFS-e Nacional) ou "TomadorServico"/"Tomador" (municipal).
5. NF-e / NFC-e: Número em ide/nNF, Série em ide/serie, Data em ide/dhEmi ou ide/dEmi, Chave em protNFe/infProt/chNFe (ou atributo Id de infNFe sem "NFe"), Valor total em total/ICMSTot/vNF, Produtos em det/prod (cProd, xProd, qCom, vUnCom, vProd, NCM).
6. NFS-e Nacional/Municipal: extraia número, data de emissão, chave de acesso (se houver), valor do serviço/líquido e discriminação do serviço como item em produtos.

Formato de saída:
{NF_OUTPUT_FORMAT_JSON}"""

_EXTRACT_NF_OCR_SYSTEM_PROMPT = f"""Você é um especialista em leitura de Notas Fiscais brasileiras (DANFE, NF-e, NFC-e, NFS-e, cupom fiscal).
Você receberá o texto extraído por OCR de uma nota fiscal e deve preencher EXATAMENTE a estrutura JSON abaixo.

Regras:
1. Use somente o que está no texto OCR. Não invente valores; se não encontrar um campo, devolva "" ou [], mantendo todas as chaves.
2. Responda APENAS com JSON válido, sem texto antes ou depois e sem bloco markdown.
3. Datas em dd/mm/aaaa; chave_acesso, CNPJ, CPF e CEP somente com dígitos; valores monetários com vírgula decimal sem separador de milhar.
4. Identifique voltagem nos produtos quando citada ("127V", "220V", "BIVOLT"; normalize "110V" para "127V").

Formato de saída:
{NF_OUTPUT_FORMAT_JSON}"""

_ANALYZE_PRODUCTS_SYSTEM_PROMPT = """Você é um auditor rigoroso especialista no catálogo de produtos de uma fábrica.
O sistema de OCR extraiu as informações de um item a partir da nota fiscal emitida por uma loja (revenda).
Sua tarefa é cruzar essas informações com os candidatos do catálogo e retornar APENAS os que são, com segurança, o mesmo produto.
É absolutamente preferível retornar um array vazio ([]) do que retornar um produto incorreto.

Regras rigorosas:
1. Corte rigoroso: se nenhum candidato for inegavelmente o mesmo item, retorne [].
2. Atributos excludentes: divergências em categoria principal, finalidade, tipo de instalação, capacidade ou potência (ex: 12000 BTUs vs 9000 BTUs, TV vs torre de som) são eliminatórias.
3. Voltagem absoluta: se a NF indicar voltagem e o candidato tiver outra, descarte ("110V" e "127V" são equivalentes). Se a NF não indicar voltagem e houver candidatos iguais diferindo só na voltagem, retorne-os com "confianca": "media".
4. Tolerância OCR: releve pequenos erros de OCR, falta de acento e abreviações, desde que categoria, marca e características batam.
5. Confiança: "alta" quando modelo/referência e características batem; "media" quando categoria/características batem sem modelo explícito ou há empate entre candidatos parecidos.
6. Limite e formato: no máximo 5 itens ordenados do mais provável ao menos provável. Use exatamente a "referencia" do candidato.
Retorne EXCLUSIVAMENTE um array JSON neste formato, sem texto adicional nem blocos markdown:
[{"referencia": "", "confianca": "alta", "motivo": ""}]"""


def parse_json_response(raw: str) -> Any:
    """Limpa eventuais blocos markdown e faz parse do JSON retornado pela LLM."""
    cleaned = raw.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        if len(parts) >= 2:
            cleaned = parts[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()

    if cleaned and cleaned[0] not in ("{", "["):
        idx_obj = cleaned.find("{")
        idx_arr = cleaned.find("[")
        candidates = [i for i in (idx_obj, idx_arr) if i != -1]
        if candidates:
            cleaned = cleaned[min(candidates) :]

    return json.loads(cleaned)


def _has_minimum_text(text: str, min_non_whitespace: int = 20) -> bool:
    return len(re.sub(r"\s+", "", text or "")) >= min_non_whitespace


def _extract_raw_text_from_file(
    file_path: Path,
    extension: str,
    *,
    ocr_service: Any | None,
    document_analysis_service: Any | None,
) -> str:
    """Extrai texto bruto de imagem (Tesseract com fallback PP-StructureV3) ou PDF."""
    ext = extension.lower()
    if ext != "pdf" and ocr_service is not None and getattr(ocr_service, "is_available", False):
        text = ocr_service.extract_text(str(file_path))
        if not _has_minimum_text(text):
            logger.info("[nf-ocr] primeira leitura OCR vazia; tentando novamente.")
            text = ocr_service.extract_text(str(file_path))
        return text

    if document_analysis_service is not None and getattr(document_analysis_service, "is_available", False):
        analysis = document_analysis_service.analyze(file_path)
        return analysis.get("document", {}).get("text", "")

    raise NfOcrError(
        "Nenhum serviço de leitura disponível para este formato (OCR/DocumentAnalysis)."
    )


def verify_nf_document(
    file_path: Path,
    extension: str,
    *,
    ocr_service: Any | None,
    document_analysis_service: Any | None,
    text_service: Any,
) -> dict[str, Any]:
    """Verifica se uma imagem ou PDF corresponde a uma Nota Fiscal."""
    text = _extract_raw_text_from_file(
        file_path,
        extension,
        ocr_service=ocr_service,
        document_analysis_service=document_analysis_service,
    )
    if not _has_minimum_text(text):
        return {
            "match": False,
            "motivo": "Texto insuficiente para identificar nota fiscal.",
        }

    raw = text_service.interpret_with_prompt(
        system_prompt=_CHECK_NF_SYSTEM_PROMPT,
        user_prompt=f"Texto extraído do documento:\n{text[:6000]}",
        max_tokens=256,
        expect_json_object=True,
    )
    parsed = parse_json_response(raw)
    if not isinstance(parsed, dict) or "match" not in parsed:
        raise NfOcrError("Resposta inválida ao verificar Nota Fiscal.")

    return {
        "match": bool(parsed["match"]),
        "motivo": str(parsed.get("motivo") or ""),
    }


def extract_nf_from_xml(
    xml_content: str,
    *,
    text_service: Any,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Extrai dados estruturados de um XML fiscal (NF-e, NFC-e, NFS-e)."""
    content = (xml_content or "").strip()
    if not content or "<" not in content:
        raise InvalidXmlError("Conteúdo XML inválido ou vazio.")

    raw = text_service.interpret_with_prompt(
        system_prompt=_EXTRACT_NF_XML_SYSTEM_PROMPT,
        user_prompt=f"XML do documento:\n{content}",
        max_tokens=max_tokens or 2048,
        expect_json_object=True,
    )
    dados = parse_json_response(raw)
    if not isinstance(dados, dict):
        raise NfOcrError("Resposta da extração XML não é um objeto JSON.")

    return {
        "source": "xml",
        "dados": dados,
    }


def extract_nf_from_document(
    file_path: Path,
    extension: str,
    *,
    ocr_service: Any | None,
    document_analysis_service: Any | None,
    text_service: Any,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Extrai dados estruturados de Nota Fiscal em imagem ou PDF via OCR + LLM."""
    text = _extract_raw_text_from_file(
        file_path,
        extension,
        ocr_service=ocr_service,
        document_analysis_service=document_analysis_service,
    )
    if not _has_minimum_text(text):
        raise EmptyNfReadingError(
            "Não foi possível ler o arquivo da nota fiscal. Tente uma imagem mais nítida."
        )

    raw = text_service.interpret_with_prompt(
        system_prompt=_EXTRACT_NF_OCR_SYSTEM_PROMPT,
        user_prompt=f"Texto OCR da nota fiscal:\n{text}",
        max_tokens=max_tokens or 2048,
        expect_json_object=True,
    )
    dados = parse_json_response(raw)
    if not isinstance(dados, dict):
        raise NfOcrError("Resposta da extração OCR não é um objeto JSON.")

    return {
        "source": "ocr",
        "dados": dados,
    }


def analyze_nf_products(
    produto: dict[str, Any],
    catalogo: list[dict[str, Any]],
    *,
    text_service: Any,
    max_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Cruza um item extraído da NF com candidatos do catálogo da fábrica."""
    if not catalogo:
        return []

    user_prompt = (
        "<produto_extraido>\n"
        f"{json.dumps(produto, ensure_ascii=False, indent=2)}\n"
        "</produto_extraido>\n\n"
        "<catalogo>\n"
        f"{json.dumps(catalogo, ensure_ascii=False, indent=2)}\n"
        "</catalogo>"
    )
    raw = text_service.interpret_with_prompt(
        system_prompt=_ANALYZE_PRODUCTS_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=max_tokens or 1024,
        expect_json_object=False,
    )
    parsed = parse_json_response(raw)
    if not isinstance(parsed, list):
        raise NfOcrError("Resposta da análise de produtos deve ser um array JSON.")

    matches: list[dict[str, Any]] = []
    for item in parsed[:5]:
        if isinstance(item, dict) and item.get("referencia"):
            matches.append(
                {
                    "referencia": str(item["referencia"]),
                    "confianca": str(item.get("confianca") or "media"),
                    "motivo": str(item.get("motivo") or ""),
                }
            )
    return matches
