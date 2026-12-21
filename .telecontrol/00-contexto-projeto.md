---
inclusion: auto
---

# Contexto do Projeto — omni-transcription-api

## Identificacao

| Campo | Valor |
|-------|-------|
| Nome | omni-transcription-api |
| Nome anterior | omni-media-ai (ex-api-ia) — renomeado 2026-12-02 |
| Repositorio | https://github.com/ZanonTelecontrol/omni-transcription-api |
| Stack backend | Python 3.10+ + FastAPI (uvicorn), app em `app/` |
| Stack frontend | Não há (API REST) |
| Banco de dados | Não há banco relacional; DynamoDB e S3 apenas no deploy AWS (legado documentos) |
| Cache/Filas | SQS (deploy AWS legado) |
| Deploy | A definir — especialização em transcrição de áudio PT-BR; teste previsto em nodeapps |

## Como Executar Localmente

### Backend
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/production.txt
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Dependencias de desenvolvimento e testes: `pip install -r requirements/development.txt`.
GPU: `requirements/gpu.txt`. Lambda: `requirements/lambda.txt`.

### Frontend
Não aplicável.

### Banco de dados
Não aplicável.

## URLs e Portas

| Ambiente | URL |
|----------|-----|
| Backend local | http://localhost:8000 |
| Swagger local | http://localhost:8000/docs |
| Backend producao | Ainda não publicado |

## Variaveis de Ambiente Importantes

| Variavel | Descricao | Exemplo local |
|----------|-----------|---------------|
| WHISPER_MODEL | Modelo faster-whisper (`tiny`/`base`/`small`/…) | `small` |
| APP_RUNTIME | Perfil: `local` (todos os serviços), `local_audio` (só transcrição/Whisper), `lambda`, `lambda_api`, `lambda_worker`. **Padrão (ausente ou inválido): `local_audio`** | `local_audio` |
| UPLOADS_DIR / MAX_UPLOAD_SIZE_MB | Padrões em `local_audio`: `/tmp/uploads` e 25 MB (`local`: `uploads` e 100 MB; Lambda: `/tmp/uploads` e 5 MB). Limite configurável de 1 a 100 MB | `/tmp/uploads` / `25` |
| ENABLED_SERVICES | Opcional, lista separada por vírgula; só vale em `local`/`local_audio` (Lambda ignora). Válidos: transcription, safety, ocr, document_analysis, vision, classification, text, async_jobs | `transcription` |
| UPLOADS_CLEANUP_INTERVAL_SECONDS | Intervalo da limpeza periódica de uploads (0 = só no startup) | `1800` |
| UPLOADS_CLEANUP_MAX_AGE_SECONDS | Idade mínima (mtime) para remover órfãos em UPLOADS_DIR | `3600` |
| BEDROCK_API_URL | URL base da Bedrock API | https://apia.telecontrol.com.br/api/v1 |
| BEDROCK_MODEL | Modelo opcional na Bedrock API | (opcional) |

> **Autenticação Bedrock:** `access_key` e `secret_key` não ficam no `.env`; o cliente envia em `POST /login` para gerar o Bearer token (válido por 1h) e envia `Authorization: Bearer <token>` nas demais rotas.
Variaveis ficam no `.env` na raiz (gitignored). Nunca commitar valores.

## Servidor de Producao

| Campo | Valor |
|-------|-------|
| Host | nodeapps |
| Pasta | `/usr/src/apps/omni-transcription-api` |
| URL | https://nodeapps-interno.telecontrol.com.br/omni-transcription-api |
| Processo | PM2 `omni-transcription-api`, porta 127.0.0.1:8000 |
| Configuração PM2 | `ecosystem.config.cjs` no servidor, fora do git: `APP_RUNTIME=local_audio`, `WHISPER_MODEL=small`, `max_memory_restart=2G` |
| Restart | `pm2 startOrReload ecosystem.config.cjs --update-env`, executado sem `sudo` na sessão de root |
| Deploy | manual, `git pull --ff-only origin master` |

**IMPORTANTE:** O agente NUNCA executa comandos no servidor. Apenas sugere.

## Estrutura de Pastas (resumo)

```
app/            codigo da API (FastAPI; transcrição + serviços legados de mídia)
tests/          unit/, integration/, property/
requirements/   dependencias por perfil
scripts/        benchmarks locais
docs/           documentacao tecnica
template.yaml   deploy AWS Lambda (legado)
```

## Integrações Externas

| Servico | Uso | Docs |
|---------|-----|------|
| faster-whisper | Transcrição local | `docs/api/documentacao-tecnica.md` |
| Bedrock API | Interpretação de texto, NF-OCR, visão e conversa | `POST /login` + `Authorization: Bearer` |
| AWS | Deploy Lambda documentos (legado) | `template.yaml` |

## Comandos Uteis

| Acao | Comando |
|------|---------|
| Rodar testes | `.venv/bin/pytest` |
| Servidor local | `.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000` |
