# omni-transcription-api

API REST de **transcrição de áudio (PT-BR)**. **Nome anterior:** `omni-media-ai` (ex-`api-ia`).  
Produção atual (nodeapps): perfil `local_audio` — só Whisper. Rotas de imagem/OCR/visão existem no código para perfil `local` completo e **não** estão ativas no host de produção.

> **Integradores:** [Guia de consumo](docs/api/guia-consumo.md) (produção HTTPS)  
> Documentação técnica: [documentacao-tecnica.md](docs/api/documentacao-tecnica.md) · Índice: [docs/README.md](docs/README.md)  
> Swagger produção: `https://nodeapps-interno.telecontrol.com.br/omni-transcription-api/docs` (exige token)  
> Repositório: https://github.com/ZanonTelecontrol/omni-transcription-api

---

## Produção (áudio) — o que está no ar

Base URL: `https://nodeapps-interno.telecontrol.com.br/omni-transcription-api`  
(Nginx: `location /omni-transcription-api/` → PM2 `:8000` com strip do prefixo)

| Rota pública | O que faz |
|---|---|
| `POST …/omni-transcription-api/transcreverAudio` | Transcreve áudio PT-BR e extrai CPF/CNPJ/RG do texto |
| `GET …/omni-transcription-api/health` | Status dos serviços do perfil ativo (sem token) |

O Whisper é chamado com `language="pt"` e `task="transcribe"`. Em produção, o `ecosystem.config.cjs` do nodeapps define `WHISPER_MODEL: "small"` e `max_memory_restart: "2G"`.

Quando o campo `IA` não é enviado, a rota tenta a dupla validação da Bedrock. Se essa validação falhar por autenticação, a resposta devolve o texto do Whisper com HTTP 200 e `dupla_validacao: false`. A resposta de sucesso inclui `dupla_validacao`. Quando a dupla validação ocorre, inclui também `transcricao_original`.

Áudios curtos, com cerca de 2 segundos e variação de entonação ou velocidade, podem ter palavras reconhecidas incorretamente pelo modelo `small`, mesmo com o texto em português.

Detalhes, erros e exemplos curl: [guia de consumo](docs/api/guia-consumo.md).

### Legado multimodal (só com `APP_RUNTIME=local`)

Não disponível no deploy nodeapps atual (`local_audio`):

| Rota | O que faz |
|---|---|
| `POST /descreverImagem` | Descreve imagem / extrai campos |
| `POST /extrairTextoImagem` | OCR + documentos |
| `POST /classificarImagem` | Classificação (CLIP) |
| `POST /verificarSeguranca` | Gate NSFW/NSFL |
| `POST /interpretarTexto` | Interpretação de texto (Groq) |

---

## Pré-requisitos

- Python 3.10+
- Para perfil **completo** (`APP_RUNTIME=local`): Tesseract OCR:

```bash
sudo apt install tesseract-ocr tesseract-ocr-por
```

No perfil padrão `local_audio` o Tesseract **não** é necessário.

---

## Como rodar

**1. Clone e entre no projeto**
```bash
git clone https://github.com/ZanonTelecontrol/omni-transcription-api.git
cd omni-transcription-api
```

**2. Crie o ambiente virtual**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**3. Instale as dependências**
```bash
pip install -r requirements/production.txt
```

**4. Configure o `.env`**

Copie `.env.example` para `.env` na raiz do host (o `.env` **não** vai para o git). O mínimo para a API subir:

```env
# Obrigatória — sem ela o processo não inicia
TRANSCRIPTION_API_KEY=gere_com_openssl_rand_hex_32

# Só se for usar /interpretarTexto (perfil local completo)
# GROQ_API_KEY=sua_chave_aqui
```

Gere a key no servidor, por exemplo: `openssl rand -hex 32`. Demais variáveis têm padrões em `.env.example`.

**5. Suba o servidor**
```bash
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Aguarde o startup carregar os modelos. Quando aparecer `Application startup complete`, a API está pronta.

**Swagger UI:** `http://localhost:8000/docs` (exige o mesmo token da API)

### Autenticação (obrigatória)

Todas as rotas de uso exigem token. `GET /health` permanece aberto (sem header).

| Header | Exemplo |
|--------|---------|
| `X-API-Key` | `X-API-Key: <TRANSCRIPTION_API_KEY>` |
| `Authorization` | `Authorization: Bearer <TRANSCRIPTION_API_KEY>` |

A key fica **somente** no `.env` do host. Sem `TRANSCRIPTION_API_KEY` preenchida, a aplicação **não sobe**.

### Só transcrição de áudio (PT-BR)

O perfil padrão (sem `APP_RUNTIME`) é `local_audio`: carrega apenas o Whisper (sem visão, OCR, CLIP, safety e texto), com uploads em `/tmp/uploads` e limite de 25 MB. Para a stack completa, defina `APP_RUNTIME=local`. Exemplo explícito:

```bash
APP_RUNTIME=local_audio WHISPER_MODEL=small \
  .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Alternativa: `APP_RUNTIME=local ENABLED_SERVICES=transcription` (lista separada por vírgula; nomes desconhecidos são ignorados com aviso). `ENABLED_SERVICES` só vale para `local` e `local_audio`. Veja `.env.example`.

No startup e a cada `UPLOADS_CLEANUP_INTERVAL_SECONDS` (padrão 30 min), a API remove arquivos órfãos em `UPLOADS_DIR` com idade maior que `UPLOADS_CLEANUP_MAX_AGE_SECONDS` (padrão 60 min).

---

## Exemplos rápidos

**Produção / integradores** — ver [guia de consumo](docs/api/guia-consumo.md).

**Transcrever áudio (local):**

Formatos aceitos: `mp3`, `wav`, `ogg`, `m4a`, `flac`, `oga`, `opus` (WhatsApp `.oga`/`.opus` inclusive).

```bash
curl -sS http://localhost:8000/health

curl -sS -o /dev/null -w '%{http_code}\n' -X POST http://localhost:8000/transcreverAudio
# 401 sem token

curl -X POST http://localhost:8000/transcreverAudio \
  -H "X-API-Key: $TRANSCRIPTION_API_KEY" \
  -F "audio=@gravacao.mp3"
```

### Exemplos legado (só `APP_RUNTIME=local`)

```bash
curl -X POST http://localhost:8000/descreverImagem \
  -H "X-API-Key: $TRANSCRIPTION_API_KEY" \
  -F "image=@foto.jpg"

curl -X POST http://localhost:8000/extrairTextoImagem \
  -H "X-API-Key: $TRANSCRIPTION_API_KEY" \
  -F "image=@documento.jpg"

curl -X POST http://localhost:8000/classificarImagem \
  -H "X-API-Key: $TRANSCRIPTION_API_KEY" \
  -F "image=@foto.jpg" \
  -F 'tasks=["credit card"]'

curl -X POST http://localhost:8000/verificarSeguranca \
  -H "X-API-Key: $TRANSCRIPTION_API_KEY" \
  -F "image=@foto.jpg"

curl -X POST http://localhost:8000/interpretarTexto \
  -H "X-API-Key: $TRANSCRIPTION_API_KEY" \
  -F "texto=Nome: João Silva, CPF: 123.456.789-00"
```

---

## Requisitos de hardware

Para rodar todos os serviços localmente: **16 GB de RAM recomendados**.

O modelo de visão (~4 GB) e o Whisper `small` (~1,2 GB) são os mais pesados. O `/interpretarTexto` usa a API do Groq por padrão (sem consumo de RAM local).

Perfil `local_audio` (produção nodeapps): usa o Whisper `small`. No teste local, o pico de memória desse modelo foi de cerca de 1,2 GB. O limite `max_memory_restart` do PM2 no nodeapps está em `2G`. O cliente da Bedrock importa `httpx`, que precisa estar instalado no ambiente virtual.

Para servidor com GPU, use:
```bash
pip install -r requirements/gpu.txt
```

---

## Notas

- Em produção nodeapps, use o [guia de consumo](docs/api/guia-consumo.md); não chame rotas de imagem nesse host.
- Todas as rotas de imagem (perfil `local`) passam por um **gate de segurança** automático que bloqueia conteúdo NSFW/NSFL antes de qualquer processamento. Use `usar_safety=false` para desabilitar em testes.
- Os modelos são baixados automaticamente do Hugging Face no primeiro uso.
- Documentação técnica detalhada (arquitetura, configurações, testes): [documentacao-tecnica.md](docs/api/documentacao-tecnica.md)
