# Guia de consumo — omni-transcription-api

Guia enxuto para integradores (Telezap, omni-communicator, telebots, etc.).  
Foco no que está **em produção** no host nodeapps (`APP_RUNTIME=local_audio`).

Documentação técnica completa: [documentacao-tecnica.md](./documentacao-tecnica.md).  
Swagger (exige token): https://nodeapps-interno.telecontrol.com.br/omni-transcription-api/docs

---

## Visão geral

| Item | Valor |
|------|--------|
| Função | Transcrição de áudio PT-BR (Whisper / faster-whisper) + extração de CPF/CNPJ/RG do texto |
| Perfil de produção | `local_audio` — só serviço de transcrição |
| Base URL (produção) | `https://nodeapps-interno.telecontrol.com.br/omni-transcription-api` |
| Processo atrás do Nginx | PM2 em `127.0.0.1:8000`; Nginx faz `location /omni-transcription-api/` → `proxy_pass` com strip do prefixo |

Rotas de imagem/OCR/visão **não** estão ativas neste host. Ver [Fora de escopo neste host](#fora-de-escopo-neste-host).

Paths públicos (sempre com o prefixo):

| Uso | URL |
|-----|-----|
| Health | `GET …/omni-transcription-api/health` |
| Transcrição | `POST …/omni-transcription-api/transcreverAudio` |
| Swagger | `…/omni-transcription-api/docs` |

Paths na **raiz** do host (`/health`, `/transcreverAudio`, `/docs`) redirecionam (308) para o prefixo — prefira já chamar com `/omni-transcription-api`.

---

## Autenticação

| Rota (após o prefixo) | Token |
|------|--------|
| `GET /health` | **Não** exige |
| `POST /transcreverAudio` | Obrigatório |
| `/docs`, `/openapi.json` | Obrigatório |

Envie a mesma chave configurada em `TRANSCRIPTION_API_KEY` no `.env` do host (nunca no git):

| Header | Exemplo |
|--------|---------|
| `X-API-Key` | `X-API-Key: ${TRANSCRIPTION_API_KEY}` |
| `Authorization` | `Authorization: Bearer ${TRANSCRIPTION_API_KEY}` |

A key fica só no segredo do consumidor (env/CI) e no `.env` do servidor da API.

---

## `GET …/health`

Sem autenticação. No perfil `local_audio` a resposta típica é:

```json
{
  "status": "ok",
  "servicos": {
    "transcricao": "ok"
  }
}
```

- `status`: `ok` ou `degradado`
- HTTP `200` se todos os serviços habilitados estão ok; `503` se algum estiver indisponível

---

## `POST …/transcreverAudio`

Multipart form-data, campo **`audio`** (obrigatório).

Campo opcional **`IA`**: quando não é enviado, a rota tenta a dupla validação do texto pela Bedrock. Com `IA=false`, a resposta usa somente o texto do Whisper.

A transcrição usa o idioma português (`language="pt"`, `task="transcribe"`).

### Formatos aceitos

`mp3`, `wav`, `ogg`, `oga`, `opus`, `m4a`, `flac`  
(extensões comuns de WhatsApp/Telezap: `.ogg`, `.oga`, `.opus`)

### Limite de tamanho

No perfil `local_audio` (produção atual): **~25 MB** (`MAX_UPLOAD_SIZE_MB`, padrão 25).

### Resposta 200

```json
{
  "success": true,
  "texto": "texto transcrito…",
  "cpf": [],
  "cnpj": [],
  "rg": [],
  "dupla_validacao": false
}
```

Listas podem vir vazias ou com documentos detectados no texto.

`dupla_validacao` indica se o texto passou pela revisão da Bedrock. Quando essa revisão ocorre, a resposta inclui também `transcricao_original`, com o texto produzido pelo Whisper.

Se a revisão da Bedrock falhar por falta de token ou por token inválido, a API responde HTTP 200 com o texto do Whisper e `dupla_validacao: false`.

Áudios curtos podem ter palavras reconhecidas incorretamente, mesmo quando o texto retornado está em português.

### Erros comuns

| HTTP | Situação | Corpo (padrão) |
|------|----------|----------------|
| 401 | Token ausente/inválido | `{"success":false,"erro":"Token de API ausente ou inválido."}` |
| 413 | Arquivo acima do limite | `{"success":false,"erro":"…"}` |
| 415 | Extensão não suportada | `{"success":false,"erro":"…"}` |
| 422 | Áudio inválido/corrompido | `{"success":false,"erro":"…"}` |
| 503 | Modelo/serviço indisponível | `{"success":false,"erro":"…"}` |

Também podem ocorrer `500` (erro interno) e `507` (falha de disco no host).

---

## Exemplos curl

Substitua o caminho do áudio. A key vem de variável de ambiente do **consumidor** — nunca commitada.

```bash
BASE=https://nodeapps-interno.telecontrol.com.br/omni-transcription-api

# Health (sem token)
curl -sS "$BASE/health"; echo

# 401 sem token
curl -sS -o /dev/null -w '%{http_code}\n' -X POST \
  "$BASE/transcreverAudio"

# Transcrição — produção
curl -sS -X POST "$BASE/transcreverAudio" \
  -H "X-API-Key: ${TRANSCRIPTION_API_KEY}" \
  -F "audio=@/caminho/arquivo.ogg"
```

Notebook com túnel SSH para o host (só localhost — **sem** prefixo Nginx):

```bash
# Túnel (em outro terminal): ssh -N -L 8000:127.0.0.1:8000 nodeapps
curl -sS http://127.0.0.1:8000/health; echo

curl -sS -X POST http://127.0.0.1:8000/transcreverAudio \
  -H "X-API-Key: ${TRANSCRIPTION_API_KEY}" \
  -F "audio=@/caminho/arquivo.ogg"
```

### Snippet mínimo — Node

```js
const BASE =
  "https://nodeapps-interno.telecontrol.com.br/omni-transcription-api";

const form = new FormData();
form.append("audio", new Blob([audioBytes]), "audio.ogg");

const res = await fetch(`${BASE}/transcreverAudio`, {
  method: "POST",
  headers: { "X-API-Key": process.env.TRANSCRIPTION_API_KEY },
  body: form,
});
const data = await res.json();
```

### Snippet mínimo — Python

```python
import os
import httpx

BASE = "https://nodeapps-interno.telecontrol.com.br/omni-transcription-api"

with open("/caminho/arquivo.ogg", "rb") as f:
    r = httpx.post(
        f"{BASE}/transcreverAudio",
        headers={"X-API-Key": os.environ["TRANSCRIPTION_API_KEY"]},
        files={"audio": ("arquivo.ogg", f)},
        timeout=120.0,
    )
r.raise_for_status()
print(r.json())
```

---

## Notas de operação

- Porta **8000** escuta só em localhost no PM2; o acesso externo é via **Nginx** HTTPS com prefixo `/omni-transcription-api/`.
- Cold start do Whisper pode levar dezenas de segundos após restart do processo.
- Não coloque `TRANSCRIPTION_API_KEY` em README, issues, commits ou logs de cliente.

---

## Fora de escopo neste host

Com `APP_RUNTIME=local_audio` (deploy atual no nodeapps), **não** use:

- `POST /descreverImagem`
- `POST /extrairTextoImagem`
- `POST /classificarImagem`
- `POST /verificarSeguranca`
- `POST /interpretarTexto`

Essas rotas existem no código para o perfil `APP_RUNTIME=local` (stack multimodal completa) — **não** é o deploy de produção atual deste host.

---

## Swagger

- Produção: https://nodeapps-interno.telecontrol.com.br/omni-transcription-api/docs (header com token)
- Local / túnel: `http://localhost:8000/docs` (mesmo token; sem prefixo)
