# Documentação Técnica — omni-transcription-api

## Arquitetura

```
app/
├── main.py                      # Startup, lifespan, registro de rotas
├── routes/
│   ├── vision.py                # POST /descreverImagem
│   ├── analysis.py              # POST /extrairTextoImagem
│   ├── classification.py        # POST /classificarImagem
│   ├── safety.py                # POST /verificarSeguranca
│   ├── text_interpretation.py   # POST /interpretarTexto
│   ├── transcription.py         # POST /transcreverAudio
│   └── health.py                # GET /health
├── services/
│   ├── vision_service.py        # Qwen2-VL (descrição de imagem)
│   ├── ocr_service.py           # Tesseract (extração de texto)
│   ├── classification_service.py# CLIP (detecção zero-shot)
│   ├── safety_service.py        # OwenElliott/image-safety-classifier (ONNX)
│   ├── text_service.py          # Groq API ou LLM local
│   └── transcription_service.py # faster-whisper
└── utils/
    ├── config.py                # Leitura e validação de env vars (com fallback)
    ├── upload_handler.py        # Validação de arquivos + pipeline de imagem
    ├── safety_gate.py           # Gate fail-closed com asyncio + ThreadPoolExecutor
    ├── document_extractor.py    # CPF, CNPJ, RG, cartão via regex + Luhn
    ├── image_type.py            # Classificação "documento" vs "imagem"
    └── error_handlers.py        # Respostas de erro padronizadas
```

Todos os serviços são carregados no **startup** via `lifespan` e mantidos em `app.state`. Se qualquer serviço falhar ao carregar, a aplicação não sobe.

---

## Pipeline de imagem

O `image_pipeline` (context manager em `upload_handler.py`) encapsula o fluxo comum de todas as rotas de imagem:

```
1. Validação (extensão + tamanho + magic bytes)
2. Gate de Segurança  ←  usar_safety=false pula esta etapa
3. Salva arquivo temporário
4. yield → rota processa
5. finally: remove arquivo temporário
```

---

## Gate de Segurança

Modelo: `OwenElliott/image-safety-classifier-{variante}` (ONNX Runtime)

**Fluxo interno:**
1. `is_available` falso → `FAILED("indisponivel")` sem chamar `classify()`
2. Admissão no semáforo (≤ 50ms) → `FAILED("saturado")` se sem vaga
3. Executa `classify()` em `ThreadPoolExecutor` com deadline
4. Timeout → `FAILED("timeout")`
5. Exceção → `FAILED("excecao")`
6. Retorno fora do contrato → `FAILED("malformado")`
7. Score ≥ threshold → `SENSITIVE`; caso contrário → `SFW`

**Comportamento fail-closed:** qualquer falha retorna HTTP 503 com `sensivel: true`. O motivo da falha nunca é exposto ao cliente.

**Categorias retornadas:**

| Código interno | Resposta ao cliente |
|---|---|
| `sfw` | `"Safe For Work"` |
| `nsfw` | `"Not Safe For Work"` |
| `nsfl` | `"Not Safe For Life"` |

---

## Modelos de IA

| Serviço | Modelo padrão | RAM (CPU) |
|---|---|---|
| VisionService | `Qwen/Qwen2-VL-2B-Instruct` | ~4 GB |
| SafetyService | `OwenElliott/image-safety-classifier-s` | ~100 MB |
| ClassificationService | `openai/clip-vit-base-patch32` | ~400 MB |
| TextService (Groq) | `llama-3.1-8b-instant` | 0 (API externa) |
| TextService (local) | `Qwen/Qwen2.5-1.5B-Instruct` | ~3 GB |
| TranscriptionService | Whisper `medium` | ~1.5 GB |
| OcrService | Tesseract (binário do sistema) | ~50 MB |

Todos os modelos locais carregam em `bfloat16` para economizar memória. O número de threads de inferência é configurável via env vars.

**Modelos de visão suportados** (trocar via `VISION_MODEL_NAME`):
- `Qwen/Qwen2-VL-2B-Instruct` — padrão, ~4 GB
- `Qwen/Qwen2-VL-7B-Instruct` — ~14 GB
- `Qwen/Qwen2.5-VL-3B-Instruct` — ~6 GB
- `Qwen/Qwen2.5-VL-7B-Instruct` — ~14 GB

---

## Configuração completa (.env)

### Transcrição de áudio

| Variável | Padrão | Valores |
|---|---|---|
| `WHISPER_MODEL` | `small` | `tiny`, `base`, `small`, `medium`, `large` |

O `TranscriptionService` chama o modelo com `language="pt"` e `task="transcribe"`.

Em `POST /transcreverAudio`, a dupla validação da Bedrock fica ligada quando o campo `IA` não é enviado. Se ela falhar com `BedrockAuthError`, a rota devolve o texto do Whisper com HTTP 200 e `dupla_validacao: false`.

No nodeapps, o `ecosystem.config.cjs` define `WHISPER_MODEL: "small"` e `max_memory_restart: "2G"`. Esse arquivo não é versionado.

### VisionService

| Variável | Padrão | Descrição |
|---|---|---|
| `VISION_MODEL_NAME` | `Qwen/Qwen2-VL-2B-Instruct` | Modelo de visão |
| `VISION_MAX_IMAGE_SIZE` | `384` | Resolução máxima (px) antes de enviar ao modelo |
| `VISION_MAX_NEW_TOKENS` | `128` | Máximo de tokens na resposta |
| `VISION_NUM_THREADS` | `os.cpu_count()` | Threads de inferência |

### ClassificationService (CLIP)

| Variável | Padrão | Descrição |
|---|---|---|
| `CLIP_MODEL_NAME` | `openai/clip-vit-base-patch32` | Modelo CLIP |
| `CLIP_THRESHOLD` | `0.25` | Limiar de similaridade (0.0–1.0) |

### SafetyService

| Variável | Padrão | Descrição |
|---|---|---|
| `SAFETY_THRESHOLD` | `0.5` | Score mínimo para bloquear (0.0–1.0) |
| `SAFETY_MODEL_VARIANT` | `s` | Variante do modelo: `xs`, `s`, `m`, `l` |
| `SAFETY_TIMEOUT_MS` | `5000` | Timeout do gate (ms) |

### OcrService

| Variável | Padrão | Descrição |
|---|---|---|
| `OCR_DOCUMENT_MIN_CHARS` | `40` | Mínimo de chars para classificar como `"documento"` |
| `OCR_LANGUAGE` | `por` | Idioma do Tesseract (`por`, `eng`, `por+eng`) |

### TextService

| Variável | Padrão | Descrição |
|---|---|---|
| `TEXT_BACKEND` | `groq` | `groq` (API) ou `local` (modelo local) |
| `GROQ_API_KEY` | — | Chave do Groq (obrigatória com `TEXT_BACKEND=groq`) |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Modelo Groq |
| `TEXT_LOCAL_RUNTIME` | `transformers` | Runtime local: `transformers` ou `llamacpp` |
| `TEXT_MODEL_NAME` | `Qwen/Qwen2.5-1.5B-Instruct` | Modelo Hugging Face para `transformers` |
| `TEXT_LOCAL_DTYPE` | `float32` | `float32` ou `bfloat16`; prefira FP32 em CPU sem BF16 nativo |
| `TEXT_MAX_NEW_TOKENS` | `128` local / `512` Groq | Máximo de tokens gerados; variável configurável por ambiente |
| `TEXT_NUM_THREADS` | `min(os.cpu_count(), 8)` | Threads intra-op do runtime local |
| `TEXT_NUM_INTEROP_THREADS` | `1` | Threads inter-op do PyTorch local |
| `TEXT_LOCAL_MODEL_PATH` | — | Caminho do Qwen GGUF, obrigatório com `TEXT_LOCAL_RUNTIME=llamacpp` |
| `TEXT_LOCAL_CONTEXT_SIZE` | `2048` | Contexto do llama.cpp |

Para preparar o runtime GGUF opcional, instale `pip install -r requirements/llama-cpp.txt`, use um artefato **Qwen2.5-1.5B-Instruct Q4_K_M** e defina `TEXT_LOCAL_RUNTIME=llamacpp` e `TEXT_LOCAL_MODEL_PATH=/caminho/model.gguf`. A rota continua usando o mesmo `TextService`.

---

## Extração de documentos

O `document_extractor.py` extrai via regex:

- **CPF:** 11 dígitos, pontuado ou só dígitos
- **CNPJ:** 14 dígitos, pontuado ou só dígitos (processado antes do CPF para evitar sobreposição)
- **RG:** 7–9 dígitos com dígito verificador `[0-9X]`
- **Cartão:** PAN 4-4-4-4, 4-6-5 (Amex) ou 15–19 dígitos contíguos — validado pelo algoritmo de Luhn, mascarado no retorno

**Normalização de voz:** documentos ditados verbalmente (ex: `"400, 439, 538, 20"`) são normalizados para formato pontuado antes das regexes.

---

## Retry no Groq

O `TextService` usa `tenacity` com `@retry`:
- **3 tentativas** em `APIConnectionError` e `APITimeoutError`
- **Backoff exponencial:** 1s → 2s → 4s entre tentativas
- Erros de autenticação e rate limit falham imediatamente (sem retry)

---

## Testes

```
tests/
├── unit/       # Unitários com mocks
├── integration/# TestClient com serviços mockados
└── property/   # Hypothesis (geração automática de casos)
```

```bash
# Todos os testes
pytest

# Por categoria
pytest tests/unit/
pytest tests/property/

# Arquivo específico com verbose
pytest tests/unit/test_document_extractor.py -v
```

---

## Benchmark

```bash
python scripts/benchmark_moderation.py
```

Mede (com modelos reais carregados):
- `POST /extrairTextoImagem` — p95 ≤ 3000 ms
- `SafetyService.classify()` — p95 ≤ 1000 ms
- `OcrService.extract_text()` — p95 ≤ 1500 ms

---

## Requirements

```
requirements/
├── base.txt        # Dependências comuns (sem torch/onnx)
├── production.txt  # base + torch CPU + onnxruntime
├── development.txt # production + pytest/hypothesis/httpx
└── gpu.txt         # base + torch CUDA + onnxruntime-gpu
```
