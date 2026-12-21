# Runbook de produção — AWS Lambda

Este guia publica o omni-transcription-api (perfil legado documentos) como **imagem de contêiner na AWS Lambda**, exposta por uma HTTP API do API Gateway e gerenciada pelo AWS SAM. Siga as etapas na ordem indicada; o único comando que cria ou altera recursos AWS é `sam deploy`.

## 1. O que será publicado

No perfil `APP_RUNTIME=lambda`, a aplicação expõe somente:

| Método | Rota | Finalidade |
| --- | --- | --- |
| `GET` | `/health` | Verifica o carregamento dos serviços habilitados. |
| `POST` | `/analisarDocumento` | Analisa a estrutura do documento com PP-StructureV3 e interpreta o resultado. |
| `POST` | `/interpretarTexto` | Interpreta texto com Groq e retorna JSON. |
| `POST` | `/corrigirAvaliacao` | Gera ou confere gabaritos de questões em PDF/DOCX, ou corrige uma redação via JSON, exclusivamente com Groq. |
| `POST` | `/corrigirRedacao` | Corrige exclusivamente uma redação enviada em JSON, usando Groq. |

A Lambda carrega `DocumentAnalysisService` (PP-StructureV3), `TextService` e `EvaluationService` com Groq. A nova rota de avaliação não usa o fallback local e não altera o comportamento de `/interpretarTexto`. Whisper, Qwen local/Vision, CLIP, Tesseract, Torch/Transformers e os modelos GGUF locais **não** são enviados nem inicializados.

O orçamento de redação usa `EVALUATION_MAX_NEW_TOKENS` (padrão 2048), `EVALUATION_NOTE_MAX_NEW_TOKENS` (padrão 1024 para listas de notas), `EVALUATION_MAX_CHARS` (padrão 30000) e `EVALUATION_BATCH_MAX_CHARS` (padrão 220000 para uma prova inteira). `EVALUATION_GROQ_TIMEOUT_SECONDS` limita a espera pela Groq a 120 segundos por padrão. Essas configurações são independentes de `/interpretarTexto`.

### Contrato de `/corrigirAvaliacao`

Para redação, use a rota dedicada `/corrigirRedacao`. Ela aceita JSON com `texto`:

```bash
curl --location --request POST "$API_URL/corrigirRedacao" \
  --header 'Content-Type: application/json' \
  --data '{"texto":"Os aluno estudou bastante para a prova."}'
```

Também é possível enviar a redação em PDF ou DOCX no campo obrigatório `file`:

```bash
curl --location --request POST "$API_URL/corrigirRedacao" \
  --form 'apenas_nota=false' \
  --form 'file=@/caminho/redacao.pdf'
```

Para múltiplas questões, envie `file` em `multipart/form-data`:

- `file` (**obrigatório**): PDF ou DOCX contendo as questões;
- `gabarito` (**opcional**): PDF com o gabarito oficial. Quando omitido, a Groq resolve as questões com seu conhecimento e sinaliza incertezas no retorno completo.

Sem gabarito, a prova inteira é enviada uma única vez à Groq, até `EVALUATION_BATCH_MAX_CHARS`:

```bash
curl --location --request POST "$API_URL/corrigirAvaliacao" \
  --form 'questao=true' \
  --form 'apenas_nota=true' \
  --form 'file=@/caminho/questoes.pdf'
```

Para conferir contra um gabarito oficial, inclua o segundo arquivo:

```bash
curl --location --request POST "$API_URL/corrigirAvaliacao" \
  --form 'questao=true' \
  --form 'apenas_nota=false' \
  --form 'file=@/caminho/questoes.pdf' \
  --form 'gabarito=@/caminho/gabarito.pdf'
```

O campo `resposta` não existe mais e o parâmetro textual `enunciado` também foi removido. A resposta em lote possui `tipo: "questoes"` e uma lista `questoes[]`. Com `apenas_nota=true`, cada item contém `numero` e `correta`; a API calcula `acertos` e `nota` pela soma dos itens corretos. Em qualquer resposta bem-sucedida de `/corrigirAvaliacao` ou `/corrigirRedacao`, `uso_tokens` informa a medição real retornada pela Groq: `entrada`, `saida` e `total`. PDFs textuais são extraídos rapidamente com `pdftotext`; PDFs digitalizados usam PP-StructureV3 como fallback com limite de 90 segundos. DOCX é lido a partir de seus parágrafos e tabelas. O limite de cada arquivo segue `MAX_UPLOAD_SIZE_MB`: 5 MB no perfil Lambda e 100 MB no perfil local.

## 2. Arquitetura e limites

Para concorrência, filas SQS/DLQ, rate limit, cache de pesos, métricas p95 e teste de carga, consulte o [plano de escalabilidade](../arquitetura/plano-escalabilidade-lambda.md).

- **Runtime:** imagem `public.ecr.aws/lambda/python:3.12` (Amazon Linux 2023).
- **Arquitetura:** `x86_64`.
- **Memória:** 8 GB.
- **Timeout:** 900 segundos (15 minutos).
- **Armazenamento temporário:** 2 GB em `/tmp`.
- **Upload máximo:** 5 MB (`MAX_UPLOAD_SIZE_MB`).
- **Imagem validada localmente:** aproximadamente 2,34 GB, abaixo do limite de 10 GB da Lambda.

O Python 3.12/Amazon Linux 2023 é obrigatório neste Dockerfile: PaddlePaddle 3.3.1 exige uma versão de GLIBC incompatível com a imagem Lambda Python 3.11 baseada em Amazon Linux 2. As bibliotecas nativas `libgomp` e `mesa-libGL` também são instaladas para PaddleOCR/OpenCV.

## 3. Pré-requisitos no computador de deploy

1. Docker em execução.
2. AWS CLI autenticado na região de destino.
3. AWS SAM CLI instalado.
4. Permissões para CloudFormation, Lambda, API Gateway, ECR, IAM e Secrets Manager.
5. Saída HTTPS para Groq e para o repositório de pesos do PaddleOCR/PaddleX.

Confirme a conta e a região antes de qualquer deploy:

```bash
aws sts get-caller-identity
aws configure get region
sam --version
sam validate --template template.yaml --region us-east-1 --lint
```

Se `sam` não estiver no `PATH`, use o caminho do binário instalado. No Linux, a instalação por usuário pode ser feita com o instalador oficial, sem `sudo`:

```bash
curl --fail --location --output /tmp/aws-sam-cli-linux-x86_64.zip \
  https://github.com/aws/aws-sam-cli/releases/latest/download/aws-sam-cli-linux-x86_64.zip
unzip -q /tmp/aws-sam-cli-linux-x86_64.zip -d /tmp
/tmp/install --install-dir "$HOME/.local/aws-sam-cli" --bin-dir "$HOME/.local/bin"
"$HOME/.local/bin/sam" --version
```

## 4. Criar e administrar o segredo Groq

Crie o segredo uma única vez na mesma região que receberá a stack. O valor precisa ser um JSON com a propriedade **`api_key`**:

```bash
aws secretsmanager create-secret \
  --name omni-transcription-api/prod/groq \
  --secret-string '{"api_key":"SUA_CHAVE_DA_GROQ"}' \
  --region us-east-1
```

O template obtém a chave com a referência dinâmica:

```yaml
GROQ_API_KEY: !Sub '{{resolve:secretsmanager:${GroqSecretName}:SecretString:api_key}}'
```

Para rotacionar a chave, atualize o segredo e faça novo deploy da stack:

```bash
aws secretsmanager put-secret-value \
  --secret-id omni-transcription-api/prod/groq \
  --secret-string '{"api_key":"NOVA_CHAVE"}' \
  --region us-east-1
```

Nunca grave a chave em `.env` de produção, `samconfig.toml`, Dockerfile, log, commit ou comentário de ticket.

## 5. Validar localmente antes de publicar

Execute na raiz do repositório:

```bash
sam validate --template template.yaml --region us-east-1 --lint
sam build --template template.yaml --use-container
```

O primeiro build pode demorar porque baixa a imagem base e dependências Python. Os artefatos são criados em `.aws-sam/` e são ignorados pelo Git.

Para simular API Gateway + Lambda localmente, crie um arquivo temporário `sam-local-env.json` com **valores de teste**. O SAM substitui as variáveis do recurso quando esse arquivo é usado; por isso todas as variáveis Lambda devem estar presentes:

```json
{
  "OmniTranscriptionFunction": {
    "APP_RUNTIME": "lambda",
    "UPLOADS_DIR": "/tmp/uploads",
    "MAX_UPLOAD_SIZE_MB": "5",
    "TEXT_BACKEND": "groq",
    "TEXT_FALLBACK_BACKEND": "groq",
    "DOCUMENT_ANALYSIS_DEVICE": "cpu",
    "DOCUMENT_ANALYSIS_ENABLE_MKLDNN": "false",
    "GROQ_API_KEY": "placeholder"
  }
}
```

Inicie a emulação usando o template construído:

```bash
sam local start-api \
  --template .aws-sam/build/template.yaml \
  --env-vars sam-local-env.json \
  --port 3001
```

Em outro terminal, teste o cold start:

```bash
curl --location http://127.0.0.1:3001/health
```

Resultado esperado:

```json
{"status":"ok","servicos":{"analise_documento":"ok","texto":"ok"}}
```

A simulação local já foi validada para este projeto com esse resultado. Ela confirma imagem, Mangum, API Gateway emulado, PP-StructureV3 e TextService. A chave fictícia não permite chamadas reais à Groq; para testar interpretação completa, use uma credencial de homologação explicitamente autorizada.

Ao terminar, interrompa o processo e remova o arquivo temporário:

```bash
rm -f sam-local-env.json
```

## 6. Publicar em produção

> **Atenção:** os comandos a seguir criam ou atualizam ECR, CloudFormation, Lambda, IAM e API Gateway na conta AWS selecionada.

Primeiro deploy guiado:

```bash
sam deploy --guided \
  --capabilities CAPABILITY_IAM \
  --parameter-overrides GroqSecretName=omni-transcription-api/prod/groq
```

Preencha o assistente com valores equivalentes a:

| Pergunta | Valor recomendado |
| --- | --- |
| Stack name | `omni-transcription-api-lambda` |
| Região | Região onde está o segredo Groq, por exemplo `us-east-1` |
| Confirm changes before deploy | `yes` para o primeiro deploy |
| Allow SAM CLI IAM role creation | `yes` |
| Save arguments to configuration file | `yes` |

O SAM cria ou reutiliza o repositório ECR, publica a imagem e aplica a stack CloudFormation. ECR, Lambda, API Gateway e Secrets Manager devem estar na mesma região.

Nos deploys seguintes, após validar o commit desejado:

```bash
sam build --template template.yaml --use-container
sam deploy \
  --capabilities CAPABILITY_IAM \
  --parameter-overrides GroqSecretName=omni-transcription-api/prod/groq
```

## 7. Validar após o deploy

Recupere a URL da HTTP API:

```bash
API_URL=$(aws cloudformation describe-stacks \
  --stack-name omni-transcription-api-lambda \
  --query "Stacks[0].Outputs[?OutputKey=='ApiUrl'].OutputValue" \
  --output text)
printf '%s\n' "$API_URL"
```

Valide o healthcheck:

```bash
curl --fail --location "$API_URL/health"
```

Depois valide o fluxo completo com um documento não sensível de até 5 MB:

```bash
curl --fail --location --request POST "$API_URL/analisarDocumento" \
  --form 'file=@/home/usuario/Downloads/Nfe.png'
```

O campo de upload é obrigatoriamente `file`, no formato `multipart/form-data`. Não use `file="/caminho"` nem duplique o caractere `@`.

## 8. Operação e monitoramento

Acompanhe logs da função:

```bash
aws logs tail "/aws/lambda/$(aws cloudformation describe-stacks \
  --stack-name omni-transcription-api-lambda \
  --query "Stacks[0].Outputs[?OutputKey=='FunctionName'].OutputValue" \
  --output text)" \
  --follow
```

Verifique periodicamente no CloudWatch:

- duração e percentis de duração;
- erros e throttles;
- memória máxima utilizada;
- quantidade de cold starts;
- latência e falhas da Groq;
- tamanho e tipo dos uploads recusados.

O primeiro cold start pode ser longo porque PP-StructureV3 pode baixar pesos. Os pesos mantidos em `/tmp` beneficiam invocações quentes, mas não sobrevivem necessariamente a um novo ambiente Lambda. Se a latência inicial for crítica, meça primeiro; depois avalie concorrência provisionada e pré-empacotamento do cache de modelos na imagem.

Em VPC privada, configure NAT Gateway ou mecanismo equivalente para permitir HTTPS de saída. Sem isso, Groq e downloads iniciais de pesos falharão.

## 9. Atualização e rollback

### Atualização normal

1. Faça checkout do commit validado.
2. Execute testes e `sam validate --lint`.
3. Rode `sam build --use-container`.
4. Rode `sam deploy`.
5. Teste `GET /health` e um documento de validação após a atualização.

### Rollback seguro

Para retornar à versão anterior, use o último commit conhecido como estável e reaplique a imagem:

```bash
git checkout <commit-estavel>
sam build --template template.yaml --use-container
sam deploy --capabilities CAPABILITY_IAM \
  --parameter-overrides GroqSecretName=omni-transcription-api/prod/groq
```

Se uma atualização CloudFormation estiver em andamento e precisar ser interrompida, use o console CloudFormation ou o procedimento operacional aprovado pela equipe. Não remova manualmente o repositório ECR ou a stack sem avaliar o impacto.

## 10. Troubleshooting

| Sintoma | Causa provável | Ação |
| --- | --- | --- |
| `ImageUri not provided` no `sam local start-api` | O SAM local foi iniciado com `template.yaml` sem executar o build. | Rode `sam build --use-container` e use `.aws-sam/build/template.yaml`. |
| `libGL.so.1` ausente | OpenCV necessita de biblioteca gráfica mesmo no processamento sem interface. | Mantenha `mesa-libGL` no `Dockerfile.lambda`. |
| `GLIBC_2.27 not found` | Imagem Python 3.11/Amazon Linux 2 é antiga para PaddlePaddle 3.3.1. | Mantenha Python 3.12/Amazon Linux 2023. |
| Fallback tenta carregar Torch na simulação | `sam-local-env.json` substituiu as variáveis do template e omitiu `TEXT_FALLBACK_BACKEND=groq`. | Use o arquivo de exemplo completo da seção 5. |
| `/health` retorna 503 ou LifespanFailure | PP-StructureV3 ou TextService não carregou. | Consulte CloudWatch, valide chave Groq, dependências da imagem e saída HTTPS. |
| Upload retorna 400 | Campo diferente de `file`, extensão/MIME inválido ou arquivo corrompido. | Envie `--form 'file=@/caminho/arquivo'` com PDF/JPG/JPEG/PNG/WebP válido. |
| Upload maior que 5 MB | Limite deliberado para Lambda síncrona. | Use S3 com URL pré-assinada e processamento assíncrono para arquivos maiores. |

## 11. Arquivos relevantes

| Arquivo | Responsabilidade |
| --- | --- |
| `template.yaml` | Recursos AWS, variáveis Lambda, HTTP API e referência ao segredo. |
| `Dockerfile.lambda` | Runtime Python 3.12, bibliotecas nativas e entrypoint Lambda. |
| `requirements/lambda.txt` | Dependências exclusivas da imagem Lambda. |
| `app/lambda_handler.py` | Adaptador Mangum entre API Gateway/Lambda e FastAPI. |
| `app/main.py` | Seleção de serviços e rotas pelo perfil `APP_RUNTIME`. |
| `docs/operacao/deploy-aws-lambda.md` | Este runbook operacional. |
| `docs/arquitetura/pipeline-assincrono-documentos.md` | Fluxo assíncrono de documentos (SQS, worker, DLQ). |
