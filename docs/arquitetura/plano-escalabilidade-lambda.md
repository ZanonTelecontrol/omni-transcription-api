# Plano de escalabilidade — omni-transcription-api (legado SAM documentos) na AWS Lambda

## Objetivo
Este documento registra o cenário de demanda conhecido e as evoluções necessárias para que a API opere com previsibilidade sob crescimento de tráfego. Ele cobre concorrência, filas, proteção de entrada, cache de modelos, observabilidade e separação futura dos workers de imagem e áudio.

> **Estado atual do código:** o template e a aplicação já declaram o fluxo assíncrono S3 → SQS/DLQ → worker → S3/DynamoDB → status/webhook. Nenhum recurso foi publicado na AWS durante esta implementação; capacidade, p95, custos e limites externos ainda precisam de homologação com dados anonimizados antes de assumir qualquer meta de escala.
>
> **Importante:** as recomendações deste documento para 15 mil imagens por dia, rate limit, alarmes, concorrência provisionada, pesos pré-embarcados e workers especializados são planejamento futuro. Elas não foram aplicadas automaticamente ao código ou ao template.

## Escopo
O plano contempla as rotas síncronas `POST /analisarDocumento`, `POST /interpretarTexto`, `POST /corrigirAvaliacao`, `GET /health` e o fluxo assíncrono `POST /documentos/uploads`, `POST /documentos/jobs` e `GET /documentos/jobs/{job_id}`.

O cenário de planejamento inclui aproximadamente **15 mil imagens por dia**, concentradas no horário comercial, e aproximadamente **3 mil requisições de áudio por mês**. O áudio não faz parte da imagem Lambda atual e deverá permanecer em worker separado em uma evolução futura.

Ficam fora do perfil Lambda atual os modelos Qwen locais, Whisper, CLIP e Tesseract. Eles não devem ser misturados ao worker de documentos sem novo dimensionamento.

## 1. Cenário de demanda informado

### 1.1 Imagens

Considerando 15.000 imagens distribuídas em um expediente de 8 horas:

| Medida | Estimativa |
| --- | ---: |
| Imagens por dia | 15.000 |
| Imagens por hora | 1.875 |
| Imagens por minuto | 31,25 |
| Média por segundo | 0,52 |

A média de **0,52 imagem por segundo** não é alta para os serviços AWS isoladamente. O risco está na concentração, nos picos e no tempo de processamento de cada imagem com PP-StructureV3 e Groq. O planejamento não deve usar somente a média: deve considerar picos de entrada, retries, cold starts, limite de concorrência e respostas `429` do provedor de texto.

### 1.2 Áudio

A média de 3.000 requisições de áudio por mês equivale aproximadamente a:

- 100 requisições por dia;
- 4,2 requisições por hora em distribuição de 24 horas;
- 12,5 requisições por hora em um expediente de 8 horas.

Esse volume de áudio é pequeno em quantidade, mas o processamento pode ser pesado por causa do Whisper e da duração dos arquivos. A recomendação futura é usar `S3 → SQS → worker Whisper → S3/DynamoDB`, com concorrência própria, sem compartilhar a imagem pesada de PP-StructureV3.

## 2. Meta de capacidade e fórmula de dimensionamento

Não existe um número seguro de requisições sem medir duração, tamanho, páginas, qualidade dos arquivos e concorrência real. Para uma fila de processamento, use:

```text
capacidade sustentável (requisições/s)
≈ concorrência efetiva / duração p95 em segundos
```

Para descobrir quantos workers são necessários em um período definido:

```text
workers mínimos
≈ (quantidade de arquivos × duração p95 em segundos)
  / segundos disponíveis no período
```

A duração considerada deve incluir download do S3, validação, PP-StructureV3, chamada Groq e gravação do resultado. Para produção, adicionar margem de 30% a 50% para retries, picos, cold starts e oscilações externas.

### 2.1 Estimativa para 15 mil imagens em 8 horas

Com cinco workers, existem 28.800 segundos de processamento disponíveis por hora de expediente agregado. Para concluir 15 mil imagens no mesmo período, cada imagem teria de terminar, em média, em aproximadamente:

```text
5 workers × 28.800 segundos / 15.000 imagens
≈ 9,6 segundos por imagem
```

Esse valor inclui todas as etapas do fluxo. Não deve ser tratado como garantido; é improvável que um p95 inferior a 9,6 segundos seja assumido para documentos variados em CPU sem benchmark.

| Duração p95 por imagem | Workers mínimos em 8 horas | Observação |
| ---: | ---: | --- |
| 5 s | 3 | Ainda requer margem para picos. |
| 10 s | 6 | Já supera o baseline atual de 5. |
| 20 s | 11 | Cenário mais conservador para documentos variados. |
| 30 s | 16 | Requer controle de custo e da cota Groq. |
| 60 s | 32 | Deve ser avaliado com cuidado; fila e custo crescem rapidamente. |

A tabela mostra capacidade média, não uma promessa de SLO. O dimensionamento final deve usar p95 observado e uma janela de pico, não apenas a média diária.

### 2.2 Baseline configurado atualmente

O template commitado possui, como ponto inicial:

| Componente | Configuração atual | Interpretação |
| --- | ---: | --- |
| Lambda síncrona legada | `ReservedConcurrentExecutions: 2` | Mantém limite baixo para as rotas antigas. |
| API leve de jobs | `ReservedConcurrentExecutions: 10` | Recebe criação/consulta de jobs; não processa OCR. |
| Worker assíncrono | `WorkerReservedConcurrency: 5` | Valor padrão atual para o worker de documentos. |
| Event source SQS | `MaximumConcurrency: WorkerReservedConcurrency` | Limita o consumo paralelo da fila. |
| Lote SQS | `BatchSize: 1` | Facilita falha parcial e controle de custo. |

O baseline de cinco workers deve ser usado apenas para homologação e coleta de métricas. Para começar um teste controlado, pode-se avaliar futuramente 15 workers, mas essa alteração deve ocorrer em uma etapa própria, após observar p95, memória, throttles, respostas da Groq e idade da fila. Uma faixa de 20 a 40 workers pode ser necessária em produção, mas não deve ser aplicada sem dados e aprovação de custo.

## Riscos atuais
| Lacuna | Impacto sem homologação e operação |
| --- | --- |
| Concorrência configurada sem benchmark | Os valores iniciais podem exceder capacidade/cota Groq ou ser insuficientes para o SLO. |
| 15 mil imagens ainda não testadas | A fila pode crescer durante o horário comercial mesmo que a média diária pareça baixa. |
| Sem concorrência provisionada | Cold starts continuam afetando documentos críticos e podem reduzir a capacidade no início do expediente. |
| SQS/DLQ ainda não implantadas | A implementação não oferece resiliência até o `sam deploy` de homologação/produção. |
| Sem autenticação/rate limit por cliente | Um consumidor pode esgotar capacidade ou gerar custo excessivo. |
| Pesos podem baixar no cold start | O primeiro processamento pode ser lento ou falhar sem saída HTTPS. |
| Sem métricas p95 observadas | Não há base real para estimar capacidade, custo ou SLO. |
| Áudio fora do perfil Lambda atual | As 3 mil requisições mensais de áudio ainda precisam de worker, armazenamento e dimensionamento próprios. |

## 3. Concorrência reservada

### Decisão proposta
Definir concorrência reservada separadamente para a API síncrona, a API leve de jobs, o worker de documentos e, futuramente, o worker de áudio. Não usar um único limite para workloads com modelos e tempos de processamento diferentes.

### Benefícios
- Evita que a API consuma toda a concorrência regional da conta AWS.
- Protege outras funções da mesma conta/região.
- Impõe um teto de custo e de chamadas paralelas à Groq.
- Permite dimensionar workers conforme p95, memória, pico de entrada e rate limit externo.
- Evita que transcrição de áudio concorra diretamente com análise estrutural de imagens.

### Estado e melhoria futura
O template já possui limites iniciais, mas eles não foram calibrados para 15 mil imagens por dia. A evolução futura deve ajustar o parâmetro do worker gradualmente, inicialmente avaliando 15 e depois faixas maiores, sempre observando a fila e o provedor Groq.

Não aumentar diretamente para centenas de execuções: o PP-StructureV3 consome CPU e memória, cada ambiente pode inicializar pesos pesados, a Groq pode responder `429` e o custo pode crescer sem que a fila seja realmente processada mais rápido.

### Critério de aceite
- A função nunca ultrapassa o teto configurado.
- Outras funções da conta continuam com concorrência disponível.
- Throttles são observáveis por métrica e alarme.
- O worker mantém a fila sob o SLO definido durante um teste de carga de 15 mil imagens representativas.

## 4. Concorrência provisionada

### Quando usar
Concorrência provisionada mantém ambientes já inicializados para reduzir cold start. Deve ser considerada para o worker de documentos e, se necessário, para a API leve durante o horário comercial. Há custo enquanto os ambientes permanecem prontos.

### Pré-requisitos técnicos
A função precisa publicar versão e alias estáveis. A evolução do SAM pode incluir, por exemplo:

```yaml
AutoPublishAlias: live
ProvisionedConcurrencyConfig:
  ProvisionedConcurrentExecutions: 2
```

O valor `2` é apenas exemplo inicial para avaliação e não representa a capacidade necessária para 15 mil imagens. O valor deve ser baseado na concorrência de pico e no p95 medido. Para workers com modelos pesados, avaliar provisionamento somente depois de medir o custo dos cold starts e o benefício real.

### Critério de aceite
- O p95 de cold start diminui de forma mensurável no período coberto.
- O custo incremental é aprovado.
- Há alarme para utilização próxima da concorrência provisionada.
- O provisionamento não substitui a fila nem o controle de concorrência do SQS.

## 5. Fila SQS e DLQ para processamento assíncrono

### Problema
A rota síncrona depende do tempo do PP-StructureV3 e da Groq. Processamentos longos podem exceder o timeout da integração HTTP API, e picos obrigam o cliente a repetir chamadas.

### Arquitetura proposta

```text
Cliente → URL pré-assinada S3 → POST /documentos/jobs
        → SQS principal → Lambda worker de análise
        → S3 ou banco de resultados → GET /documentos/jobs/{id}
        ↘ DLQ para mensagens esgotadas
```

### Componentes
- Bucket S3 privado para entrada e saída, com criptografia e ciclo de vida.
- Endpoint que registra o job e retorna `202 Accepted` com `job_id`.
- Fila SQS principal com visibility timeout maior que o timeout do worker.
- Lambda worker disparada pela fila, com `MaximumConcurrency` alinhada à concorrência reservada.
- DLQ para mensagens que excederem o máximo de tentativas.
- Tabela de status ou objeto no S3 com `pendente`, `processando`, `concluido` e `erro`.
- Idempotência por `job_id` para impedir cobrança/processamento duplicado.

### Estado atual e limite
A estrutura S3/SQS/DLQ/DynamoDB já está declarada no código e no template, mas nenhum recurso foi criado na AWS. O worker atual deve ser considerado um baseline funcional para validação, não uma garantia de throughput para 15 mil imagens por dia.

Para esse volume, a fila deve absorver picos sem exigir que o cliente repita uploads. A idade da mensagem mais antiga deve ser tratada como indicador de SLO: se crescer continuamente durante o expediente, a concorrência ou a duração do processamento está inadequada.

### Benefícios
- Absorve picos sem perder solicitações.
- Permite retentativas controladas para falhas temporárias da Groq ou download de modelo.
- Evita timeout do cliente para documentos longos.
- Separa capacidade de entrada da capacidade de processamento.
- Permite controlar separadamente imagem estrutural e áudio em evoluções futuras.

### Critério de aceite
- Uma mensagem com falha repetida chega à DLQ e pode ser reprocessada de forma auditável.
- Picos não geram perda de jobs.
- O cliente consulta estado sem precisar reenviar o documento.
- O teste de carga demonstra que a fila retorna ao nível normal após o pico.
- A idade máxima da fila permanece dentro do SLO acordado.

## 6. Limite de taxa por cliente

### Camadas recomendadas
1. **AWS WAF rate-based rule:** proteção de IP contra abuso e ataques volumétricos.
2. **Autenticação por JWT/API key:** identifica o consumidor de forma confiável.
3. **Rate limit por cliente:** token bucket em DynamoDB ou Redis, baseado no identificador autenticado, não somente no IP.
4. **Limite de tamanho e tipo de arquivo:** manter a validação atual e um limite assíncrono separado do limite síncrono.
5. **Limite de jobs em processamento por cliente:** impede que um único consumidor ocupe toda a concorrência do worker.

A limitação por IP isoladamente não é suficiente para clientes corporativos atrás de NAT. Limite por API key/JWT deve ser aplicado quando houver mais de um cliente consumidor. Essa proteção ainda é uma melhoria futura; as rotas assíncronas atuais não devem ser expostas publicamente sem autenticação e autorização adequadas.

### Política inicial para definir após benchmark
- Máximo de requisições simultâneas por cliente.
- Requisições por minuto por cliente.
- Limite diário de documentos e bytes processados.
- Limite separado para imagem e áudio.
- Resposta padronizada `429 Too Many Requests`, incluindo `Retry-After` quando aplicável.
- Limite global compatível com a concorrência reservada e a cota da Groq.

### Critério de aceite
- Um único cliente não consegue esgotar a concorrência global.
- O bloqueio gera métricas sem registrar conteúdo do documento.
- Clientes autorizados recebem comportamento previsível ao atingir a cota.
- Um teste de abuso não interrompe o processamento dos demais clientes.

## 7. Pesos PP-StructureV3 pré-embarcados

### Situação atual
O PP-StructureV3 pode baixar pesos na primeira inicialização. Isso exige saída HTTPS e aumenta o cold start. Arquivos em `/tmp` ajudam invocações quentes, mas não são garantia em um novo ambiente Lambda.

### Estratégia futura
Criar estágio de build que inicialize o pipeline durante o build da imagem, baixe os pesos e copie o cache para a imagem final. O local exato do cache deve ser descoberto e fixado durante a implementação; não deve ser presumido nem depender do diretório `home` do desenvolvedor.

O cache pré-embarcado é uma melhoria futura, não uma configuração aplicada no template atual. Primeiro deve ser medido o impacto dos downloads no cold start e confirmado se todos os modelos necessários podem ser redistribuídos legalmente dentro da imagem.

### Cuidados
- Confirmar licença e tamanho de cada modelo antes de incorporá-lo.
- Manter a imagem abaixo de 10 GB.
- Versionar a origem/versão dos pesos na documentação de build.
- Executar a imagem sem acesso externo para garantir que o cache seja suficiente.
- Avaliar custo de atualização da imagem quando os pesos mudarem.
- Não incluir modelos de áudio ou visão não utilizados no worker correspondente.

### Critério de aceite
- Cold start de `/health` e do worker funciona sem saída externa para PaddleOCR/PaddleX.
- O tempo p95 do cold start é medido antes e depois.
- A imagem continua abaixo do limite Lambda.
- A atualização de pesos possui versão, rollback e validação de licença.

## 8. Métricas p95 do documento, da fila e da Groq

### Métricas da aplicação
Emitir métricas estruturadas para CloudWatch, preferencialmente no formato Embedded Metric Format (EMF):

| Métrica | Dimensões sugeridas | Uso |
| --- | --- | --- |
| `DocumentProcessingDurationMs` | rota, tipo de arquivo, faixa de tamanho, páginas | p50/p95/p99 do fluxo total. |
| `PpStructureDurationMs` | rota, tipo de arquivo, páginas | Tempo do OCR/layout. |
| `GroqDurationMs` | rota, modelo, status | Tempo de interpretação remota. |
| `ColdStartDurationMs` | versão, runtime | Impacto da inicialização. |
| `UploadBytes` | rota, tipo de arquivo | Planejamento de limites e custo. |
| `DocumentSuccessCount` / `DocumentFailureCount` | rota, categoria de erro | Taxa de sucesso e falhas. |
| `GroqRateLimitCount` | modelo, código HTTP | Ajuste de concorrência e contrato do provedor. |
| `QueueAgeSeconds` | fila, tipo de processamento | SLO de espera antes do worker. |
| `QueueDepth` | fila, tipo de processamento | Crescimento ou recuperação da fila. |
| `WorkerActiveCount` | worker, tipo de arquivo | Concorrência utilizada. |
| `DlqMessageCount` | fila | Falhas que exigem intervenção. |
| `AudioProcessingDurationMs` | worker, faixa de duração, status | Dimensionamento futuro do Whisper. |

Para as 15 mil imagens, o painel deve mostrar pelo menos p50, p95 e p99 do tempo total, PP-StructureV3, Groq e espera na fila. Sem esses dados, qualquer número de workers é apenas uma estimativa.

### Regras de privacidade
Não registrar conteúdo do documento, CPF/CNPJ, texto extraído, URL pré-assinada, token Groq, nome original de arquivo ou áudio nos logs e métricas. Para correlação, usar `request_id`/`job_id` aleatório e dimensões agrupadas, como faixa de tamanho e tipo permitido.

### Alarmes mínimos
- Erros Lambda acima de limiar definido por período.
- Throttles Lambda maior que zero.
- Duração p95 próxima do timeout da integração HTTP nas rotas síncronas.
- Uso de memória acima de 80% do configurado.
- Crescimento de `ApproximateAgeOfOldestMessage`.
- Crescimento contínuo de `QueueDepth` no horário comercial.
- Mensagens na DLQ.
- `GroqRateLimitCount` ou falhas de conexão acima da linha de base.
- Falha de entrega de webhook acima do limite operacional.

### Critério de aceite
- Dashboard exibe p50, p95 e p99 para processamento total, PP-StructureV3, Groq e fila.
- Alarmes chegam ao canal operacional responsável.
- Logs permitem diagnosticar erro por requisição sem expor dados pessoais.
- O painel separa imagens e áudio, evitando misturar métricas de workloads diferentes.

## 9. Arquitetura futura para áudio

As aproximadamente 3 mil requisições mensais de áudio não justificam misturar Whisper ao worker de imagens. A arquitetura futura recomendada é:

```text
Cliente → S3 pré-assinado → SQS de áudio
        → Lambda/worker Whisper
        → S3/DynamoDB → consulta de status ou webhook
```

O worker de áudio deverá ter:

- imagem de contêiner e dependências próprias;
- limite de tamanho e duração de áudio;
- concorrência reservada independente;
- fila e DLQ próprias;
- métricas de duração por faixa de áudio;
- política de retenção adequada para dados de voz;
- validação de formato e conteúdo no worker;
- controles de LGPD para armazenamento e exclusão.

A quantidade mensal é pequena, mas a duração dos áudios deve determinar a capacidade. Um lote concentrado de arquivos longos pode ser mais pesado que milhares de arquivos curtos.

## 10. Separação futura do processamento de imagens

O worker assíncrono atual fornece a base para análise estrutural e pode ser validado com imagens e PDFs compatíveis com o contrato de documentos. Ainda assim, antes de prometer 15 mil imagens por dia, deve ser avaliado se o workload de imagem precisa de um worker próprio, especialmente se incluir OCR simples, visão, classificação ou outros modelos além do PP-StructureV3.

A separação futura recomendada é:

```text
SQS documentos estruturais → worker PP-StructureV3 + Groq
SQS imagens de visão      → worker de visão/classificação
SQS áudio                 → worker Whisper
```

Isso permite ajustar memória, imagem Docker, concorrência, rate limit e alarmes por tipo de processamento. Não implementar essa separação automaticamente antes de confirmar quais endpoints de imagem participarão do volume de 15 mil por dia.

## 11. Sequência recomendada de implantação

| Fase | Entrega | Decisão baseada em dados |
| --- | --- | --- |
| 1 | Publicar a versão atual em homologação, sem dados sensíveis. | Confirmar cold start, p95 e limite Groq. |
| 2 | Instrumentar métricas, dashboard e alarmes. | Obter linha de base de carga, fila, memória e custo. |
| 3 | Executar teste representativo de imagens. | Medir p50/p95/p99 e calcular workers para 15 mil/dia. |
| 4 | Testar o baseline atual de 5 workers. | Verificar crescimento e recuperação da fila. |
| 5 | Avaliar 15 workers em homologação. | Comparar throughput, custo, p95, memória e respostas `429`. |
| 6 | Definir concorrência reservada de produção. | Ajustar pela carga de pico, SLO e cota externa. |
| 7 | Aplicar WAF, autenticação e limite por cliente. | Proteger custo e disponibilidade. |
| 8 | Operar S3 + SQS + DLQ + endpoint de status. | Habilitar lotes, picos e retentativas auditáveis. |
| 9 | Avaliar pesos pré-embarcados e concorrência provisionada. | Reduzir cold start quando o custo justificar. |
| 10 | Implementar worker de áudio separado. | Dimensionar Whisper sem afetar imagens. |
| 11 | Executar teste de carga progressivo de produção. | Definir capacidade contratada, orçamento e SLO. |

## 12. Teste de carga obrigatório

Antes de prometer capacidade, execute em homologação um teste com documentos e imagens representativos, respeitando LGPD e usando dados anonimizados. Meça ao menos:

- 1, 5, 10, 20 e 50 requisições concorrentes;
- cenário de 15 mil imagens distribuídas em 8 horas;
- picos de 2x e 3x a média do horário comercial;
- documentos PDF e imagens em diferentes tamanhos, páginas e qualidade;
- p50/p95/p99, erros, throttles, cold start, memória e custo;
- tempo de espera e idade máxima da fila;
- comportamento da Groq sob concorrência;
- recuperação de falha e reprocessamento via DLQ;
- duplicidade de mensagens e idempotência;
- comportamento de um cliente excedendo sua cota;
- áudio separado, quando o worker Whisper estiver disponível.

A carga deve aumentar gradualmente e ser interrompida se houver crescimento de erro, saturação de rate limit, tempo de fila acima do SLO, falha de idempotência, exposição de dados ou custo inesperado.

### Critérios de aprovação do cenário de 15 mil imagens

- Todas as solicitações aceitas permanecem rastreáveis por `job_id`.
- Nenhum job válido é perdido durante o pico.
- A fila retorna ao nível normal dentro do prazo definido após o fim do pico.
- O p95 total fica dentro do SLO acordado.
- O p99 não excede o limite operacional definido sem gerar alerta.
- A DLQ permanece vazia para arquivos válidos e falhas são auditáveis para arquivos inválidos.
- A Groq não excede sua cota ou, quando houver `429`, o retry/backoff não cria tempestade.
- O custo por mil imagens é conhecido e aprovado.

## 13. Decisões pendentes

1. Quantas horas representam o horário comercial e qual é o fator de pico esperado.
2. SLO de resposta síncrona e prazo máximo aceitável para processamento assíncrono.
3. Distribuição real de tamanho, páginas, qualidade e formato das 15 mil imagens.
4. Distribuição real de duração e tamanho dos 3 mil áudios mensais.
5. Se as 15 mil imagens usam somente PP-StructureV3 ou também visão/classificação.
6. Região AWS definitiva e disponibilidade da Groq nessa região/rede.
7. Limites contratados da Groq por modelo.
8. Limites iniciais por cliente, por minuto, por dia e por bytes.
9. Estratégia e orçamento para concorrência provisionada.
10. Estratégia de cache pré-embarcado e versão dos pesos.
11. Destino persistente do resultado: S3, banco relacional ou DynamoDB.
12. Canal de alertas e responsáveis por DLQ/incidentes.
13. Orçamento máximo por mil imagens, por áudio e por mês.

## Referências

- [Concorrência AWS Lambda](https://docs.aws.amazon.com/lambda/latest/dg/lambda-concurrency.html)
- [Quotas AWS Lambda](https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html)
- [Quotas do API Gateway](https://docs.aws.amazon.com/apigateway/latest/developerguide/limits.html)
- [Configuração e deploy atual](../operacao/deploy-aws-lambda.md)

As capacidades e limites AWS acima foram resumidos e reescritos a partir da documentação oficial para conformidade com licenciamento.
