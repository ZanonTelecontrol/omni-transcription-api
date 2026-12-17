"""Interpretação de texto via Bedrock API ou Qwen local em CPU."""

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

# Torch e Transformers são necessários apenas para o fallback local. Mantê-los
# preguiçosos evita incluí-los na imagem Lambda, que usa somente Bedrock API.
torch = None
AutoModelForCausalLM = None
AutoTokenizer = None

from app.services.bedrock_client import (
    BedrockAuthError,
    BedrockClient,
    BedrockConnectionError,
    BedrockTimeoutError,
)
from app.utils.config import (
    get_bedrock_api_url,
    get_bedrock_model,
    get_bedrock_timeout_seconds,
    get_text_backend,
    get_text_fallback_backend,
    get_text_dynamic_tokens,
    get_text_local_context_size,
    get_text_local_dtype,
    get_text_local_max_tokens,
    get_text_local_repeat_penalty,
    get_text_local_model,
    get_text_local_model_path,
    get_text_local_runtime,
    get_text_max_tokens,
    get_text_num_interop_threads,
    get_text_num_threads,
)

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "Você é um assistente especializado em extração de informações estruturadas de textos. "
    "Responda sempre com um JSON válido, sem texto adicional antes ou depois."
)
_USER_PROMPT_TEMPLATE = (
    "Analise o texto abaixo e retorne apenas um JSON válido com as "
    "informações identificáveis organizadas em campos descritivos.\n\n"
    "Regras OBRIGATÓRIAS:\n"
    "- Retorne APENAS o JSON, sem texto antes ou depois, sem blocos markdown.\n"
    "- Use chaves em português e snake_case.\n"
    "- Se um campo aparecer múltiplas vezes com valores DISTINTOS, use uma lista.\n"
    "- Se um campo aparecer múltiplas vezes com valores IGUAIS OU SIMILARES, inclua apenas uma vez.\n"
    "- NÃO repita a mesma chave JSON mais de uma vez.\n"
    "- Retorne no máximo 30 campos relevantes; ao concluir, feche o objeto JSON imediatamente.\n"
    "- Não invente dados que não estão no texto.\n"
    "- Se o texto for ilegível ou sem dados úteis, retorne {{}}.\n\n"
    "Texto:\n{text}"
)


CONTEXT_SAFETY_MARGIN = 64
MINIMUM_OUTPUT_TOKENS = 16


class LocalContextError(ValueError):
    """A janela local não possui espaço seguro para uma resposta útil."""


@dataclass(frozen=True)
class TokenBudget:
    dynamic_max_tokens: int
    configured_max_tokens: int
    available_output_tokens: int
    effective_max_tokens: int


def dynamic_max_tokens(input_chars: int) -> int:
    if input_chars <= 1000:
        return 128
    if input_chars <= 4000:
        return 256
    if input_chars <= 10000:
        return 512
    return 1024


def calculate_token_budget(input_chars: int, input_tokens: int, context_size: int, configured_max_tokens: int, manual_max_tokens: int | None, dynamic_enabled: bool) -> TokenBudget:
    dynamic_limit = dynamic_max_tokens(input_chars) if dynamic_enabled else configured_max_tokens
    available = context_size - input_tokens - CONTEXT_SAFETY_MARGIN
    if available < MINIMUM_OUTPUT_TOKENS:
        raise LocalContextError(
            f"Contexto local insuficiente: entrada={input_tokens} tokens, contexto={context_size}, margem={CONTEXT_SAFETY_MARGIN}."
        )
    requested = manual_max_tokens if manual_max_tokens is not None else dynamic_limit
    effective = min(requested, configured_max_tokens, available)
    return TokenBudget(dynamic_limit, configured_max_tokens, available, effective)


def repair_truncated_json_object(raw: str) -> str | None:
    """Fecha um objeto JSON no último atributo completo, sem inventar conteúdo."""
    text = raw.strip()
    if not text.startswith("{"):
        return None

    depth = 0
    in_string = False
    escaped = False
    last_top_level_comma = -1
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        elif char == "," and depth == 1:
            last_top_level_comma = index

    if last_top_level_comma < 0:
        return "{}"
    candidate = text[:last_top_level_comma].rstrip() + "}"
    try:
        json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return candidate


class TextService:
    """Executa um backend primário e usa contingência local quando necessário."""

    def __init__(self) -> None:
        self._primary_backend = get_text_backend()
        self._fallback_backend = get_text_fallback_backend()
        self._bedrock_client: BedrockClient | None = None
        self._local_runtime = get_text_local_runtime()
        self._local_lock = threading.Lock()
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._llama_model = None

    def load_model(self) -> None:
        if self.is_available:
            return

        errors: list[str] = []
        for role, backend in (("primário", self._primary_backend), ("fallback", self._fallback_backend)):
            if backend == self._primary_backend and backend == self._fallback_backend and role == "fallback":
                continue
            try:
                self._load_backend(backend)
            except Exception as exc:
                errors.append(f"{role}={backend}: {exc}")
                logger.exception("Falha ao carregar backend %s (%s).", role, backend)

        if not self.is_available:
            raise RuntimeError("Nenhum backend de texto foi inicializado: " + "; ".join(errors))
        if not self._is_backend_available(self._fallback_backend):
            raise RuntimeError("Fallback de texto indisponível: " + "; ".join(errors))

    def _load_backend(self, backend: str) -> None:
        if backend == "bedrock":
            self._load_bedrock()
            return
        if backend == "local":
            self._load_local()
            return
        raise RuntimeError("Backend de texto deve ser 'bedrock' ou 'local'.")

    def _load_bedrock(self) -> None:
        self._bedrock_client = BedrockClient(
            base_url=get_bedrock_api_url(),
            model=get_bedrock_model(),
            timeout_seconds=get_bedrock_timeout_seconds(),
        )
        logger.info(
            "TextService inicializado (backend=bedrock | url=%s | modelo=%s).",
            get_bedrock_api_url(),
            get_bedrock_model() or "padrão",
        )

    def _configure_torch_threads(self) -> tuple[int, int]:
        threads = get_text_num_threads()
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(get_text_num_interop_threads())
        except RuntimeError:
            logger.warning("Threads inter-op já inicializadas; mantendo valor atual %d.", torch.get_num_interop_threads())
        return torch.get_num_threads(), torch.get_num_interop_threads()

    def _load_local(self) -> None:
        global AutoModelForCausalLM, AutoTokenizer, torch

        if torch is None:
            import torch as torch_module

            torch = torch_module
        if AutoModelForCausalLM is None or AutoTokenizer is None:
            from transformers import AutoModelForCausalLM as model_class, AutoTokenizer as tokenizer_class

            AutoModelForCausalLM = model_class
            AutoTokenizer = tokenizer_class

        threads, interop_threads = self._configure_torch_threads()
        model_name = get_text_local_model()
        if self._local_runtime == "llamacpp":
            self._load_llamacpp(model_name, threads, interop_threads)
            return

        dtype_name = get_text_local_dtype()
        dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16
        logger.info("[TextService local] device=cpu dtype=%s threads=%d interop_threads=%d runtime=transformers modelo=%s", dtype_name, threads, interop_threads, model_name)
        try:
            self._model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
            self._model.eval()
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as exc:
            logger.exception("Falha ao carregar TextService local '%s'.", model_name)
            raise RuntimeError(f"Falha ao carregar TextService local: {exc}") from exc

    def _load_llamacpp(self, model_name: str, threads: int, interop_threads: int) -> None:
        model_path = Path(get_text_local_model_path())
        if not model_path.is_file():
            raise RuntimeError("TEXT_LOCAL_MODEL_PATH deve apontar para um arquivo Qwen GGUF existente.")
        try:
            from llama_cpp import Llama, LlamaGrammar
        except ImportError as exc:
            raise RuntimeError("Runtime llamacpp requer: pip install -r requirements/llama-cpp.txt") from exc
        self._local_context_size = get_text_local_context_size()
        self._json_grammar = LlamaGrammar.from_json_schema(
            '{"type":"object","additionalProperties":true}', verbose=False
        )
        logger.info("[TextService local] device=cpu dtype=Q4_K_M threads=%d interop_threads=%d runtime=llamacpp modelo=%s contexto=%d", threads, interop_threads, model_path.name, self._local_context_size)
        self._llama_model = Llama(model_path=str(model_path), n_ctx=self._local_context_size, n_threads=threads, n_threads_batch=threads, verbose=False)

    def interpret(
        self,
        text: str,
        max_tokens: int | None = None,
        repeat_penalty: float | None = None,
    ) -> str:
        return self._run_with_fallback(
            lambda backend: self._interpret_backend(backend, text, max_tokens, repeat_penalty)
        )

    def interpret_with_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        repeat_penalty: float | None = None,
        expect_json_object: bool = True,
    ) -> str:
        """Executa o backend de texto configurado com prompts customizados."""
        return self._run_with_fallback(
            lambda backend: self._interpret_backend_with_prompt(
                backend,
                system_prompt,
                user_prompt,
                max_tokens,
                repeat_penalty,
                expect_json_object,
            )
        )

    def _run_with_fallback(self, runner) -> str:
        if not self.is_available:
            raise RuntimeError("TextService não disponível.")

        try:
            return runner(self._primary_backend)
        except BedrockAuthError:
            raise
        except Exception as primary_exc:
            if self._fallback_backend == self._primary_backend:
                raise
            logger.warning(
                "Backend primário %s indisponível (%s); usando fallback %s.",
                self._primary_backend,
                primary_exc,
                self._fallback_backend,
            )
            try:
                return runner(self._fallback_backend)
            except Exception as fallback_exc:
                raise RuntimeError(
                    f"Falha nos backends de texto: primário={primary_exc}; fallback={fallback_exc}"
                ) from fallback_exc

    def _interpret_backend(
        self,
        backend: str,
        text: str,
        max_tokens: int | None,
        repeat_penalty: float | None,
    ) -> str:
        if backend == "bedrock":
            limit = max_tokens if max_tokens is not None else get_text_max_tokens()
            return self._interpret_bedrock(text, limit)
        if backend == "local":
            limit = get_text_local_max_tokens()
            if self._local_runtime == "llamacpp":
                return self._interpret_llamacpp(text, limit, max_tokens, repeat_penalty)
            return self._interpret_transformers(
                _SYSTEM_PROMPT,
                _USER_PROMPT_TEMPLATE.format(text=text),
                max_tokens if max_tokens is not None else limit,
            )
        raise RuntimeError(f"Backend de texto inválido: {backend}")

    def _interpret_backend_with_prompt(
        self,
        backend: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None,
        repeat_penalty: float | None,
        expect_json_object: bool = True,
    ) -> str:
        if backend == "bedrock":
            limit = max_tokens if max_tokens is not None else get_text_max_tokens()
            try:
                return self._call_bedrock(
                    system_prompt, user_prompt, limit, expect_json_object
                )
            except BedrockAuthError:
                raise
            except Exception as exc:
                raise ValueError(f"Erro na chamada à Bedrock API: {exc}") from exc
        if backend == "local":
            limit = get_text_local_max_tokens()
            if self._local_runtime == "llamacpp":
                return self._interpret_llamacpp_with_prompt(
                    system_prompt, user_prompt, limit, max_tokens, repeat_penalty, expect_json_object
                )
            return self._interpret_transformers(
                system_prompt, user_prompt, max_tokens if max_tokens is not None else limit
            )
        raise RuntimeError(f"Backend de texto inválido: {backend}")

    def _interpret_bedrock(self, text: str, max_tokens: int) -> str:
        try:
            return self._call_bedrock(
                _SYSTEM_PROMPT,
                _USER_PROMPT_TEMPLATE.format(text=text),
                max_tokens,
                True,
            )
        except BedrockAuthError:
            raise
        except Exception as exc:
            raise ValueError(f"Erro na chamada à Bedrock API: {exc}") from exc

    @retry(retry=retry_if_exception_type((BedrockConnectionError, BedrockTimeoutError)), stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
    def _call_bedrock(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        expect_json_object: bool = True,
    ) -> str:
        if self._bedrock_client is None:
            raise RuntimeError("BedrockClient não inicializado.")
        output = self._bedrock_client.process_ai(
            prompt=user_prompt,
            system=system_prompt,
            expect_json=expect_json_object,
            max_tokens=max_tokens,
            temperature=0.1,
        )
        if isinstance(output, (dict, list)):
            result = json.dumps(output, ensure_ascii=False)
        else:
            result = str(output or "")
        logger.info("Bedrock API respondeu: chars=%d", len(result))
        return result

    def _interpret_local(self, text: str, max_tokens: int) -> str:
        user_prompt = _USER_PROMPT_TEMPLATE.format(text=text)
        if self._local_runtime == "llamacpp":
            return self._interpret_llamacpp(_SYSTEM_PROMPT, user_prompt, get_text_local_max_tokens(), max_tokens)
        return self._interpret_transformers(_SYSTEM_PROMPT, user_prompt, max_tokens)

    def _build_llamacpp_prompt(self, system_prompt: str, user_prompt: str) -> str:
        return f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"

    def _interpret_transformers(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        total_started = time.perf_counter()
        prompt = self._tokenizer.apply_chat_template([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}], tokenize=False, add_generation_prompt=True)
        tokenize_started = time.perf_counter()
        inputs = self._tokenizer(prompt, return_tensors="pt")
        tokenize_ms = (time.perf_counter() - tokenize_started) * 1000
        input_tokens = inputs["input_ids"].shape[-1]
        lock_started = time.perf_counter()
        with self._local_lock:
            lock_wait_ms = (time.perf_counter() - lock_started) * 1000
            generation_started = time.perf_counter()
            with torch.inference_mode():
                generated_ids = self._model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, use_cache=True)
            generation_ms = (time.perf_counter() - generation_started) * 1000
        decode_started = time.perf_counter()
        output_ids = generated_ids[0][input_tokens:]
        result = self._tokenizer.decode(output_ids, skip_special_tokens=True)
        decode_ms = (time.perf_counter() - decode_started) * 1000
        self._log_local_metrics(input_tokens, len(output_ids), max_tokens, total_started, tokenize_ms, lock_wait_ms, generation_ms, decode_ms)
        return result

    def _interpret_llamacpp(
        self,
        text: str,
        configured_max_tokens: int,
        manual_max_tokens: int | None,
        repeat_penalty: float | None = None,
    ) -> str:
        return self._interpret_llamacpp_with_prompt(
            _SYSTEM_PROMPT,
            _USER_PROMPT_TEMPLATE.format(text=text),
            configured_max_tokens,
            manual_max_tokens,
            repeat_penalty,
            True,
        )

    def _interpret_llamacpp_with_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        configured_max_tokens: int,
        manual_max_tokens: int | None,
        repeat_penalty: float | None = None,
        expect_json_object: bool = True,
    ) -> str:
        total_started = time.perf_counter()
        prompt = self._build_llamacpp_prompt(system_prompt, user_prompt)
        tokenize_started = time.perf_counter()
        prompt_tokens = self._llama_model.tokenize(prompt.encode("utf-8"), add_bos=False)
        tokenize_ms = (time.perf_counter() - tokenize_started) * 1000
        input_tokens = len(prompt_tokens)
        budget = calculate_token_budget(len(user_prompt), input_tokens, self._local_context_size, configured_max_tokens, manual_max_tokens, get_text_dynamic_tokens())
        effective_repeat_penalty = get_text_local_repeat_penalty(repeat_penalty)
        logger.info("[TextService local] runtime=llamacpp model=%s input_chars=%d input_tokens=%d context_size=%d dynamic_max_tokens=%d configured_max_tokens=%d available_output_tokens=%d effective_max_tokens=%d repeat_penalty=%.2f threads=%d", get_text_local_model(), len(user_prompt), input_tokens, self._local_context_size, budget.dynamic_max_tokens, budget.configured_max_tokens, budget.available_output_tokens, budget.effective_max_tokens, effective_repeat_penalty, get_text_num_threads())
        lock_started = time.perf_counter()
        with self._local_lock:
            lock_wait_ms = (time.perf_counter() - lock_started) * 1000
            generation_started = time.perf_counter()
            completion_kwargs: dict[str, Any] = {
                "prompt": prompt_tokens,
                "max_tokens": budget.effective_max_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "repeat_penalty": effective_repeat_penalty,
            }
            if expect_json_object:
                completion_kwargs["grammar"] = self._json_grammar
            response = self._llama_model.create_completion(**completion_kwargs)
            generation_ms = (time.perf_counter() - generation_started) * 1000
        choice = response["choices"][0]
        result = choice["text"] or ""
        output_tokens = len(self._llama_model.tokenize(result.encode("utf-8"), add_bos=False))
        raw_finish_reason = choice.get("finish_reason", "unknown")
        finish_reason = "eos" if raw_finish_reason in {"stop", "eos"} else "max_tokens" if raw_finish_reason == "length" else raw_finish_reason
        if finish_reason == "max_tokens" and expect_json_object:
            repaired = repair_truncated_json_object(result)
            if repaired is not None:
                logger.warning(
                    "[TextService local] saída atingiu o limite; JSON fechado no último campo completo."
                )
                result = repaired
        self._log_local_metrics(input_tokens, output_tokens, budget.effective_max_tokens, total_started, tokenize_ms, lock_wait_ms, generation_ms, 0.0, context_size=self._local_context_size, available_output_tokens=budget.available_output_tokens, dynamic_max_tokens=budget.dynamic_max_tokens, configured_max_tokens=budget.configured_max_tokens, finish_reason=finish_reason, input_chars=len(user_prompt))
        return result

    def _log_local_metrics(self, input_tokens: int, output_tokens: int, max_tokens: int, total_started: float, tokenize_ms: float, lock_wait_ms: float, generation_ms: float, decode_ms: float, *, context_size: int | None = None, available_output_tokens: int | None = None, dynamic_max_tokens: int | None = None, configured_max_tokens: int | None = None, finish_reason: str = "unknown", input_chars: int | None = None) -> None:
        total_ms = (time.perf_counter() - total_started) * 1000
        tokens_per_second = output_tokens / (generation_ms / 1000) if generation_ms else 0.0
        logger.info("[TextService local] input_chars=%s input_tokens=%d output_tokens=%d context_size=%s available_output_tokens=%s dynamic_max_tokens=%s configured_max_tokens=%s effective_max_tokens=%d tempo_ms=%.1f tokens_por_segundo=%.2f finish_reason=%s tokenizacao_ms=%.1f espera_lock_ms=%.1f geracao_ms=%.1f decode_ms=%.1f", input_chars, input_tokens, output_tokens, context_size, available_output_tokens, dynamic_max_tokens, configured_max_tokens, max_tokens, total_ms, tokens_per_second, finish_reason, tokenize_ms, lock_wait_ms, generation_ms, decode_ms)

    def _is_backend_available(self, backend: str) -> bool:
        if backend == "bedrock":
            return self._bedrock_client is not None
        if backend == "local":
            return self._llama_model is not None if self._local_runtime == "llamacpp" else self._model is not None and self._tokenizer is not None
        return False

    @property
    def is_available(self) -> bool:
        return self._is_backend_available(self._primary_backend) or self._is_backend_available(self._fallback_backend)
