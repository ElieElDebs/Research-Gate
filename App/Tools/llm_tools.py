"""LLM access: one structured call, for Gemini, Azure OpenAI or a local Ollama server."""

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any, TypeVar

from llama_index.core.prompts import ChatMessage, ChatPromptTemplate
from pydantic import BaseModel, ValidationError

from App.Tools.io_tools import (
    PipelineError,
    RateLimiter,
    safe_message,
    sha256,
    write_atomic,
)

log = logging.getLogger("exploratory.llm")
T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b-instruct"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
# Ollama silently truncates prompts longer than num_ctx, and drops the start (the system prompt)
DEFAULT_OLLAMA_CONTEXT = 32768
# Same budget as StructuredLLM's timeout: the Ollama client would otherwise give up after 30 s
# while the model is still loading into VRAM
CALL_TIMEOUT = 240


class LLMError(PipelineError):
    """The LLM did not give a usable answer."""


class LLMConfigError(LLMError):
    """Invalid key, deployment or model: no other call can succeed."""


def _required(name: str) -> str:
    if value := os.getenv(name, "").strip():
        return value
    raise LLMConfigError(f"Variable d'environnement manquante : {name}")


def make_llm(provider: str) -> tuple[Any, str]:
    """Creates the LlamaIndex LLM of a provider ("gemini", "azure" or "ollama") and its audit name.

    The provider packages are imported here, so only the one in use has to be installed.
    """
    temperature = os.getenv("LLM_TEMPERATURE", "").strip()
    options = {"temperature": float(temperature)} if temperature else {}
    if provider == "gemini":
        from llama_index.llms.google_genai import GoogleGenAI

        key = _required("GEMINI_API_KEY")
        model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
        try:
            return GoogleGenAI(model=model, api_key=key, **options), f"gemini/{model}"
        except Exception as e:  # the constructor checks the model over the network
            raise LLMConfigError(f"Gemini : {safe_message(e)}") from None
    if provider == "azure":
        from llama_index.llms.azure_openai import AzureOpenAI

        model = _required("AZURE_OPENAI_MODEL")
        deployment = _required("AZURE_OPENAI_DEPLOYMENT")
        llm = AzureOpenAI(
            model=model,
            deployment_name=deployment,
            api_key=_required("AZURE_OPENAI_API_KEY"),
            azure_endpoint=_required("AZURE_OPENAI_ENDPOINT"),
            api_version=_required("AZURE_OPENAI_API_VERSION"),
            max_retries=0,  # retries are handled, and counted, by StructuredLLM
            timeout=600,
            **options,
        )
        return llm, f"azure/{deployment}/{model}"
    if provider == "ollama":
        from llama_index.llms.ollama import Ollama

        model = os.getenv("OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODEL
        base_url = os.getenv("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_URL
        try:
            llm = Ollama(
                model=model,
                base_url=base_url,
                context_window=int(
                    os.getenv("OLLAMA_CONTEXT_WINDOW", "").strip()
                    or DEFAULT_OLLAMA_CONTEXT
                ),
                request_timeout=CALL_TIMEOUT,
                **options,
            )
            llm.client.show(model)  # local check: server reachable and model pulled
        except Exception as e:
            raise LLMConfigError(
                f"Ollama ({base_url}, modèle {model}) : {safe_message(e)}. "
                f"Lancer `ollama serve` puis `ollama pull {model}`."
            ) from None
        return llm, f"ollama/{model}"
    raise LLMConfigError(
        f"LLM_PROVIDER inconnu : {provider!r} (gemini, azure ou ollama)"
    )


class StructuredLLM:
    """Structured calls with a disk cache, rate limiting, timeout and retries."""

    def __init__(
        self,
        llm: Any,
        model_name: str,
        cache_dir: Path,
        concurrency: int = 3,
        requests_per_minute: int = 10,
        attempts: int = 4,
        timeout: float = CALL_TIMEOUT,
        backoff: float = 5,
    ):
        self.llm = llm
        self.model_name = model_name
        self.cache_dir = cache_dir / "llm"
        self.attempts = attempts
        self.timeout = timeout
        self.backoff = backoff
        self._slots = asyncio.Semaphore(concurrency)
        self._limiter = RateLimiter(60 / requests_per_minute)

    async def _call(self, schema: type[T], system: str, user: str) -> T:
        # The texts are passed as variables: their braces are not interpreted
        prompt = ChatPromptTemplate(
            [
                ChatMessage(role="system", content="{system}"),
                ChatMessage(role="user", content="{user}"),
            ]
        )
        result = await asyncio.wait_for(
            self.llm.astructured_predict(schema, prompt, system=system, user=user),
            self.timeout,
        )
        # Validated again: some integrations return a string or an unvalidated object
        return schema.model_validate(
            result.model_dump() if isinstance(result, BaseModel) else result
        )

    async def extract(
        self, schema: type[T], system: str, user: str, prompt_version: str
    ) -> tuple[T, int, bool]:
        """Returns `(answer, retries, cached)`.

        Raises:
            LLMConfigError: If the credentials or the model are refused.
            LLMError: If every attempt failed.
        """
        key = sha256(
            json.dumps(
                [
                    self.model_name,
                    prompt_version,
                    schema.__name__,
                    schema.model_json_schema(),
                    system,
                    user,
                ]
            )
        )
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return schema.model_validate_json(path.read_bytes()), 0, True

        reason, correction = "", ""
        for attempt in range(self.attempts):
            delay = self.backoff * 2**attempt
            try:
                async with self._slots:
                    await asyncio.to_thread(self._limiter.wait)
                    answer = await self._call(schema, system, user + correction)
                write_atomic(path, answer.model_dump_json())
                return answer, attempt, False
            except ValidationError as e:
                details = "; ".join(
                    f"{'.'.join(map(str, x['loc']))}: {x['msg']}"
                    for x in e.errors()[:5]
                )
                reason, delay = f"JSON invalide : {details}", 0
                correction = (
                    f"\n\nYour previous answer was rejected ({details}). "
                    "Answer again, following the schema."
                )
            except Exception as e:  # each provider has its own exception types
                reason = safe_message(e)
                code = getattr(e, "code", None) or getattr(e, "status_code", None)
                if code in (401, 403, 404) or "api key not valid" in str(e).lower():
                    raise LLMConfigError(reason) from None
                if code == 400:
                    raise LLMError(reason) from None
            if attempt + 1 < self.attempts:
                log.warning(
                    "Appel LLM à refaire (%d/%d) : %s",
                    attempt + 1,
                    self.attempts,
                    reason,
                )
                await asyncio.sleep(delay)
        raise LLMError(f"{reason} (après {self.attempts} tentatives)")
