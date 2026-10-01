from __future__ import annotations

from typing import Any

from ..config import BackendConfig
from .base import Backend, Capabilities, NtpResult, option_shares

__all__ = ["Backend", "Capabilities", "NtpResult", "create", "option_shares"]


def create(config: BackendConfig, client: Any = None) -> Backend:
    """The backend a config names; `client` replaces the SDK client, for tests and custom
    transports.
    """
    if config.kind == "openai_compatible":
        from .openai_compatible import OpenAICompatibleBackend

        return OpenAICompatibleBackend(config, client=client)
    if config.kind == "ollama":
        from .ollama import OllamaBackend

        return OllamaBackend(config)
    if config.kind == "anthropic":
        from .anthropic import AnthropicBackend

        return AnthropicBackend(config, client=client)
    if config.kind == "google":
        from .google import GoogleBackend

        return GoogleBackend(config, client=client)
    from .transformers_local import TransformersBackend

    return TransformersBackend(config)
