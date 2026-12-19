"""Configuration system for ggbot.

Supports:
- JSON config file at ~/.ggbot/config.json
- Config sections: agents, providers, tools, channels, api, gateway, research
- camelCase and snake_case field names
- ${ENV_VAR} environment variable substitution
- Automatic workspace directory creation
"""

from __future__ import annotations

import getpass
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel

from ggbot import deepseek

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CONFIG_DIR = Path.home() / ".ggbot"
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "config.json"
DEFAULT_WORKSPACE = DEFAULT_CONFIG_DIR / "workspace"
DEFAULT_MODELS_DIR = DEFAULT_CONFIG_DIR / "models"

ENV_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}")

# ---------------------------------------------------------------------------
# Sub-config models (six sections)
# ---------------------------------------------------------------------------


class AgentConfig(BaseModel):
    """Agent behavior configuration."""

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
    )

    name: str = "default"
    max_iterations: int = Field(default=10, alias="maxIterations")
    temperature: float = 0.7
    title_model: str | None = Field(default=None, alias="titleModel")
    title_max_tokens: int | None = Field(default=None, alias="titleMaxTokens")
    title_initial_delay_seconds: float = Field(default=0.0, alias="titleInitialDelaySeconds")
    title_timeout_seconds: float | None = Field(default=None, alias="titleTimeoutSeconds")
    title_retry_timeout_seconds: float | None = Field(
        default=None,
        alias="titleRetryTimeoutSeconds",
    )
    title_empty_retry_seconds: float = Field(default=300.0, alias="titleEmptyRetrySeconds")


class ProviderConfig(BaseModel):
    """LLM provider configuration."""

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
    )

    name: str = "openai"
    api_key: str | None = Field(
        default_factory=lambda: os.environ.get("OPENAI_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY"),
        alias="apiKey",
    )
    base_url: str | None = Field(default=None, alias="baseUrl")
    model: str = "gpt-4o-mini"
    timeout: int = 60
    thinking: Literal["enabled", "disabled"] | None = None
    reasoning_effort: Literal["low", "high", "max"] | None = None

    @field_validator("thinking", mode="before")
    @classmethod
    def read_thinking_mode(cls, value: Any) -> Any:
        if isinstance(value, dict) and "type" in value:
            return value["type"]
        return value

    @model_validator(mode="after")
    def resolve_deepseek(self) -> "ProviderConfig":
        if self.name.lower() == "deepseek" and self.base_url is None:
            self.base_url = deepseek.BASE_URL
        official = deepseek.official(self.base_url)
        if (official or self.name.lower() == "deepseek") and "api_key" not in self.model_fields_set:
            # Never inherit a credential from an unrelated provider.
            self.api_key = None
        if not official:
            return self
        if "model" not in self.model_fields_set:
            self.model = deepseek.FLASH
        if self.thinking is None:
            self.thinking = "disabled" if self.model == "deepseek-chat" else "enabled"
        self.model = deepseek.canonical(self.model)
        self.reasoning_effort = self.reasoning_effort or deepseek.DEFAULT_EFFORT
        return self

    def model_id(self, model: str) -> str:
        return deepseek.canonical(model) if deepseek.official(self.base_url) else model

    @property
    def model_ids(self) -> list[str]:
        ids = [self.model_id(self.model)]
        if deepseek.official(self.base_url):
            ids.extend(key for key in deepseek.MODELS if key not in ids)
        return ids

    def model_catalog(self) -> list[dict[str, Any]]:
        return [
            deepseek.describe(model)
            if deepseek.official(self.base_url) and model in deepseek.MODELS
            else {"id": model, "owned_by": self.name}
            for model in self.model_ids
        ]


def default_chat_provider() -> ProviderConfig:
    # Resolve the DeepSeek credential at request setup, never from another provider.
    return ProviderConfig(name="deepseek", api_key=None)


class ToolConfig(BaseModel):
    """Tool system configuration."""

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
    )

    enabled: list[str] = Field(default_factory=lambda: ["file", "shell", "web"])
    workspace: str | None = Field(default=None, alias="workspace")
    shell_allowlist: list[str] = Field(
        default_factory=list,
        alias="shellAllowlist",
    )
    shell_blocklist: list[str] = Field(
        default_factory=lambda: [
            "rm -rf /",
            "mkfs",
            "dd if=/dev/zero",
            ":(){ :|:& };:",
        ],
        alias="shellBlocklist",
    )
    mcp_servers: list[dict[str, Any]] = Field(
        default_factory=list,
        alias="mcpServers",
    )


class ChannelConfig(BaseModel):
    """Channel configuration.

    WebUI is the only supported user-facing entry point. The lower-level
    channel abstractions remain in the runtime for routing and tests.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
    )

    enabled: list[str] = Field(default_factory=lambda: ["webui"])
    cli_color: bool = Field(default=True, alias="cliColor")
    websocket_port: int = Field(default=8765, alias="websocketPort")
    websocket_send_timeout_seconds: float = Field(
        default=1.0,
        alias="websocketSendTimeoutSeconds",
    )
    http_port: int = Field(default=8080, alias="httpPort")
    allowed_channels: list[str] = Field(
        default_factory=lambda: ["webui", "api"],
        alias="allowedChannels",
    )


class ApiConfig(BaseModel):
    """API server configuration."""

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
    )

    host: str = "127.0.0.1"
    port: int = 8080
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000"],
        alias="corsOrigins",
    )
    auth_token: str | None = Field(default=None, alias="authToken")
    allowed_hosts: list[str] = Field(default_factory=list, alias="allowedHosts")


class ResearchConfig(BaseModel):
    """Research assistant configuration."""

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
    )

    enabled: bool = True
    profile_path: str | None = Field(default=None, alias="profilePath")
    papers_path: str | None = Field(default=None, alias="papersPath")
    timezone: str = Field(default="local", alias="timezone")
    watcher_interval_hours: int = Field(default=24, alias="watcherIntervalHours")
    max_watcher_items: int = Field(default=50, alias="maxWatcherItems")
    retrieval_mode: str = Field(default="hybrid", alias="retrievalMode")
    chunk_size: int = Field(default=1000, alias="chunkSize")
    chunk_overlap: int = Field(default=200, alias="chunkOverlap")
    embedding_provider: str = Field(default="bge_m3", alias="embeddingProvider")
    embedding_model: str = Field(default="BAAI/bge-m3", alias="embeddingModel")
    embedding_cache_path: str | None = Field(default=None, alias="embeddingCachePath")
    embedding_api_key: str | None = Field(default=None, alias="embeddingApiKey")
    embedding_base_url: str | None = Field(default=None, alias="embeddingBaseUrl")
    embedding_dimensions: int = Field(default=1024, alias="embeddingDimensions")
    embedding_timeout: int = Field(default=60, alias="embeddingTimeout")
    vector_store_provider: str = Field(default="chroma", alias="vectorStoreProvider")
    vector_store_path: str | None = Field(default=None, alias="vectorStorePath")
    rerank_method: str = Field(default="none", alias="rerankMethod")
    rerank_top_k: int = Field(default=20, alias="rerankTopK")
    pdf_parser: Literal["mineru", "legacy"] = "mineru"
    structured_chunk_tokens: int = Field(default=512, ge=32)
    structured_overlap_tokens: int = Field(default=128, ge=0)
    document_processing_python: str | None = None
    mineru_pipeline_path: str | None = None
    mineru_device: Literal["auto", "gpu", "cpu"] = "auto"
    mineru_vulkan_wrapper: str | None = None
    structured_tokenizer_path: str | None = None
    colpali_enabled: bool = True
    colpali_model: str = "vidore/colpali-v1.3-hf"
    colpali_revision: str = "133a9eb02947310513f52f8f0d39d622e0eab8dc"
    colpali_device: str = "auto"
    multimodal_enabled: bool = Field(default=False, alias="multimodalEnabled")
    image_caption_model: str | None = Field(default=None, alias="imageCaptionModel")
    metadata_model_enabled: bool = Field(default=True, alias="metadataModelEnabled")
    metadata_model: str | None = Field(default=None, alias="metadataModel")
    metadata_preview_chars: int = Field(default=4000, alias="metadataPreviewChars")
    conversation_memory_enabled: bool = Field(
        default=True,
        alias="conversationMemoryEnabled",
    )
    conversation_memory_model: str | None = Field(
        default=None,
        alias="conversationMemoryModel",
    )
    conversation_memory_recent_messages: int = Field(
        default=12,
        alias="conversationMemoryRecentMessages",
    )
    conversation_memory_max_source_chars: int = Field(
        default=16000,
        alias="conversationMemoryMaxSourceChars",
    )
    conversation_memory_max_items: int = Field(
        default=6,
        alias="conversationMemoryMaxItems",
    )
    conversation_memory_min_source_chars: int = Field(
        default=80,
        alias="conversationMemoryMinSourceChars",
    )
    pdf_parse_model_enabled: bool = Field(default=False, alias="pdfParseModelEnabled")
    pdf_parse_max_chars: int = Field(default=60000, alias="pdfParseMaxChars")
    paper_batch_prepare_concurrency: int = Field(default=4, alias="paperBatchPrepareConcurrency")
    paper_batch_metadata_concurrency: int = Field(default=1, alias="paperBatchMetadataConcurrency")
    paper_batch_index_concurrency: int = Field(default=1, alias="paperBatchIndexConcurrency")
    background_max_attempts: int = Field(default=3, alias="backgroundMaxAttempts")
    background_retry_base_seconds: float = Field(
        default=15.0,
        alias="backgroundRetryBaseSeconds",
    )
    background_retry_max_seconds: float = Field(
        default=300.0,
        alias="backgroundRetryMaxSeconds",
    )

    @model_validator(mode="after")
    def validate_structured_overlap(self) -> "ResearchConfig":
        if self.structured_overlap_tokens >= self.structured_chunk_tokens:
            # Older configurations could set a small chunk size and inherit 32.
            if "structured_overlap_tokens" not in self.model_fields_set and self.structured_chunk_tokens > 32:
                self.structured_overlap_tokens = 32
            else:
                raise ValueError("structuredOverlapTokens must be smaller than structuredChunkTokens")
        return self


class GatewayConfig(BaseModel):
    """Gateway / security configuration."""

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
    )

    rate_limit_rpm: int = Field(default=60, alias="rateLimitRpm")
    max_message_length: int = Field(default=10000, alias="maxMessageLength")
    ssrf_protection: bool = Field(default=True, alias="ssrfProtection")
    blocked_ips: list[str] = Field(default_factory=list, alias="blockedIps")
    context_budget: int = Field(default=200000, alias="contextBudget")
    # Provider hard cap used to make legacy 200k contextBudget configurations
    # safe.  Raise this explicitly only when the selected model supports it.
    provider_context_tokens: int = Field(
        default=65536,
        alias="providerContextTokens",
    )
    keep_recent_tokens: int = Field(default=20000, alias="keepRecentTokens")
    buffer_ratio: float = Field(default=0.85, alias="bufferRatio")

    @property
    def effective_context_budget(self) -> int:
        """Return the single token budget used by compaction and trimming."""
        return max(1, min(self.context_budget, self.provider_context_tokens))


# ---------------------------------------------------------------------------
# Root config model
# ---------------------------------------------------------------------------


class GGBotConfig(BaseModel):
    """Root configuration for ggbot."""

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
    )

    agents: AgentConfig = Field(default_factory=AgentConfig)
    providers: list[ProviderConfig] = Field(
        default_factory=lambda: [default_chat_provider()],
    )
    tools: ToolConfig = Field(default_factory=ToolConfig)
    channels: ChannelConfig = Field(default_factory=ChannelConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)

    @model_validator(mode="after")
    def apply_model_window(self) -> "GGBotConfig":
        if ("provider_context_tokens" not in self.gateway.model_fields_set
                and self.providers and all(
                    deepseek.official(p.base_url) and p.model in deepseek.MODELS
                    for p in self.providers
                )):
            self.gateway.provider_context_tokens = deepseek.CONTEXT_WINDOW
        return self

    # Computed property for workspace path
    @property
    def workspace_path(self) -> Path:
        """Return the resolved workspace directory path.

        Uses tools.workspace if set, otherwise falls back to ~/.ggbot/workspace.
        Automatically creates the directory if it doesn't exist.
        """
        raw = self.tools.workspace
        if raw:
            path = Path(raw).expanduser().resolve()
        else:
            path = DEFAULT_WORKSPACE
        path.mkdir(parents=True, exist_ok=True)
        return path

    # Convenience accessors
    @property
    def default_provider(self) -> ProviderConfig:
        """Return the first provider as the default."""
        if not self.providers:
            return default_chat_provider()
        return self.providers[0]

    @property
    def default_agent(self) -> AgentConfig:
        """Return the default agent configuration."""
        return self.agents


# ---------------------------------------------------------------------------
# Environment variable substitution
# ---------------------------------------------------------------------------


def _substitute_env_vars(value: Any) -> Any:
    """Recursively substitute ${ENV_VAR} patterns in strings and dicts/lists."""
    if isinstance(value, str):
        return ENV_VAR_PATTERN.sub(
            lambda m: os.environ.get(m.group(1), m.group(0)),
            value,
        )
    if isinstance(value, dict):
        return {k: _substitute_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_env_vars(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# Loader / saver
# ---------------------------------------------------------------------------


def load_config(path: str | Path | None = None) -> GGBotConfig:
    """Load configuration from a JSON file.

    If *path* is None, uses ~/.ggbot/config.json.
    If the file doesn't exist, returns default configuration.
    """
    config_path = Path(path).expanduser() if path else DEFAULT_CONFIG_PATH

    if not config_path.exists():
        return generate_default_config()

    with open(config_path, encoding="utf-8") as f:
        raw = json.load(f)

    # Substitute environment variables before Pydantic validation
    substituted = _substitute_env_vars(raw)
    return GGBotConfig.model_validate(substituted)


def _write_config(path: Path, data: dict[str, Any], *, overwrite: bool) -> Path:
    """Publish a complete, owner-only file. A concurrent first launch must not overwrite it."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".ggbot-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        if overwrite:
            os.replace(name, path)
        else:
            os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    return path


def save_config(config: GGBotConfig, path: str | Path | None = None) -> Path:
    """Save every setting, including custom options outside the starter file."""
    target = Path(path).expanduser() if path else DEFAULT_CONFIG_PATH
    return _write_config(target, config.model_dump(), overwrite=True)


# ---------------------------------------------------------------------------
# Starter config helper
# ---------------------------------------------------------------------------


def generate_default_config() -> GGBotConfig:
    """Return a fresh default configuration instance."""
    return GGBotConfig()


def _starter_settings(config: GGBotConfig) -> dict[str, Any]:
    """Expose everyday controls without freezing every compatibility option on disk."""
    return config.model_dump(include={
        "providers": {"__all__": {
            "name", "model", "base_url", "api_key", "thinking", "reasoning_effort",
        }},
        "agents": {"max_iterations", "temperature"},
        "tools": {"workspace", "enabled"},
        "api": {"host", "port"},
        "research": {
            "enabled", "pdf_parser", "document_processing_python",
            "structured_chunk_tokens", "structured_overlap_tokens",
            "colpali_enabled", "colpali_model",
            "embedding_provider", "embedding_model", "embedding_dimensions",
            "vector_store_provider", "retrieval_mode", "rerank_method",
            "conversation_memory_enabled",
        },
    })


def write_default_config(
    config_path: str | Path | None = None, *, overwrite: bool = False,
) -> Path:
    """Create the same portable research configuration for setup and first launch."""
    target = Path(config_path).expanduser() if config_path else DEFAULT_CONFIG_PATH
    if not overwrite and target.exists():
        raise FileExistsError(target)
    config = generate_default_config()
    if os.isatty(0) and not os.environ.get("DEEPSEEK_API_KEY"):
        try:
            key = getpass.getpass(
                "DeepSeek API key (saved in the config, Enter to skip): "
            ).strip()
        except EOFError:
            key = ""
        config.default_provider.api_key = key or None
    return _write_config(target, _starter_settings(config), overwrite=overwrite)
