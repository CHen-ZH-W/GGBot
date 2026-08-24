"""Configuration system for ggbot.

Supports:
- JSON config file at ~/.ggbot/config.json
- Config sections: agents, providers, tools, channels, api, gateway, research
- camelCase and snake_case field names
- ${ENV_VAR} environment variable substitution
- Automatic workspace directory creation
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CONFIG_DIR = Path.home() / ".ggbot"
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "config.json"
DEFAULT_WORKSPACE = DEFAULT_CONFIG_DIR / "workspace"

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
    system_prompt: str = Field(
        default=(
            "You are ggbot, a local research-oriented personal AI assistant. "
            "Help with papers, notes, retrieval, monitoring, and careful analysis. "
            "回答用中文。不要展示内部思考过程，只输出结论、依据和必要说明。"
        ),
        alias="systemPrompt",
    )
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


class ToolConfig(BaseModel):
    """Tool system configuration."""

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
    )

    enabled: list[str] = Field(default_factory=lambda: ["file", "shell"])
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
        default_factory=lambda: [ProviderConfig()],
    )
    tools: ToolConfig = Field(default_factory=ToolConfig)
    channels: ChannelConfig = Field(default_factory=ChannelConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)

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
            return ProviderConfig()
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
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH

    if not config_path.exists():
        return GGBotConfig()

    with open(config_path, encoding="utf-8") as f:
        raw = json.load(f)

    # Substitute environment variables before Pydantic validation
    substituted = _substitute_env_vars(raw)
    return GGBotConfig.model_validate(substituted)


def save_config(config: GGBotConfig, path: str | Path | None = None) -> Path:
    """Save configuration to a JSON file.

    Creates parent directories if needed.
    Returns the path written.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    config_path.parent.mkdir(parents=True, exist_ok=True)

    # Dump with snake_case keys for consistency on disk
    data = config.model_dump(by_alias=False, exclude_none=False)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return config_path


# ---------------------------------------------------------------------------
# Starter config helper
# ---------------------------------------------------------------------------


def generate_default_config() -> GGBotConfig:
    """Return a fresh default configuration instance."""
    return GGBotConfig()


def write_default_config(config_path: str | Path | None = None) -> Path:
    """Write a default config file for the user.

    Creates ~/.ggbot/config.json (or the specified path) with defaults.
    Prompts interactively for the provider API key if stdin is a tty.
    Returns the path written.
    """
    target = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    config = generate_default_config()

    # Interactive prompt for API key if terminal
    if os.isatty(0):
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            try:
                api_key = input(
                    "Enter your LLM API key (or set OPENROUTER_API_KEY env var): "
                ).strip()
            except EOFError:
                api_key = ""
        if api_key:
            if config.providers:
                config.providers[0].api_key = api_key
            else:
                config.providers.append(ProviderConfig(api_key=api_key))

    written = save_config(config, target)
    return written
