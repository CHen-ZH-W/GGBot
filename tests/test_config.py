"""Tests for ggbot.config"""

from __future__ import annotations

import json

import pytest

from ggbot.config import (
    AgentConfig,
    ApiConfig,
    ChannelConfig,
    GatewayConfig,
    GGBotConfig,
    ProviderConfig,
    ToolConfig,
    _substitute_env_vars,
    generate_default_config,
    load_config,
    save_config,
    write_default_config,
)
from ggbot.cli import _resolve_title_model
from ggbot.research.rag.embeddings import (
    LocalHashEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    SentenceTransformersEmbeddingProvider,
    create_embedding_provider,
)

# ---------------------------------------------------------------------------
# Default config tests
# ---------------------------------------------------------------------------


class TestDefaultConfig:
    def test_explicit_semantic_rag_configuration_is_preserved(self):
        cfg = GGBotConfig.model_validate({"research": {
            "embeddingProvider": "bge_m3",
            "embeddingModel": "custom/model",
            "embeddingDimensions": 1024,
            "vectorStoreProvider": "chroma",
            "vectorStorePath": "indexes/custom",
        }})
        assert cfg.research.embedding_provider == "bge_m3"
        assert cfg.research.embedding_model == "custom/model"
        assert cfg.research.embedding_dimensions == 1024
        assert cfg.research.vector_store_provider == "chroma"
        assert cfg.research.vector_store_path == "indexes/custom"

    def test_default_config_values(self):
        cfg = generate_default_config()
        assert cfg.agents.name == "default"
        assert cfg.agents.max_iterations == 10
        assert cfg.agents.temperature == 0.7
        assert cfg.agents.title_initial_delay_seconds == 0.0
        assert cfg.agents.title_max_tokens is None
        assert cfg.agents.title_timeout_seconds is None
        assert cfg.agents.title_retry_timeout_seconds is None
        assert len(cfg.providers) == 1
        assert cfg.providers[0].name == "deepseek"
        assert cfg.providers[0].model == "deepseek-flash"
        assert cfg.providers[0].thinking == "enabled"
        assert cfg.providers[0].reasoning_effort == "high"
        assert cfg.tools.enabled == ["file", "shell", "web"]
        assert cfg.channels.enabled == ["webui"]
        assert cfg.channels.websocket_send_timeout_seconds == 1.0
        assert cfg.api.host == "127.0.0.1"
        assert cfg.gateway.ssrf_protection is True
        assert cfg.gateway.context_budget == 200000
        assert cfg.gateway.provider_context_tokens == 1_048_576
        assert cfg.gateway.effective_context_budget == 200_000
        assert cfg.gateway.keep_recent_tokens == 20000
        assert cfg.gateway.buffer_ratio == 0.85
        assert cfg.research.timezone == "local"
        assert cfg.research.embedding_provider == "bge_m3"
        assert cfg.research.embedding_model == "BAAI/bge-m3"
        assert cfg.research.embedding_cache_path is None
        assert cfg.research.embedding_dimensions == 1024
        assert cfg.research.vector_store_provider == "chroma"
        assert cfg.research.pdf_parser == "mineru"
        assert cfg.research.colpali_enabled
        assert (cfg.research.structured_chunk_tokens, cfg.research.structured_overlap_tokens) == (512, 128)
        assert cfg.research.vector_store_path is None
        assert cfg.research.chunk_size == 1000
        assert cfg.research.chunk_overlap == 200
        assert cfg.research.metadata_model_enabled is True
        assert cfg.research.metadata_model is None
        assert cfg.research.metadata_preview_chars == 4000
        assert cfg.research.conversation_memory_enabled is True
        assert cfg.research.conversation_memory_model is None
        assert cfg.research.conversation_memory_recent_messages == 12
        assert cfg.research.conversation_memory_max_source_chars == 16000
        assert cfg.research.conversation_memory_max_items == 6
        assert cfg.research.conversation_memory_min_source_chars == 80
        assert cfg.research.multimodal_enabled is False
        assert cfg.research.pdf_parse_model_enabled is False
        assert cfg.research.pdf_parse_max_chars == 60000
        assert cfg.research.paper_batch_prepare_concurrency == 4
        assert cfg.research.paper_batch_metadata_concurrency == 1
        assert cfg.research.paper_batch_index_concurrency == 1

    def test_bge_m3_embedding_provider_config(self):
        cfg = generate_default_config()
        cfg.research.embedding_provider = "bge_m3"

        provider = create_embedding_provider(cfg)

        assert isinstance(provider, SentenceTransformersEmbeddingProvider)
        assert provider.model_name == "BAAI/bge-m3"
        assert provider.cache_folder is None

    def test_bge_m3_embedding_provider_uses_cache_path(self, tmp_path):
        cfg = generate_default_config()
        cfg.research.embedding_provider = "bge_m3"
        cache_path = tmp_path / "models" / "huggingface"
        cfg.research.embedding_cache_path = str(cache_path)

        provider = create_embedding_provider(cfg)

        assert isinstance(provider, SentenceTransformersEmbeddingProvider)
        assert provider.cache_folder == str(cache_path)

    def test_openai_compatible_embedding_provider_config(self):
        cfg = generate_default_config()
        cfg.research.embedding_provider = "openai"
        cfg.research.embedding_model = "text-embedding-3-large"
        cfg.research.embedding_api_key = "sk-test"
        cfg.research.embedding_base_url = "https://api.example.test/v1"

        provider = create_embedding_provider(cfg)

        assert isinstance(provider, OpenAICompatibleEmbeddingProvider)
        assert provider.model == "text-embedding-3-large"
        assert provider.api_key == "sk-test"
        assert provider.base_url == "https://api.example.test/v1"

    def test_openai_embedding_provider_uses_openai_default_model(self):
        cfg = generate_default_config()
        cfg.research.embedding_provider = "openai"

        provider = create_embedding_provider(cfg)

        assert isinstance(provider, OpenAICompatibleEmbeddingProvider)
        assert provider.model == "text-embedding-3-small"

    def test_local_hash_embedding_provider_config(self):
        cfg = generate_default_config()
        cfg.research.embedding_provider = "local_hash"
        cfg.research.embedding_dimensions = 128

        provider = create_embedding_provider(cfg)

        assert isinstance(provider, LocalHashEmbeddingProvider)
        assert provider.dimensions == 128

    def test_rejects_unknown_embedding_provider(self):
        cfg = generate_default_config()
        cfg.research.embedding_provider = "unknown"

        with pytest.raises(ValueError, match="Unsupported"):
            create_embedding_provider(cfg)

    def test_default_provider_accessor(self):
        cfg = generate_default_config()
        dp = cfg.default_provider
        assert dp.name == "deepseek"

    def test_default_agent_accessor(self):
        cfg = generate_default_config()
        da = cfg.default_agent
        assert da.name == "default"

    def test_reasoning_main_model_uses_fast_deepseek_title_model(self):
        cfg = generate_default_config()
        cfg.providers[0].model = "deepseek-reasoner"

        assert _resolve_title_model(cfg) == "deepseek-flash"

        cfg.agents.title_model = "my-fast-title-model"
        assert _resolve_title_model(cfg) == "my-fast-title-model"


# ---------------------------------------------------------------------------
# Environment variable substitution
# ---------------------------------------------------------------------------


class TestEnvSubstitution:
    def test_substitutes_env_var(self, monkeypatch):
        monkeypatch.setenv("TEST_API_KEY", "secret123")
        result = _substitute_env_vars("Bearer ${TEST_API_KEY}")
        assert result == "Bearer secret123"

    def test_leaves_unset_var_intact(self):
        result = _substitute_env_vars("key: ${NONEXISTENT_VAR_XYZ}")
        assert result == "key: ${NONEXISTENT_VAR_XYZ}"

    def test_substitutes_in_dict(self, monkeypatch):
        monkeypatch.setenv("MY_KEY", "myvalue")
        raw = {"apiKey": "${MY_KEY}", "other": "static"}
        result = _substitute_env_vars(raw)
        assert result == {"apiKey": "myvalue", "other": "static"}

    def test_substitutes_in_nested_structure(self, monkeypatch):
        monkeypatch.setenv("A", "1")
        monkeypatch.setenv("B", "2")
        raw = {
            "providers": [{"apiKey": "${A}"}],
            "tools": {"workspace": "${B}"},
        }
        result = _substitute_env_vars(raw)
        assert result["providers"][0]["apiKey"] == "1"
        assert result["tools"]["workspace"] == "2"

    def test_load_config_substitutes_env_vars(self, monkeypatch, tmp_path):
        monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-secret")
        config_file = tmp_path / "config.json"
        config_file.write_text(
            json.dumps(
                {
                    "providers": [
                        {
                            "name": "openrouter",
                            "apiKey": "${OPENROUTER_API_KEY}",
                            "model": "gpt-4o",
                        }
                    ]
                }
            )
        )
        cfg = load_config(config_file)
        assert cfg.providers[0].api_key == "openrouter-secret"


# ---------------------------------------------------------------------------
# camelCase / snake_case support
# ---------------------------------------------------------------------------


class TestCaseSupport:
    def test_snake_case_input(self):
        raw = {
            "agents": {"name": "test", "title_model": "title-model", "max_iterations": 5}
        }
        cfg = GGBotConfig.model_validate(raw)
        assert cfg.agents.max_iterations == 5
        assert cfg.agents.title_model == "title-model"

    def test_camel_case_input(self):
        raw = {
            "agents": {"name": "test", "titleModel": "title-model", "maxIterations": 5}
        }
        cfg = GGBotConfig.model_validate(raw)
        assert cfg.agents.max_iterations == 5
        assert cfg.agents.title_model == "title-model"

    def test_mixed_case_input(self):
        raw = {
            "tools": {
                "enabled": ["file"],
                "shellAllowlist": ["ls"],
                "shell_blocklist": ["rm"],
            }
        }
        cfg = GGBotConfig.model_validate(raw)
        assert cfg.tools.shell_allowlist == ["ls"]
        assert cfg.tools.shell_blocklist == ["rm"]

    def test_small_explicit_chunk_size_retains_compatible_implicit_overlap(self):
        research = GGBotConfig.model_validate({"research": {"structuredChunkTokens": 64}}).research
        assert (research.structured_chunk_tokens, research.structured_overlap_tokens) == (64, 32)
        with pytest.raises(ValueError, match="structuredOverlapTokens"):
            GGBotConfig.model_validate({"research": {"structuredChunkTokens": 64, "structuredOverlapTokens": 128}})

    def test_provider_context_cap_bounds_legacy_context_budget(self):
        cfg = GGBotConfig.model_validate(
            {
                "gateway": {
                    "contextBudget": 200000,
                    "providerContextTokens": 64000,
                }
            }
        )

        assert cfg.gateway.effective_context_budget == 64000


# ---------------------------------------------------------------------------
# Workspace path
# ---------------------------------------------------------------------------


class TestWorkspacePath:
    def test_default_workspace_created(self, tmp_path, monkeypatch):
        # Override DEFAULT_WORKSPACE to tmp_path
        monkeypatch.setattr(
            "ggbot.config.DEFAULT_WORKSPACE", tmp_path / "workspace"
        )
        cfg = generate_default_config()
        ws = cfg.workspace_path
        assert ws.exists()
        assert ws.is_dir()

    def test_custom_workspace_created(self, tmp_path):
        custom = tmp_path / "my_workspace"
        cfg = generate_default_config()
        cfg.tools.workspace = str(custom)
        ws = cfg.workspace_path
        assert ws == custom.resolve()
        assert ws.exists()
        assert ws.is_dir()

    def test_custom_workspace_expands_tilde(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "home"
        monkeypatch.setenv("HOME", str(fake_home))
        cfg = generate_default_config()
        cfg.tools.workspace = "~/ggbot_ws"
        ws = cfg.workspace_path
        assert str(ws) == str(fake_home / "ggbot_ws")
        assert ws.exists()


# ---------------------------------------------------------------------------
# Load / Save roundtrip
# ---------------------------------------------------------------------------


class TestLoadSave:
    def test_save_and_load_roundtrip(self, tmp_path):
        config_file = tmp_path / "config.json"
        cfg = generate_default_config()
        cfg.agents.name = "test-agent"
        cfg.providers[0].api_key = "sk-test"
        save_config(cfg, config_file)

        loaded = load_config(config_file)
        assert loaded.agents.name == "test-agent"
        assert loaded.providers[0].api_key == "sk-test"

    def test_load_missing_file_returns_defaults(self, tmp_path):
        missing = tmp_path / "nonexistent.json"
        cfg = load_config(missing)
        assert cfg.agents.name == "default"
        assert len(cfg.providers) == 1

    def test_saved_file_has_snake_case_keys(self, tmp_path):
        config_file = tmp_path / "config.json"
        cfg = generate_default_config()
        save_config(cfg, config_file)

        with open(config_file, encoding="utf-8") as f:
            raw = json.load(f)

        # Keys should be snake_case on disk
        assert "max_iterations" in raw["agents"]
        assert "api_key" in raw["providers"][0]


# ---------------------------------------------------------------------------
# Starter config file
# ---------------------------------------------------------------------------


class TestWriteDefaultConfig:
    def test_starter_is_portable_and_matches_effective_defaults(self, tmp_path, monkeypatch):
        monkeypatch.setattr("ggbot.config.os.isatty", lambda fd: False)
        target = write_default_config(tmp_path / "config.json")
        data = json.loads(target.read_text())
        assert load_config(target) == generate_default_config()
        assert data["tools"]["enabled"] == ["file", "shell", "web"]
        research = data["research"]
        assert research["pdf_parser"] == "mineru"
        assert research["colpali_enabled"] is True
        assert research["embedding_provider"] == "bge_m3"
        assert research["embedding_model"] == "BAAI/bge-m3"
        assert research["vector_store_provider"] == "chroma"
        assert research["retrieval_mode"] == "hybrid"
        assert research["structured_chunk_tokens"] == 512
        assert research["structured_overlap_tokens"] == 128
        assert research["conversation_memory_enabled"] is True
        assert {"chunk_size", "chunk_overlap", "multimodal_enabled"}.isdisjoint(research)
        assert "workspace/multimodal" not in target.read_text()
        assert "snapshots/" not in target.read_text()

    def test_concurrent_initialization_does_not_replace_a_new_config(self, tmp_path, monkeypatch):
        target = tmp_path / "config.json"
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.setattr("ggbot.config.os.isatty", lambda fd: True)

        def concurrent_writer(prompt):
            target.write_text('{"api":{"port":9010}}')
            return "discard-me"

        monkeypatch.setattr("ggbot.config.getpass.getpass", concurrent_writer)
        with pytest.raises(FileExistsError):
            write_default_config(target)
        assert load_config(target).api.port == 9010
        assert list(tmp_path.iterdir()) == [target]

    def test_write_default_config_creates_config_file(self, tmp_path):
        target = tmp_path / "ggbot" / "config.json"
        path = write_default_config(target)
        assert path.exists()
        assert path == target

    def test_write_default_config_creates_workspace(self, tmp_path):
        target = tmp_path / "ggbot" / "config.json"
        write_default_config(target)
        cfg = load_config(target)
        assert cfg.workspace_path.exists()

    def test_write_default_config_uses_env_var_api_key(self, monkeypatch, tmp_path):
        from ggbot.providers.factory import create_provider

        monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key-123")
        monkeypatch.setattr("ggbot.config.os.isatty", lambda fd: True)
        monkeypatch.setattr("ggbot.config.getpass.getpass", lambda _: pytest.fail("unexpected prompt"))
        target = tmp_path / "ggbot" / "config.json"
        write_default_config(target)
        assert "env-key-123" not in target.read_text()
        assert create_provider(load_config(target).default_provider).api_key == "env-key-123"


def test_local_models_are_independent_of_workspace(tmp_path, monkeypatch):
    from ggbot.research.rag import embeddings, structured

    models = tmp_path / "models"
    monkeypatch.setattr("ggbot.config.DEFAULT_MODELS_DIR", models)
    cfg = generate_default_config()
    cfg.tools.workspace = str(tmp_path / "empty-workspace")
    model = cfg.research.embedding_model
    assert embeddings.model_source(model) == model
    assert structured._tokenizer_source(cfg.research) == (None, None)

    bge = models / "bge-m3"
    (bge / "1_Pooling").mkdir(parents=True)
    for part in ("config.json", "tokenizer.json", "modules.json", "1_Pooling/config.json"):
        (bge / part).write_text("{}")
    assert embeddings.model_source(model) == model
    (bge / "pytorch_model.bin").write_bytes(b"fake")
    assert embeddings.model_source(model) == str(bge)
    assert structured._tokenizer_source(cfg.research) == (str(bge / "tokenizer.json"), None)
    assert embeddings.model_source(model, "/custom/cache") == model
    assert embeddings.model_source("user/model") == "user/model"
    assert not (tmp_path / "empty-workspace").exists()


def test_configured_tokenizer_precedes_user_models(tmp_path, monkeypatch):
    from ggbot.research.rag import structured

    monkeypatch.setattr("ggbot.config.DEFAULT_MODELS_DIR", tmp_path)
    (tmp_path / "bge-m3").mkdir()
    (tmp_path / "bge-m3/tokenizer.json").write_text("{}")
    research = generate_default_config().research
    research.embedding_cache_path = str(tmp_path / "cache")
    repo = tmp_path / "cache/models--BAAI--bge-m3"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs/main").write_text("a" * 40)
    cached = repo / "snapshots" / ("a" * 40) / "tokenizer.json"
    cached.parent.mkdir(parents=True)
    cached.write_text("{}")
    assert structured._tokenizer_source(research) == (str(cached), None)
    research.structured_tokenizer_path = str(tmp_path / "explicit.json")
    assert structured._tokenizer_source(research) == (research.structured_tokenizer_path, None)


def test_reranker_needs_complete_local_files(tmp_path, monkeypatch):
    from ggbot.research.rag.embeddings import DEFAULT_RERANKER_MODEL, model_source

    monkeypatch.setattr("ggbot.config.DEFAULT_MODELS_DIR", tmp_path)
    folder = tmp_path / "reranker"
    folder.mkdir()
    assert model_source(DEFAULT_RERANKER_MODEL) == DEFAULT_RERANKER_MODEL
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        (folder / name).write_bytes(b"fake")
    assert model_source(DEFAULT_RERANKER_MODEL) == str(folder)


# ---------------------------------------------------------------------------
# Six config sections
# ---------------------------------------------------------------------------


class TestConfigSections:
    def test_all_sections_present(self):
        cfg = generate_default_config()
        assert isinstance(cfg.agents, AgentConfig)
        assert all(isinstance(p, ProviderConfig) for p in cfg.providers)
        assert isinstance(cfg.tools, ToolConfig)
        assert isinstance(cfg.channels, ChannelConfig)
        assert isinstance(cfg.api, ApiConfig)
        assert isinstance(cfg.gateway, GatewayConfig)
