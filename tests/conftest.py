"""Shared fixtures for agent turn and in-process HTTP channel tests."""

import pytest

pytest_plugins = ("tests.agent_loop_fixtures", "tests.http_channel_fixtures")


@pytest.fixture(scope="session", autouse=True)
def offline_markdown_tokenizer():
    """Exercise the default upload routes without downloading model files in tests."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from ggbot.research.rag import structured

    fallback = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    fallback.pre_tokenizer = pre_tokenizers.Whitespace()
    configured = structured._markdown_tokenizer
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(structured, "_markdown_tokenizer",
                      lambda path, cache: configured(path, cache) if path or cache else fallback)
        yield
