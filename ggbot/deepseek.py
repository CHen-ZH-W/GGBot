"""Local catalog from https://api-docs.deepseek.com/api/list-models/.

Opening the WebUI should not require a provider request or a credential.
"""

BASE_URL = "https://api.deepseek.com"
FLASH = "deepseek-flash"
PRO = "deepseek-v4-pro"
MODELS = {FLASH: "DeepSeek-V4.1-Flash", PRO: "DeepSeek-V4-Pro"}
CONTEXT_WINDOW = 1_048_576
MAX_OUTPUT_TOKENS = 393_216
EFFORTS = ("low", "high", "max")
DEFAULT_EFFORT = "high"
ALIASES = {
    "deepseek-v4-flash": FLASH,
    "deepseek-v4-flash-vision-exp": FLASH,
    "deepseek-chat": FLASH,
    "deepseek-reasoner": FLASH,
}


def official(base_url: str | None) -> bool:
    return (base_url or "").rstrip("/") in {BASE_URL, BASE_URL + "/v1"}


def canonical(model: str) -> str:
    return ALIASES.get(model, model)


def describe(model: str) -> dict:
    return {
        "id": model, "name": MODELS[model], "owned_by": "deepseek",
        "context_window": CONTEXT_WINDOW, "max_output_tokens": MAX_OUTPUT_TOKENS,
        "input_modalities": ["text", "image"] if model == FLASH else ["text"],
        "output_modalities": ["text"],
        "effort": {"supported_levels": list(EFFORTS), "default_level": DEFAULT_EFFORT},
    }
