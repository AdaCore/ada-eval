"""
Check that each active tool configuration names a model its route still offers.

OpenCode configurations are checked against the models the installed OpenCode
CLI offers, which leaves out models that its catalog (models.dev) marks as
deprecated and Bedrock models it can reach only through an inference profile.
The CLI lists a provider's models only when that provider has credentials, so
it is given placeholder ones; nothing is sent to the providers.

For Claude Code, a dated Anthropic model missing from the models.dev catalog has
been retired. Models that Claude Code reaches through another endpoint
(Fireworks, the local LiteLLM proxy) are not checked, since the catalog does not
show what those still serve.

Usage: uv run python tools/check_presets.py [CONFIG_DIR]
"""

import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

CATALOG_URL = "https://models.dev/api.json"
# Claude Code resolves these aliases to the current model itself.
CLAUDE_ALIASES = {"haiku", "sonnet", "opus", "fable"}


def opencode_models(providers: set[str], catalog: dict[str, Any]) -> set[str]:
    """List the `provider/model` IDs that the installed OpenCode CLI offers."""
    with tempfile.TemporaryDirectory(prefix="check-presets-") as home:
        # Without a cached catalog, OpenCode would answer from the snapshot it
        # was built with, so give it the current one.
        catalog_file = Path(home) / "models.json"
        catalog_file.write_text(json.dumps(catalog), encoding="utf-8")
        # A temporary home keeps the user's configuration and credentials out.
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": home,
            "OPENCODE_MODELS_PATH": str(catalog_file),
            "OPENCODE_DISABLE_MODELS_FETCH": "1",
        }
        for provider in providers:
            for name in catalog.get(provider, {}).get("env", []):
                env[name] = "placeholder"
        result = subprocess.run(
            ["opencode", "models", "--standalone"],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
    return set(result.stdout.split())


def anthropic_model(config: dict[str, Any]) -> str | None:
    """Give the Anthropic model a Claude Agent configuration uses directly, if any."""
    model = config.get("model")
    if config.get("base_url") is None and isinstance(model, str):
        return None if model in CLAUDE_ALIASES else model
    return None


def problem(
    tool: str, config: dict[str, Any], catalog: dict[str, Any], offered: set[str]
) -> str | None:
    """
    Describe why a configuration's model cannot be used, if it cannot.

    `offered` holds the OpenCode models from `opencode_models`.
    """
    if tool == "opencode":
        model = config.get("model")
        if isinstance(model, str) and model not in offered:
            return f"OpenCode does not offer '{model}'"
        return None
    model = anthropic_model(config) if tool == "claude_agent" else None
    if model is not None and model not in catalog["anthropic"]["models"]:
        return f"anthropic does not list '{model}'"
    return None


def main() -> int:
    config_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tools/configs")
    # models.dev rejects Python's default user agent.
    request = urllib.request.Request(
        CATALOG_URL, headers={"User-Agent": "ada-eval-check-presets"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        catalog = json.load(response)
    configs = {
        (tool, config_file): json.loads(config_file.read_text(encoding="utf-8"))
        for tool in ("opencode", "claude_agent")
        for config_file in sorted((config_dir / tool).glob("*.json"))
    }
    providers = {
        str(config["model"]).partition("/")[0]
        for (tool, _), config in configs.items()
        if tool == "opencode" and "model" in config
    }
    offered = opencode_models(providers, catalog)
    failures = 0
    for (tool, config_file), config in configs.items():
        reason = problem(tool, config, catalog, offered)
        if reason is not None:
            failures += 1
            print(f"{config_file}: {reason}")
    print(f"{failures} configuration(s) name unavailable models")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
