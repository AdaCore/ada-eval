.PHONY: fetch-adacore-skills check-flake8 check-black check-isort check-mypy check-pylint run-black run-isort check format test test-all pack-dataset
.DEFAULT_GOAL := test

# Checks and Formatting

check-ruff:
	uvx ruff check

check-mypy:
	uv run mypy

check: check-ruff check-mypy

format:
	uvx ruff check --select I --fix .
	uvx ruff format

test:
	uv run pytest

# Run all tests, including ones marked as slow
test-all:
	uv run pytest -m ''

# Run the tools

pack-dataset:
	uv run ada-eval pack

# Reuse one revision of the AdaCore skills across samples.
ADACORE_SKILLS_REV := 673773f4fc10224db3805befc18761c6400c460d
ADACORE_SKILLS_DIR := tools/adacore-skills

# Download into a temporary directory and replace the installed copy only once
# the download is complete, so a failed fetch keeps the previous skills.
fetch-adacore-skills:
	@if [ "$$(cat $(ADACORE_SKILLS_DIR)/.rev 2>/dev/null)" != "$(ADACORE_SKILLS_REV)" ] || \
		[ ! -d $(ADACORE_SKILLS_DIR)/plugins ]; then \
		echo "Fetching AdaCore skills at $(ADACORE_SKILLS_REV)"; \
		tmp=$$(mktemp -d $(ADACORE_SKILLS_DIR).XXXXXX) && trap 'rm -rf "$$tmp"' EXIT && \
		curl -fsSL https://codeload.github.com/AdaCore/skills/tar.gz/$(ADACORE_SKILLS_REV) | \
			tar -xz -C "$$tmp" --strip-components=1 && \
		[ -d "$$tmp/plugins" ] && \
		echo $(ADACORE_SKILLS_REV) > "$$tmp/.rev" && \
		rm -rf $(ADACORE_SKILLS_DIR) && mv "$$tmp" $(ADACORE_SKILLS_DIR); \
	fi

generate-dummy:
	uv run ada-eval generate \
		--tool-config tools/configs/shell_dummy.json -j8

# Each configuration keeps its results in its own directory, so runs of
# different configurations can be compared side by side:
#   data/runs/<tool>/<config>/generated and data/runs/<tool>/<config>/evaluated
RUNS_DIR := data/runs

# $(call generate,TOOL,CONFIG) and $(call evaluate,TOOL,CONFIG)
generate = uv run ada-eval generate --tool-config tools/configs/$(1)/$(2).json \
	--output-dir $(RUNS_DIR)/$(1)/$(2)/generated -j8
evaluate = uv run ada-eval evaluate --dataset $(RUNS_DIR)/$(1)/$(2)/generated \
	--output-dir $(RUNS_DIR)/$(1)/$(2)/evaluated && \
	uv run ada-eval report --dataset-dirs $(RUNS_DIR)/$(1)/$(2)/evaluated

generate-spark-claude-%:
	$(call generate,claude_agent,$*)

generate-spark-claude-skills-%: fetch-adacore-skills
	$(call generate,claude_agent,$*_skills)

generate-spark-opencode-%:
	$(call generate,opencode,$*)

generate-spark-opencode-skills-%: fetch-adacore-skills
	$(call generate,opencode,$*_skills)

generate-spark-vibe-%:
	$(call generate,mistral_vibe,$*)

generate-spark-vibe-skills-%: fetch-adacore-skills
	$(call generate,mistral_vibe,$*_skills)

generate-spark-codex-%:
	$(call generate,codex,$*)

generate-spark-codex-skills-%: fetch-adacore-skills
	$(call generate,codex,$*_skills)

evaluate-spark-claude-%:
	$(call evaluate,claude_agent,$*)

evaluate-spark-claude-skills-%:
	$(call evaluate,claude_agent,$*_skills)

evaluate-spark-opencode-%:
	$(call evaluate,opencode,$*)

evaluate-spark-opencode-skills-%:
	$(call evaluate,opencode,$*_skills)

evaluate-spark-vibe-%:
	$(call evaluate,mistral_vibe,$*)

evaluate-spark-vibe-skills-%:
	$(call evaluate,mistral_vibe,$*_skills)

evaluate-spark-codex-%:
	$(call evaluate,codex,$*)

evaluate-spark-codex-skills-%:
	$(call evaluate,codex,$*_skills)

MISTRAL_VIBE_VERSION := 2.25.8

.PHONY: install-mistral-vibe
install-mistral-vibe:
	uv tool install mistral-vibe==$(MISTRAL_VIBE_VERSION)

# The Bedrock Mistral configs use LiteLLM to translate Claude Agent requests
# into Chat Completions. The README describes how to start the proxy.
LITELLM_VERSION := 1.103.1
# Both supported Bedrock endpoints use us-east-1.
BEDROCK_ENDPOINT ?= mantle
BEDROCK_PROXY_LOG ?= data/bedrock-proxy.log
ifeq ($(BEDROCK_ENDPOINT),mantle)
BEDROCK_OPENAI_BASE_URL := https://bedrock-mantle.us-east-1.api.aws/v1
else ifeq ($(BEDROCK_ENDPOINT),runtime)
BEDROCK_OPENAI_BASE_URL := https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1
endif

.PHONY: bedrock-proxy
# Report the proxy's exit status rather than tee's.
bedrock-proxy: SHELL := /bin/bash
bedrock-proxy: .SHELLFLAGS := -o pipefail -c
bedrock-proxy:
ifndef AWS_BEARER_TOKEN_BEDROCK
	$(error Set AWS_BEARER_TOKEN_BEDROCK to a Bedrock API key, e.g. `set -a; . ./.env; set +a`)
endif
ifndef BEDROCK_OPENAI_BASE_URL
	$(error Set BEDROCK_ENDPOINT to `mantle` or `runtime`)
endif
	@echo "Proxying to $(BEDROCK_OPENAI_BASE_URL); logging to $(BEDROCK_PROXY_LOG)"
	BEDROCK_OPENAI_BASE_URL=$(BEDROCK_OPENAI_BASE_URL) \
		LITELLM_USE_CHAT_COMPLETIONS_URL_FOR_ANTHROPIC_MESSAGES=true \
		uvx --from 'litellm[proxy]==$(LITELLM_VERSION)' litellm \
		--config tools/litellm/bedrock.yaml --host 127.0.0.1 --port 4000 \
		2>&1 | tee -a $(BEDROCK_PROXY_LOG)

evaluate:
	uv run ada-eval evaluate
	uv run ada-eval report

evaluate-canonical:
	uv run ada-eval evaluate --canonical

check-datasets:
	uv run ada-eval check-datasets

# List active tool configurations whose model their route no longer offers.
.PHONY: check-presets
check-presets:
	uv run python tools/check_presets.py

.PHONY: smoke-test
smoke-test:
ifndef CONFIG
	$(error Set CONFIG to a tool config, e.g. `make smoke-test CONFIG=tools/configs/shell_dummy.json ALLOW_UNSOLVED=1`)
endif
	uv run ada-eval smoke-test --tool-config $(CONFIG) \
		$(if $(ALLOW_UNSOLVED),--allow-unsolved) $(if $(SAMPLE),--sample $(SAMPLE))
