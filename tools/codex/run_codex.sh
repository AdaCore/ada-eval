#!/bin/sh
# Run Codex non-interactively on a sample prompt in the current directory.
# Usage: run_codex.sh MODEL EFFORT SKILLS_DIR PROMPT
# An empty EFFORT uses the model's default reasoning effort.
#
# A non-empty SKILLS_DIR is copied to .agents/skills, where Codex discovers
# project skills, and removed on exit so it is not captured as solution files.
# Codex stops after CODEX_TIMEOUT_S (default 585) seconds, before the 600s
# adapter limit, so this cleanup runs. Exit status 124 is recorded as a timeout.
# CODEX_BIN selects the executable (default: codex on PATH).
#
# Codex runs without its sandbox, as the Claude Agent and OpenCode adapters do,
# because bubblewrap cannot create user namespaces in the dev container. Its
# web search tool is disabled so it cannot look up upstream solutions.
#
# The tool configurations run check_host.sh once before any sample, to stop
# the run if user-level skills would be offered alongside the configured ones.
set -u
model=$1 effort=$2 skills=$3 prompt=$4
set --
[ -n "$effort" ] && set -- -c model_reasoning_effort="$effort"

if [ -n "$skills" ]; then
    if [ -e .agents ]; then
        echo "run_codex.sh: .agents already exists in the sample" >&2
        exit 1
    fi
    trap 'rm -rf .agents' EXIT
    trap 'exit 143' INT TERM
    mkdir .agents && cp -R "$skills" .agents/skills || exit 1
fi

printf '%s\n' "$prompt" |
    timeout -k 10 "${CODEX_TIMEOUT_S:-585}" "${CODEX_BIN:-codex}" exec \
        --skip-git-repo-check --ephemeral --ignore-user-config --json \
        --dangerously-bypass-approvals-and-sandbox -c web_search=disabled \
        -m "$model" "$@" -
