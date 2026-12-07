#!/bin/sh
# Check, once before a Codex run starts, that Codex would offer each sample only
# the skills its configuration selects. Codex also reads user-level skills from
# ~/.agents/skills, $CODEX_HOME/skills and /etc/codex/skills. It installs its
# own bundled skills in $CODEX_HOME/skills/.system, which are allowed.
set -u
status=0
for dir in "$HOME/.agents/skills" "${CODEX_HOME:-$HOME/.codex}/skills" \
    /etc/codex/skills; do
    if [ -d "$dir" ] && [ -n "$(ls -A "$dir" | grep -Fvx .system)" ]; then
        echo "$dir holds skills that every Codex run would see" >&2
        status=1
    fi
done
exit $status
