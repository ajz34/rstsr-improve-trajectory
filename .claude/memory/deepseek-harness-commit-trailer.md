---
name: deepseek-harness-commit-trailer
description: git-commit-coauthor script in rstsr-improve-trajectory lacks a DeepSeek Harness agent entry; use the registry-consistent trailers from commit c3703a03
metadata:
  type: feedback
---

`rstsr-improve-trajectory/.claude/skills/git-commit-coauthor/scripts/coauthor.sh` resolves `deepseek*` models but not the agent name `DeepSeek Harness` (exits "unknown agent"); the skill still says to ask the user if unlisted. In this autonomous trajectory repo, precedent commit `c3703a03` uses the DeepSeek service email for both trailers:

```
Co-authored-by: DeepSeek Harness <service@deepseek.com>
Co-authored-by: DeepSeek-V4.1-Flash <service@deepseek.com>
```

Use exactly these (no blank line between) rather than blocking. Adding `DeepSeek Harness` to the script's `agent_email` registry would fix the root cause if editing the skill is in scope.
