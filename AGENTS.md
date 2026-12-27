---
description: Enforce small, frequent, tested microcommits pushed to the remote GitHub repository.
---

# GitHub Microcommits Rule

When working in this repository (`origin`: `https://github.com/AcastaPaloma/mlops.git`):

1. **Commit small, logical units frequently:** After completing each self-contained change (e.g., a new module, architecture tweak, script, bug fix, test update, observability config, or docs/chart update), stage only the files belonging to that logical unit and create a focused microcommit rather than batching unrelated changes into one large commit.
2. **Push microcommits to remote GitHub:** Immediately push clean microcommits to the active remote branch (`git push origin main`, or the current feature branch if not on `main`).
3. **Verify before committing code:** Run `uv run ruff check src tests` (plus relevant `uv run pytest` tests) before committing Python code changes so broken code is not pushed.
4. **Match repo commit message style:** Use short, clear imperative summaries with a prefix (`Add:`, `Fix:`, `Update:`, `Refactor:`, `Docs:`, `Test:`), e.g. `Add: Elastic-K SLA controller and online MMD drift monitor.`
5. **Never commit heavy binaries or secrets:** Always check `git status --short` before staging. Never commit `.env`, API keys/tokens, `data/cached/`, `checkpoints/`, `*.pt`, `*.safetensors`, `mlflow.db`, or temporary build artifacts. Never force-push (`git push --force`) to `main`.
