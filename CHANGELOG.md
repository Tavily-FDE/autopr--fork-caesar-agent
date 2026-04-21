# Changelog

All notable changes to Caesar are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versioning adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] — 2026-04-19

Major release coinciding with the Caesar paper publication ([DOI: 10.13140/RG.2.2.15118.22088](https://doi.org/10.13140/RG.2.2.15118.22088)).

### Added

- Caesar paper published on ResearchGate with DOI.
- Multi-provider LLM support via litellm: OpenAI, Anthropic, Gemini, and any OpenAI-compatible endpoint.
- `experiment_summary.json` emitted per run: wall-time, tokens, cost, iterations, pages visited, artifact paths, config snapshot.
- `multi_query` method in `kb_client` for parallel RAG-Fusion-style query rewriting with answer fusion (diverse retrieval on reasoning-model backends).
- Dynamic `Referer` and `Sec-Fetch-Site` headers per navigation (match real browser behavior, reduce bot detection).
- `iterations_elapsed` field in experiment summary for distinguishing full runs from early exits.
- Parallel `quick_explore` workers with thread-safe referer handling.
- Knowledge graph checkpoints saved as compressed `.json.gz`.

### Changed

- Repo renamed `rome` → `caesar-agent` (old URLs redirect).
- README rewritten around Caesar with concrete benchmark numbers (25.29 vs 22.27 runner-up), comparison table, use cases, and example outputs.
- `REQUESTS_TIMEOUT` raised from 10s to 25s for slow academic sites.
- `ArtifactSynthesizer.synthesize_artifact()` now returns enriched dict with `artifact_dir`, `artifact_files`, `num_drafts`.
- `pyproject.toml` overhauled: package name, authors, URLs, correct script entry (`caesar = "caesar.run_agent:main"`), and `caesar` added to installable packages.

### Fixed

- Agent repository clobbering between concurrent experiments.
- `override_config` duplicate `timeout` kwarg crash.
- `max_completion_tokens` calculation for thinking-enabled providers (Claude, o-series).
- JSON response format requirement placement.
- Broken script entries in `pyproject.toml` (`rome.cli:main` did not exist).
- All 159/159 tests passing.

### Removed

- `OpenAIHandler` (replaced by `LLMHandler`).
- Gemini 2.5 family (use Gemini 3 Pro family instead).

## [0.2.0] — 2026-02-22

Initial Caesar release.

[0.3.0]: https://github.com/jasonzliang/caesar-agent/releases/tag/0.3.0
[0.2.0]: https://github.com/jasonzliang/caesar-agent/releases/tag/0.2.0
