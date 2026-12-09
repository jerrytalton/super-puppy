# Super Puppy

Local AI model infrastructure for Apple Silicon. Menu bar app + standard APIs + MCP tools + Tailscale serving.

## Structure

- `app/` — Menu bar app (Python/rumps, PEP 723 inline deps)
- `app/SuperPuppy.app/` — macOS app bundle wrapping the menu bar app. A native C launcher (`super-puppy.c`) embeds Python via dlopen so macOS shows "Super Puppy" in Cmd-Tab and attributes screen recording permission to the app. Built by `install.sh`.
- `mcp/` — MCP server exposing local models as tools for Claude Code
- `lib/` — Shared Python library (model discovery, task filters, config paths)
- `bin/` — Shell scripts symlinked to `~/.local/bin/`
- `config/` — Config files symlinked to `~/.config/` and `~/Library/LaunchAgents/`
- `tests/` — pytest unit tests (test_core.py, test_deployment.py) and end-to-end tests (test_e2e.py, test_error_handling.py)
- `install.sh` — Interactive setup: symlinks scripts, copies configs, walks through configuration

## Key Design Decisions

- The MCP server discovers models live from Ollama, MLX, ds4, laya and the HF cache at startup, then again every 30s (`MODEL_REFRESH_INTERVAL_S`, `_refresh_models_forever`, run beside uvicorn by `_serve_with_model_refresh`). So a new `ollama pull`, an HF download, or a backend that came up after the server (at boot ds4 starts ~25s after it) is usable within 30s without calling `local_models_status`. A backend missing from a whole refresh keeps its last-known models for one more (`_keep_vanished_backends_one_refresh`), so a restart blip fails loudly instead of silently rerouting requests; one still down at the next refresh drops out until it's back. Reachability is logged only when it changes (`_note_backend_reachability`). Refreshes stay cheap: `/api/show` results are cached per (tag, digest, Ollama version) in `_ollama_show_cache`, because Ollama logs every request and projector/vision info varies by version, so a refresh costs `/api/version` + `/api/tags`, not one show per tag (failed or non-200 shows aren't cached); the HF cache scan runs in a thread, and `lib/hf_scanner.py` memoizes `.npz` parameter counts by (path, size, mtime) so the 3GB whisper weights aren't reread every 30s. ds4's `/v1/models` reports `context_length` and `supported_parameters` (discovery prefers the live context value); params/size come from `lib/models.py` (`DS4_*` constants).
- The menu bar app queries model capabilities live from Ollama `/api/show` and MLX `config.json` files in the HuggingFace cache. No hardcoded param tables.
- MLX models marked `on_demand: true` download on first use and unload after idle timeout. glm-5.2 is NOT one of them anymore: it's served by ds4 (always resident) on the 512GB tier.
- All remote access uses **Tailscale only** — no mDNS, no LAN binding. `tailscale serve` proxies all ports with TLS.
- The `local-models-mcp-detect` wrapper probes the desktop via Tailscale before launching. Clients use the server if reachable, fall back to localhost.
- **glm-5.2 (512gb tier) is served by ds4, not MLX.** antirez/ds4 (glm5.2 branch, pinned `bd89932`, built by install.sh into `DS4_DIR`) serves the Q2K-routed GGUF (~244GiB resident vs 390GB on MLX — the co-residency OOM class is gone, and the old pinned mlx-lm patch is retired). Quirks encoded in code and docs/troubleshooting.md: launch needs `cwd=$DS4_DIR` (metal shader paths), responses need `json.loads(..., strict=False)` (unescaped control chars in reasoning_content), and thinking is controlled via ds4's NATIVE `thinking: {"type": "disabled"}` body field — never the MLX-convention `chat_template_kwargs.enable_thinking`, which ds4 ignores. ds4 serializes requests — parallel fan-outs to glm-5.2 queue.

## Runtime Architecture

The menu bar app (`app/menubar.py`) launches via `app/SuperPuppy.app` and spawns:

- **Profile server** (`app/profile-server.py`) — Flask app on a fixed port (8101 on desktop, random on laptop). Serves the Model Profiles UI (`app/profiles.html`) and the Playground (`app/tools.html`). Auto-starts on desktop when Remote Access is enabled (no idle timeout).
- **Ollama** — `http://localhost:11434` (localhost-only; Tailscale serve proxies for remote access). When Ollama.app is installed (`ollama_app_installed`: `/Applications/Ollama.app/Contents/MacOS/Ollama` executable), the **app owns the server**. `start-local-models` starts Ollama, when no `ollama` process is running, by relaunching the app (`open -g -j -a /Applications/Ollama.app --args hidden`; `hidden` is what its login item passes, and no window opens), never PATH's `ollama serve`. That gives the app's self-updating binary with the app's settings (context length) plus the launchd session env (`setenv.OLLAMA_HOST.plist`: `OLLAMA_HOST`, `OLLAMA_MAX_LOADED_MODELS=6`); a server started at login before that LaunchAgent ran lacks the session env until the next restart. **Restart Ollama** is one launch path, not a second copy: it holds off the auto-restart (`_last_restart_attempt`), stops the app (`pkill -f /Applications/Ollama.app/Contents/MacOS/`; the app ignores AppleScript `quit` with -128, and a bare `Ollama.app` pattern would also kill any shell or editor mentioning the bundle) and every `ollama` process, waits up to 10s, then runs `start-local-models` and reports a non-zero exit as "Ollama restart failed". The app is relaunched rather than just its server killed, because a server the app respawns keeps the env the app was launched with. Without the app, `start-local-models` runs `ollama serve` from PATH as before. A loaded Homebrew service (`sh.brew.ollama`, KeepAlive) defeats all of this: launchd respawns it the instant it's killed, so once it holds port 11434 it keeps it. The **ownership check** (`_check_ollama_ownership`, on each warm tick and after every Restart) reads the binary actually listening (`ollama_listener_binary`: `lsof` → `ps -o comm=`) and, if the app is installed but something else serves, sends "Ollama isn't running from the app" naming the fix (`brew services stop ollama` when that service is loaded, else Restart).
- **MLX-OpenAI-Server** — `http://localhost:8000`, config at `~/.config/mlx-server/config.yaml`
- **ds4-server** — `http://localhost:8002` (512GB tier only), serving glm-5.2 from a Q2K GGUF under `DS4_DIR` (default `~/.local/share/super-puppy/ds4`, override in network.conf). Launched by `start-local-models` with `cwd=$DS4_DIR` (it resolves `metal/flash_attn.metal` relative to cwd). Always-resident: loads once (~70s), never unloads. Port 8002 is **internal-only** — never added to `tailscale serve`; client-mode traffic reaches glm-5.2 through the desktop's MCP (8100) and profile server (8101).
- **laya-server** (`app/laya-server.py`) — `http://localhost:8003`, the `laya` typed-decision backend. laya (convaiinnovations) is the open-weight implementation of the "Jev" System-One model class: state + typed questions → calibrated probabilities (choice / ordinal score / noul=yes-no), non-autoregressive, no text generation, no hallucination. Its own Flask process (PEP 723 pins `laya`, which pulls torch/transformers — isolated from the MCP/profile servers, which stay thin dispatchers). Runs on **every tier** (~1GB resident) but is launched only where it *serves* — `start-local-models` starts it after the client-skip early-exit, so it's resident in server/offline/`--local` mode, never on a client that routes decisions to the desktop. Multilingual (`convaiinnovations/laya-multilingual`) loads resident at startup (~24s, in a background thread so the port binds immediately and `/decide` 503s until ready); English (`convaiinnovations/laya`) lazy-loads on first request. Port 8003 is **internal-only** — never `tailscale serve`d; client-mode decisions reach it through the desktop's MCP. `local_decide` resolves models via a **laya-only fail-loud resolver** (never `pick_model`'s any-LLM cascade — a decision model and a chat model are not interchangeable).

### Modes

| Mode | When | What happens |
|------|------|------|
| **Server** | `IS_SERVER=true` in network.conf | Runs Ollama, MLX, ds4 (512GB tier), laya, MCP locally. Tailscale exposes ports when Remote Access is on. |
| **Client** | Server reachable via Tailscale | Routes to server's MCP. Falls back to local if unreachable. |
| **Offline** | Laptop, desktop unreachable | Runs local Ollama/MLX/laya as fallback. |

### Remote access (Tailscale)

All services bind to localhost. The "Remote Access" toggle in the menu bar manages `tailscale serve`, which proxies them with automatic TLS:

| Port | Service | URL pattern |
|------|---------|-------------|
| 8100 | MCP server | `https://{fqdn}:8100/mcp` |
| 8101 | Profile server / Playground | `https://{fqdn}:8101/tools` |
| 11434 | Ollama | `https://{fqdn}:11434` |
| 8000 | MLX | `https://{fqdn}:8000` |

ds4 (8002) and laya (8003) are deliberately absent from this table — internal-only, never served.

**All remote URLs must use `https://{tailscale_fqdn}:{port}`**, not `http://{ip}`. Tailscale serve rejects plain HTTP.

### Auto-update

The app fetches tags every 2 minutes. If a newer tagged release exists:
1. Saves pre-update commit hash and service health snapshot
2. Checks out the new tag (detached HEAD)
3. Exits non-zero so launchd's KeepAlive restarts the app on new code

Users only receive tagged releases, not every push to main. To cut a release, use `bin/release.sh vX.Y.Z` (gated on tests + cross-version compat, then signed, verified, and pushed) — see `docs/RELEASING.md`.

The app also restarts when HEAD moves locally (a manual checkout of a newer tag), but **only onto an exact release tag** — `is_release_version()` gates it. A checkout left on a branch moves HEAD on every push to that branch; adopting those commits would ship untagged, ungated code, so the app logs a warning naming the untagged version and keeps running what it launched with. Dev checkouts that track a branch therefore need a manual restart to pick up work in progress.

Crash rollback: if the app dies within 90 seconds of an update (`UPDATE_CRASH_WINDOW` in `app/menubar.py`), checks out the previous tag. Skipped releases aren't retried until a newer tag lands.

Step 4 assumes launchd is supervising. `bin/local-models-menubar` (the only thing the LaunchAgent runs) exports `SP_SUPERVISED=1`; `open`ing the bundle goes straight to the C launcher and skips it, producing a LaunchServices instance with no `KeepAlive` behind it. `is_launchd_supervised()` gates the difference — unsupervised, the app calls `relaunch_detached()` before exiting, and Tools → Restart skips its `open` when supervised rather than orphaning itself. Exit 0 reaches launchd only via the `stay_down` marker (a deliberate Quit), because `app/super-puppy.c` returns 1 unconditionally. Every deliberate exit (auto-update, Tools → Restart, Quit) ends the process with `os._exit(1)`: `applicationShouldTerminate_` refuses all AppKit quits (it stops Cmd-Q and logout quit-alls from killing the app), so an exit through `rumps.quit_application` silently does nothing.

Signature verification runs against the *existing* `allowed_signers` before any new trust root from the tag is installed — current trust root must approve the next one. Key rotations therefore have to ride a tag signed by the outgoing key.

### Authentication

Both the **MCP server** and the **profile server** require a bearer token (`MCP_AUTH_TOKEN`) on every request. The token is stored in `~/.config/local-models/mcp_auth_token` (sourced from 1Password via the wrapper script). Both fail closed — they refuse to start without a token. `SP_ALLOW_NO_AUTH=1` is the explicit escape hatch for unit tests and local dev. There is no localhost shortcut: `tailscale serve` proxies remote requests as if they came from `127.0.0.1`, so trusting loopback would silently bypass auth for any tailnet peer. The MCP server tracks session IDs from authenticated `/mcp` init requests; subsequent `/messages` requests are validated against this set.

### Usage Telemetry & Audit

`lib/activity.py` logs every MCP/playground request to a local SQLite DB (`~/.config/local-models/activity.db`, overridable via `SP_ACTIVITY_DB`) — schema v2 adds a `machine` column and `source='session'` rows are a session-count denominator excluded from request stats. **Telemetry never leaves the user's own tailnet**: it flows client → their own fleet server, over their existing bearer token, nowhere else.

The MCP server attributes each request to the machine that made it by reading a validated `X-SP-Client` header (`^[A-Za-z0-9._-]{1,64}$`) off the current request (`mcp.get_context().request_context.request`) and stamping it as `machine` in `log_request`; `install.sh` writes that header into the `~/.claude.json` MCP entry. `bin/sp-session-ping` is a fire-and-forget `SessionStart` hook that inserts one `source='session'` row (bound-param SQL, always exits 0) — the denominator for calls-per-session.

The menu bar app POSTs each machine's 7-day usage summary (`local_usage_summary`) + a fresh audit run to the fleet server's `POST /api/fleet/report` every 15 minutes (fire-and-forget, https via Tailscale FQDN in client mode / localhost in server mode, bearer auth). The endpoint validates `machine`/`version`/`mode`/usage-item fields, rate-limits one report per machine per 5 minutes, stamps `last_seen` server-side, and rejects malformed bodies with 400. `GET /api/fleet` serves the aggregated `fleet_usage`/`fleet_machines` tables (idempotent upsert, 30-day retention) to the Fleet view in `app/activity.html` — per-machine cards (version, mode, last-seen, calls today/7d, sessions 7d, calls-per-session, audit badge), rendered via `textContent` only behind a CSP header, polling every 10s.

`lib/audit.py` + `bin/sp-doctor` check whether Claude Code / Codex / Gemini are wired to use SP (MCP registration; usage guidance — the managed block **or** the user's own hand-written section **or** an `@import` that pulls guidance in; the SessionStart hook). Claude checks run **per account**: the audit discovers every `CLAUDE_CONFIG_DIR` login (scanning shell rc files for `CLAUDE_CONFIG_DIR=` assignments, plus an optional `~/.config/local-models/claude_config_dirs` list) and grades each — default account keeps bare ids, extras get an `@<account>` suffix, all in the `claude` group. Surfaced as the menu bar's **Audit** page (`app/audit.html` at `/audit` — grouped per-tool cards with per-group Fix buttons, `POST /api/audit/fix` → `audit.fix_group`). The registered MCP entry references the token by env var (`Authorization: Bearer ${SP_MCP_TOKEN}`, expanded by Claude Code at load time), so the literal secret never lands in `~/.claude.json`. Per §S2, config-writing fixes are diagnostic-by-default and **explicit opt-in, add-only**: `install.sh` registers MCP and *reports* the audit but does not auto-write guidance/hooks; `sp-doctor --fix` (or an Audit-page Fix button) appends/merges — never overwrites hand-maintained content, writes through symlinks — and is never auto-applied on a version bump. See `docs/usage-telemetry.md`.

### Key files at runtime

| What | Where |
|------|-------|
| Profiles | `~/.config/local-models/profiles.json` |
| MCP preferences | `~/.config/local-models/mcp_preferences.json` |
| Network config | `~/.config/local-models/network.conf` |
| Mode override | `~/.config/local-models/mode.conf` |
| Remote access toggle | `~/.config/local-models/remote_access.conf` |
| Auth token | `~/.config/local-models/mcp_auth_token` |
| MLX server config | `~/.config/mlx-server/config.yaml` (user-writable, survives updates; one-shot exception — the ds4 migration removes a leftover glm-5.2 entry on 512GB machines) |
| Claude MCP config | `~/.claude.json` |
| Activity DB | `~/.config/local-models/activity.db` (`SP_ACTIVITY_DB` override) |
| Fleet report endpoint | `POST https://{fqdn}:8101/api/fleet/report` |
| Fleet view endpoint | `GET https://{fqdn}:8101/api/fleet` |
| Audit page + API | `GET /audit` (`app/audit.html`), `GET /api/audit`, `POST /api/audit/fix` (profile server) |
| Session-start hook script | `bin/sp-session-ping` (symlinked to `~/.local/bin/`) |
| Config audit script | `bin/sp-doctor` (symlinked to `~/.local/bin/`) |
| Menu bar log | `/tmp/local-models-menubar.log` |
| ds4 logs | `/tmp/local-models-ds4.log` (launch), `/tmp/local-models-ds4-restart.log` (menu restart) |
| laya log | `/tmp/local-models-laya.log` (launch) |
| Instance lock | `~/.config/local-models/menubar.lock` |

### Task types

Profiles map these task types to models. Defined in `lib/models.py`:
- **Standard tasks:** `code`, `general`, `reasoning`, `long_context`, `translation`
- **Special tasks** (matched by model capability): `vision`, `computer_use`, `image_gen`, `image_edit`, `video`, `transcription`, `tts`, `embedding`, `unfiltered`, `decision`

`decision` is the odd one out: not generative and not an encoder, but a typed-decision task served by the `laya` backend (state + typed questions → calibrated probabilities). It is deliberately absent from `TASK_FILTERS` and `LLM_BACKENDS` so a decision model never leaks into the chat pools and no chat model is ever picked for a decision.

Task filters (`TASK_FILTERS`) and the `model_matches_filter()` function are shared across all three Python consumers via `lib/models.py`.

### Vision capability

Qwen3.5 models (served via MLX) ARE vision-capable. The MCP server must detect this correctly for `local_vision` to work. Vision detection for MLX models cannot rely on Ollama's `model_info` — it must check the model name or HuggingFace config. The `local_vision` tool must dispatch to the correct backend (Ollama `/api/chat` vs MLX `/v1/chat/completions` with OpenAI-style image content).

**Ollama's `-mlx`/`-mlx-bf16` tags lie about vision.** They advertise `capabilities: ["vision"]` via `/api/show` but ship no vision tower — their `model_info` has zero `*.vision.*` keys and they silently ignore image input and hallucinate (verified Ollama 0.30.10, `qwen3.6:27b-mlx-bf16`). `model_has_vision()` therefore detects vision from `model_info` vision keys / `projector_info` / HF config, **never** from the top-level `capabilities` array — trusting it turns a loud "not vision-capable" error into silent wrong answers. Ollama ≥0.32 ships some vision encoders as a **separate projector blob** (qwen3.8: 888MB mmproj layer, zero `model_info` vision keys) — for those, `/api/show`'s `projector_info` block (`clip.has_vision_encoder`) is the honest signal, and it stays null for tower-less tags. Note: on Ollama 0.32.12 the MLX engine gained real vision (`qwen3.6:27b-mlx` now passes the image test), but detection deliberately still refuses to trust `capabilities`. For Ollama-backed vision, route to the **GGUF** tag (`qwen3.8:27b`), which carries the encoder. `pick_model` is capability-gated for vision: a pref that resolves to a tower-less model is skipped, not handed back. See the model-playbook for the full evidence.

## Shared Library (`lib/models.py`)

Single source of truth for constants and logic used by menubar, MCP server, and profile server:
- `KNOWN_ACTIVE_PARAMS` — MoE active parameter lookup table
- `STANDARD_TASKS`, `SPECIAL_TASKS`, `TASK_FILTERS` — task definitions and model filtering
- `DEFAULT_PROFILES`, `PROFILES_VERSION` — preset profile definitions (task→model maps). Seeded by the menu bar app on startup (`seed_profiles_if_missing()`), migrated/served by the profile server, and read by `install.sh` to know which models to pull. Bump `PROFILES_VERSION` to force-refresh presets on all machines.
- `active_params_b()` — 4-strategy MoE active parameter computation (AXB parse → known table → FFN subtraction → ratio fallback)
- `LLM_BACKENDS` — the three chat backends (`ollama`, `mlx`, `ds4`); `DS4_MODEL_NAME`/`DS4_MODEL_BYTES`/`DS4_TOTAL_PARAMS_B`/`DS4_ACTIVE_PARAMS_B`/`DS4_CONTEXT` — glm-5.2 metadata for ds4 discovery (fallbacks; the live `/v1/models` `context_length` is preferred when reachable); `ds4_dir()`/`ds4_installed()` — DS4_DIR resolution and presence gate
- `LAYA_BACKEND` (`"laya"`, deliberately NOT in `LLM_BACKENDS`); `LAYA_MULTILINGUAL_REPO`/`LAYA_ENGLISH_REPO`/`LAYA_SERVED_MODELS` — the served repo ids; `LAYA_*_PARAMS_B`/`LAYA_CONTEXT`/`laya_params_b()` — decision-model metadata for laya discovery (laya's `/v1/models` carries none). The `decision` task pick is an HF repo id, so the existing `hf download` autopull fetches it (verified: `laya.load()` reads the standard HF cache; `laya-multilingual` is a standalone repo).
- `model_matches_filter()` — check if a model qualifies for a task
- Config path constants (`PROFILES_FILE`, `MCP_PREFS_FILE`, `CLAUDE_CONFIG_FILE`, etc.)

## Local Model Tools (MCP)

The `mcp/local-models-server.py` MCP server runs as a persistent streamable-HTTP service on port 8100, managed by the menu bar app. It exposes Ollama, MLX, ds4 (glm-5.2 on the 512GB tier), laya (typed decisions via `local_decide`), and local tool models (TTS via mlx-audio, image editing via mflux) as MCP tools. Claude connects via `type: "http"` to `http://127.0.0.1:8100/mcp` (local) or `https://{fqdn}:8100/mcp` (remote). Wrapper script is `bin/local-models-mcp-detect`.

Dependencies are pinned to exact versions in PEP 723 inline metadata.

## Testing

Run all tests: `uv run --with pytest --with flask --with pyyaml --with requests --with pillow --with "mlx-audio[tts]==0.6.10" --with "mistral-common[audio]==1.13.1" --with "transformers==5.27.0" pytest tests/ -v`

(mlx-audio, mistral-common and transformers are pinned to the servers' versions. Unpinned, uv can resolve mistral-common 1.9, which can't read Voxtral's tokenizer; mlx-audio's `generate_audio` catches that error and returns False instead of raising, so the tts tests would false-fail. pillow backs the image color-correctness assertions.)

- `tests/test_core.py` — 28 unit tests (mocked subprocesses, real sockets)
- `tests/test_deployment.py` — 53 tests for auto-update, rollback, tag verification, and post-update pipeline
- `tests/test_mcp_server.py` — 47 tests for model selection, GPU tracking, auth, job store, path validation
- `tests/test_profile_server.py` — 56 tests for Flask routes, profiles CRUD, model selection, config, auth
- `tests/test_playground_coverage.py` — 4 tests ensuring MCP tools have playground UI and API routes
- `tests/test_tools_smoke_laptop.py` — 11 live smoke tests (32gb tier), marked `@pytest.mark.smoke`. Drives each task through the real profile-server → Ollama/MLX/mflux stack, with the model map derived from `DEFAULT_PROFILES` so it can't drift. Included in the default `pytest tests/` run; skips cleanly if services are down or a model isn't pulled. Excluded from the pre-commit hook because cold loads make it occasionally flaky.
- `tests/test_tools_smoke_everyday.py` — same but for the 512gb tier's bigger models. Marked `@pytest.mark.smoke` and `@pytest.mark.slow`; excluded by default. Run with `pytest -m slow` or `pytest -m ''`. Requires ds4 on the 512GB tier (fails loud if ds4-server is installed but down).
- `tests/test_tools_correctness.py` — release-gated output-correctness cases (`correctness` marker, run by `bin/release.sh`), including one pinned ds4 glm-5.2 chat case so releases gate on the live ds4 path.
- `tests/test_e2e.py` — 43 end-to-end tests against live services
- `tests/test_error_handling.py` — 24 tests for error handling and model validation
- `tests/test_remote_access.sh` — bash script testing Tailscale HTTPS endpoints

Smoke tests intentionally **do not mock** `requests`/`subprocess` — they're the insurance against dispatch bugs and wire-format regressions that mocked unit tests can't see. When they fail, the output is the bug report: the test name is the task, and the error text is what the user would see. Shared machinery lives in `tests/_smoke_helpers.py`.

## Menu Bar Features

- **Remote / Local toggle** — switch between desktop and local models. "Local (override)" shown when user forced local but desktop is reachable.
- **Service status** — green/yellow/red dots for Ollama, MLX, ds4 (512GB tier only), MCP. Shows "restarting…" during auto-restart, "not shared" when MCP is unreachable in client mode.
- **Copy Diagnostics** — dumps mode, versions, service status, recent log lines to clipboard for remote debugging.
- **Version display** — from git tags (e.g. `v1.0.0`), shown in menu.
- **Notification debounce** — connectivity changes throttled to 60-second minimum interval.
- **Contention-aware keep-warm** — warm pings refresh models that are already resident, but re-loading an evicted warm model is gated: skipped (and logged) while any MCP request is in flight, any non-warm model is resident on Ollama/MLX, kernel memory pressure is above normal, or available memory can't fit the model plus 16GB headroom. Residency lapses under contention and restores on the next quiet 4-minute tick.
- **Auto-pull on preset updates** — auto-update swaps code but never weights, so after a release repoints profile picks the menu bar pulls whatever Ollama tags the active profile needs that aren't installed (`profile_ollama_models`, same `:`-tag classification install.sh uses). Serial background puller, kicked after services start and on each 4-minute warm tick; a failed pull (full disk, no network) waits an hourly cooldown instead of retry-storming. Progress shows on the menu's Ollama row (`pulling <tag> NN%`), and macOS notifications announce download start, completion, and first failure (once per model per app run, so hourly retries of a stuck pull don't re-notify forever). The user can say no: Tools → **Auto-Download Models** toggles it (persisted as `AUTO_PULL` in network.conf, default on, mirrors `AUTO_UPDATE`; turning it off also aborts an in-flight batch), and a **Cancel Download** item on the Ollama row stops a running pull (Ollama keeps partial blobs for resume; the batch cools down an hour). **HF-repo picks (image gen/edit, video, TTS) are covered too** (`profile_hf_models`): pulled via `hf download` with the xet-fallback retry, shown on the Models row (no percentage), cancel-aware, and gated by `hf_repo_cached()` — a repo with leftover `blobs/*.incomplete` counts as not cached, so interrupted downloads resume instead of being skipped forever. **MLX subfolder repos** (`MLX_SUBFOLDER_REPOS` in `lib/models.py`, e.g. the uncensored Qwen3.8 quants) are the third category: the HF repo keeps each quant in a subfolder with no root config.json, which mlx-openai-server can't load by repo id or download on demand, so the auto-puller (and install.sh) runs `hf download <repo> --include "<quant>/*" --local-dir ~/.local/share/super-puppy/models/<repo name>` and the MLX config's `model_path` points at that dir (`$HOME`-templated in the repo config; expanded by post-update.sh). Presence is `mlx_subfolder_present()` — every shard named by the safetensors index must exist, since `--local-dir` materializes files one at a time. The orcarouter repo is **gated**: each machine needs an HF login that has accepted the repo's terms or the pull 401s (hourly retry, notification on first failure).
- **Ollama version check** — nothing in SP upgrades Ollama, so a profile pick can need a newer Ollama than a machine runs (Qwen4 needs 0.40.21). No hand-maintained version table: for the active profile's *installed* Ollama models the menu bar compares each manifest's `requires` (`/api/show`, served even by a server too old to run the model) against `/api/version`; for *never-pulled* models, the auto-puller recognizes Ollama's in-stream 412 refusal ("requires a newer version of Ollama", no version named) as `OllamaTooOldError` instead of a generic failure. Runs after services start, on each warm tick, and after **Restart Ollama**, where a stale server can still come up: PATH's `ollama serve` on machines without the app, or a loaded Homebrew service (`sh.brew.ollama`, KeepAlive) grabbing the port while the app relaunches. Result: one "Ollama needs an update" notification per (server version, model) whose advice follows the binary actually serving, not what Restart meant to launch (`ollama_update_advice`: a takeover of the app → the ownership warning; Homebrew Cellar → `brew upgrade ollama`; `.app` → the app's updater), the Ollama row turns yellow (`<version> — update needed`), and Copy Diagnostics shows the version, the serving binary, what Restart launches (`ollama_restart_target`), whether `sh.brew.ollama` is loaded, and the outdated models. A refusal is recorded the moment it happens, under the version read right then (a batch's HF downloads can run for hours). A changed server version voids earlier verdicts and clears refused models' hourly pull cooldown; the check runs before the puller on each tick (`_check_ollama_then_autopull`), so they re-pull on the same warm tick the upgrade is seen. Verdicts for models the active profile no longer uses are dropped; an `/api/show` failure leaves only that model unjudged; source builds (version `0.0.0`) are never flagged.

## When Modifying This Repo

- After adding a new config file, add its `link` entry in `install.sh`.
- Never add secrets, tokens, or API keys.
- Menu bar app uses PEP 723 inline metadata for dependencies — no separate requirements.txt or venv.
- Pin to Python 3.12 (pyobjc-core doesn't build on 3.14+).
- Pin exact dependency versions in PEP 723 metadata (no `>=` ranges).
- Shared constants and logic go in `lib/models.py`, not duplicated across files.
- The compiled binary and .icns icon in `SuperPuppy.app` are gitignored — `install.sh` builds them. Only the C source (`app/super-puppy.c`) and Info.plist are tracked.
- If you change `app/super-puppy.c`, re-run `install.sh` or manually: `cc -o app/SuperPuppy.app/Contents/MacOS/super-puppy app/super-puppy.c && codesign --sign - --force app/SuperPuppy.app`.
- Run tests before pushing: `uv run --with pytest pytest tests/ -v`
- Cut releases with `bin/release.sh vX.Y.Z` (never a bare `git tag`); it gates on the suite + the fleet cross-version compat check before pushing. See `docs/RELEASING.md`.
