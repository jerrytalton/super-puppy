# Super Puppy — Tasks

## Checkpoint (2026-12-08) — Ollama.app owns the Ollama server (merged: #43 Qwen4 + version check, #44 app ownership; unreleased, latest tag v1.11.0)

**Last Known Good State:** Both PRs are merged to main, not yet released. A 512gb-tier machine runs main (menu bar restarted onto v1.11.0+9; the app's 0.40.21 serves with `OLLAMA_HOST`, `OLLAMA_MAX_LOADED_MODELS=6` and its context length). With Ollama.app installed (executable present), `start-local-models` starts Ollama by relaunching the app (`open -g -j -a /Applications/Ollama.app --args hidden`) instead of PATH's `ollama serve`, which on dual-install machines was Homebrew's stale copy without the app's settings. Restart Ollama now uses that same launch path: it holds off the auto-restart, stops the app (anchored `pkill` pattern) and all `ollama` processes, then runs `start-local-models` and reports failures. A new ownership check (warm tick + after Restart) reads the binary actually listening on 11434 and warns "Ollama isn't running from the app", naming `brew services stop ollama` when the `sh.brew.ollama` service is loaded; version-check advice now follows the serving binary. Verified live on a 512gb-tier machine: the app respawns a killed server in ~2s but with its launch-time env, refuses AppleScript `quit` (-128), relaunches via `open` with no window and full settings; new Restart ran twice (4s each, app's 0.40.21); a hand-started stray Homebrew 0.40.20 server was detected and Restart replaced it with the app. Red-teamed (fresh sub-agent): fixed a sticky Homebrew-service takeover with wrong advice (blocker), Restart racing the auto-restart, an over-broad kill pattern, silent failure when the app can't launch, and drift between two launch implementations. Unit suite 733 passed / 1 skipped.

**Found on the verification machine, fixed 2026-12-08:** a Homebrew service `sh.brew.ollama` (KeepAlive, plist dated 2026-12-04, not created by SP) had failed ~39k times with `address already in use`; if it ever won the port it kept it. Stopped with `brew services stop ollama`; verified unloaded, plist removed, app's 0.40.21 still serving. Other fleet machines may have the same service; the ownership check will flag it if it takes the port.

**Found while restarting the menu bar onto main (not fixed, pre-existing):**
- **Fixed (branch `fix/mcp-model-refresh`):** the MCP server filled its model table only at startup and in `local_models_status`, so one started before ds4/laya (at boot: MCP 13:37:45, ds4 13:38:09 on the verification machine; or after a menu bar restart that relaunches the MCP) ran without glm-5.2 and laya until something called `local_models_status`. It now rediscovers every 30s. A backend absent from one refresh keeps its models for one more, reachability is logged only on change, `/api/show` is cached per (tag, digest, Ollama version), and the HF scan runs in a thread with memoized `.npz` counts. Red-teamed (fresh sub-agent): the loop stall from the HF scan, silent rerouting during restart blips, per-refresh log spam, caching of non-200/partial shows, stale vision facts after an Ollama upgrade, and untested `main()` wiring are all fixed. Verified live on a side instance (port 8199, ds4 reachable only after startup): glm-5.2 added at the first refresh; after ds4 went away it was kept one refresh (warning logged), then removed; 36 tags meant 36 `/api/show` calls at startup and none on refresh; worst request latency 46ms over 1,132 requests spanning two refreshes.
- ds4, MLX, laya and the profile server share the menu bar's process group, and the LaunchAgent sets no `AbandonProcessGroup`. So a menu bar exit (`launchctl kickstart -k` was observed; launchd kills a dead job's process group) takes them down, and ds4 reloads (~20s to port, longer to load).
- The restarted menu bar declined to adopt the boot-started MCP ("Orphan MCP pid=… failed adoption checks; relaunching"). Cause unknown: the process is gone, and no remote requests arrived since boot to show whether it 421'd the Tailscale host.

**Fixed (branch `fix/playground-stream-logging`, stacked on `fix/mcp-model-refresh`):**
- Streamed Playground chat (`_chat_stream`, `/api/test/stream`, how interactive chat works) never wrote to the activity log. On 2026-04-01 it got a hand-copied version of `_track_playground`'s bookkeeping, and on 2026-04-07 logging was added only to `_track_playground`. So interactive glm-5.2 use never appeared on the Activity page or in fleet usage, which nearly led to a wrong "nobody uses glm-5.2" call. It now uses `_track_playground`; a stream the browser stops logs as `cancelled` (grey dash, not an error). Verified live on a side profile server: completed glm-5.2 stream → ok, stopped glm-5.2 and Ollama streams → cancelled; Activity page rendered at 1280px and 390px.
- Fleet reports from untagged checkouts (version `v1.11.0+9`) were rejected with 400 because the field regex had no `+`. `version` now allows it.
- Not fixed: `activity.log_request` swallows every exception, so a logging failure (e.g. a missing table) is silent. The Activity page overflows at 390px (stat cards and the request-log table are clipped).

**Next Step:** Cut a release (`bin/release.sh vX.Y.Z`) so the fleet gets Qwen4, the version check, app ownership, the MCP model refresh and Playground stream logging; then 64/128gb machines on Ollama <0.40.21 will see "Ollama needs an update". Open: `OLLAMA_MAX_LOADED_MODELS=6` reaches the app's server only when the app launches after the setenv LaunchAgent (`open --env` could make it deterministic; is 6 still wanted?); a stale app with login item off plus a current Homebrew copy now runs the stale app (made loud by the version check, deliberately not "pick the newest"); `~/Applications/Ollama.app` isn't detected; no stub-PATH test for `start-local-models` (glue, verified live); dual-install machines keep Homebrew's `ollama` CLI first on PATH (harmless for serving; `brew uninstall ollama` removes it).

## Checkpoint (2026-12-04) — Qwen4 for long_context + translation (branch `feat/qwen4-long-context-translation`, PROFILES_VERSION 39)

**Last Known Good State:** Bake-off of `qwen4:35b-a3b-nvfp4` (released 2026-12-04) vs `qwen3.8:27b-mlx` / `qwen3.8:27b` on a 512gb-tier machine; findings in the model playbook ("Qwen4" section). Qwen4 wins prefill 4–6× (154K-token prompt in ~100s; dense 27B can't fit the 300s timeout) and blind translation 4/5; loses thinking-mode reliability (3/24 hard thinking items ran 13K+ tokens unanswered, not a temperature artifact). So 64gb/128gb `long_context` + `translation` (both think-off in prefs) → `qwen4:35b-a3b-nvfp4`; general/reasoning/vision/code stay on 3.8; 32gb (doesn't fit) and 512gb (untested vs glm-5.2) unchanged. `qwen4` added to `OLLAMA_SAMPLING_OVERRIDES` (temp 0.7, test-first). Unit suite 707 passed / 1 skipped; live MCP `local_summarize` (154K tokens, 3/3 correct, under 300s) and `local_translate` through the real server with the model pinned. README tier table + troubleshooting (Ollama ≥0.40.21, context-length truncation — verified Ollama truncates silently with a WARN) updated.

**Next Step:** Commit + PR, then release. Fleet machines need Ollama ≥0.40.21 before auto-pull can fetch the tag. Open follow-ups: (1) a release-gated long-context correctness case — the playground `summarize` path truncates to 50K chars, so it needs its own plumbing; (2) NVFP4 on older Apple chips (M1/M2) is unverified — `qwen4:35b-a3b-q4_K_M` (GGUF, honest vision/param metadata) is the drop-in fallback; (3) re-test when dense Qwen4-27B ships or Ollama improves Qwen4 decode (44 tok/s, MTP acceptance ~0.45). (4) Ollama version is unmanaged — `install.sh` only installs when missing, never upgrades, and the auto-puller's failure notification is generic. With both Ollama.app and Homebrew `ollama` installed, Restart Ollama / `start-local-models` launch Homebrew's (first on PATH); verified a stale 0.40.20 fails Qwen4 with `unsupported architecture`. Candidate fix: an Ollama min-version check (install.sh warning + menu bar notification naming the required version).

**Update (2026-12-08) — Ollama version check (follow-up 4, menu bar side).** Qwen4 repoint committed. The menu bar now detects an Ollama too old for the active profile without a version table: installed models via `/api/show` `requires` vs `/api/version` (verified live: a 0.40.20 server still reports `requires: 0.40.21` for Qwen4), never-pulled models via the pull's in-stream 412 (`OllamaTooOldError`; verified live, the 412 names no version). Runs after services start, each warm tick, and after Restart Ollama. One notification per (version, model), yellow `<version> — update needed` Ollama row (rendered and checked in light/dark), diagnostics name the binary Restart launches; a new server version clears verdicts + refused models' pull cooldown. Verified against real 0.40.20/0.40.21 servers (isolated ports, APFS-cloned model dir). Red-teamed (fresh sub-agent): fixed refusals recorded late under the wrong version, stale verdicts after a profile switch, one `/api/show` failure stalling the check, advice that ignored which binary Restart launches, `0.0.0` source builds, check-after-pull ordering, and order-dependent tests (`test_core.py` now passes alone). Unit suite 722 passed / 1 skipped. Open (from red-team, out of scope): keep-warm and MCP routing still target a model the running server can't run; `_ollama_outdated` is the data to skip it. Deliberately not done: install.sh changes (it runs once per machine; Ollama's own pull error already prints there; the fleet never re-runs it), auto-upgrading Ollama, and fixing which binary Restart Ollama launches (root cause of the PATH trap; open question: prefer newest, or prefer Ollama.app?).

## Checkpoint (2026-09-19) — laya typed-decision backend (branch `feat/laya-decision-backend`, PROFILES_VERSION 38)

**Last Known Good State:** New `decision` task + `laya` backend — laya (convaiinnovations), the open-weight implementation of the "Jev" System-One model class (state + typed questions → calibrated probabilities: choice/score/noul, no text generation). Spec: `docs/superpowers/specs/2026-09-19-laya-decision-backend-design.md` (design red-teamed before build; 4 must-fixes folded in). Shipped as a dedicated Flask service `app/laya-server.py` on internal-only port 8003, launched by start-local-models **after the client-skip early-exit** so it's resident only where it serves (server/offline, every tier ~1GB — not on clients that route to the desktop). `local_decide` MCP tool uses a **fail-loud laya-only resolver** (never pick_model's any-LLM cascade). `decision` deliberately absent from TASK_FILTERS/LLM_BACKENDS so decision/chat models never cross. All seams done (MCP + profile discovery branches, /api/test + playground card, network.conf/detect-wrapper LAYA_URL, menu bar dot + diagnostics + auto-restart, docs). Provisioning composes with existing HF autopull (laya-multilingual is a standalone repo; laya.load reads the standard HF cache — verified). Spike confirmed Apple Silicon/MPS, ~24s load / ~14ms inference. Full unit suite green (651); decision smoke passes live end-to-end on both tiers (profile-server → laya → typed answer). 9 commits.

**Next Step:** Implementation red-team in progress (2026-09-19); address findings, then push + PR + (on user's go) release. PROFILES_VERSION 38 will move the fleet; laya-multilingual auto-downloads (ungated, ~322M).

## Checkpoint (2026-08-17) — unfiltered → uncensored Qwen3.8-27B MLX (branch `feat/uncensored-qwen38-mlx`, PROFILES_VERSION 37)

**Last Known Good State:** One commit on `feat/uncensored-qwen38-mlx`. unfiltered task: dolphin3:8b → orcarouter's abliterated Qwen3.8-27B (gated HF repo, quants in subfolders — unloadable by repo id, so new `MLX_SUBFOLDER_REPOS` machinery downloads `--include "<quant>/*" --local-dir ~/.local/share/super-puppy/models/…` and the MLX config's `$HOME`-templated `model_path` points there; post-update.sh expands `$HOME` and bounces MLX when the merge appends entries). 6-bit on 64gb, 8-bit on 128/512gb, served `model_type: lm` (VLM path still hangs, mlx-lm #1256). Containment hardened: `uncensored` in ALWAYS_EXCLUDE, `get_eligible_tasks` caps abliterated models to unfiltered-only, MCP any-LLM fallback skips ALWAYS_EXCLUDE. Red-teamed (fresh sub-agent): caught a real blocker — profile-server discovery's HF-cache name mangling hid local-dir entries — plus the missing MLX restart; both fixed. Verified live on the 512gb-tier machine: full unit suite green (671 + new tests), post-update.sh merged + auto-restart picked up both served names on :8000, standalone load 7s (mmap), 17×23=391 sane, `test_everyday_unfiltered_stream` PASSED through the real profile-server → MLX stack. Gated-repo caveat: every machine needs an HF login that accepted the repo terms (docs/troubleshooting.md), and the current OAuth login expires 2026-08-21 — replace with a fine-grained token.

**Next Step:** Push branch + PR, merge, then release (vX.Y.Z) so the fleet picks up PROFILES_VERSION 37; laptop needs its HF login to accept the orcarouter terms before its auto-pull can fetch the weights.

## Checkpoint (2026-08-15) — image_edit → FLUX.2-edit (klein-9B), PROFILES_VERSION 35

**Last Known Good State:** Bake-off (3 edit tasks × Kontext / FLUX.2-edit klein-9B / Qwen-Image-Edit-2511-8bit, mflux 0.18.1) retired Kontext as the preset: flux2-edit matched its quality at 2.6× the speed and 13.6GB peak vs 31GB; qwen-edit re-synthesizes the whole frame through mflux (details in the model playbook, incl. "VLM judges confabulate edit-artifact grades — verify by eye"). All tiers' image_edit → `black-forest-labs/FLUX.2-klein-9B` (shares weights with 128/512gb image_gen; edit dispatch already existed via `mflux_edit_command`). mflux upgraded 0.17.4→0.18.1 (adds ERNIE, Ideogram 4, Krea-2 — gen-side bake-off NOT yet done). Unit suite 612 passed; live smoke + image-edit correctness green, output verified by eye.

**Update (2026-08-15, corrected rerun):** the first edit bake-off's "klein-9B" runs were silently the 4B — mflux `--base-model` without `--model` ignores the variant (playbook entry added; md5-identical outputs proved it). True 9B (explicit `--model`): edit 106s/24GB, quality indistinguishable from 4B on all three cases. **image_edit → FLUX.2-klein-4B on all tiers (PROFILES_VERSION 36)** — the verified quality at half the cost, weight-shared with the 64gb gen pick. Gen-side bake-off done (klein-4B/9B corrected, Qwen-Image-2512-8bit): qwen wins photorealism detail but garbles text via mflux-8bit and costs 4× — **gen picks unchanged**. Auto-pull now covers HF repos too (PR #35).

**Next Step:** Release (vX.Y.Z) — fleet picks up PROFILES_VERSION 36 + HF auto-pull; machines need mflux ≥0.17 for flux2-edit (all have it).

## Checkpoint (2026-08-14) — qwen3.8 adoption (branch `feat/qwen38-profiles`)

**Last Known Good State:** Two commits on `feat/qwen38-profiles` (off origin/main @ v1.6.2): (1) `model_has_vision()` accepts `ollama_projector_info` — Ollama ≥0.32 ships qwen3.8's vision encoder as a separate 888MB projector blob, zero `model_info` vision keys, honest signal moved to `/api/show`'s `projector_info` (`clip.has_vision_encoder`); `capabilities` still never trusted. Both Ollama discovery call sites wired. (2) PROFILES_VERSION 33→34: vision → `qwen3.8:27b` all tiers, 64gb/128gb text tasks → `qwen3.8:27b-mlx`, code picks unchanged; code TASK_FILTER unstuck (priority `coding`, include `qwen3` + `muse-glimmer`). Verified: 609 unit tests (pre-commit), live smoke + correctness 25 passed on a lower-tier machine (three vision color cases through qwen3.8:27b), `qwen3.8:27b-mlx` pulled and serving. Playbook updated (dotfiles): Ollama 0.32.12's MLX engine now passes real vision tests (0.30.10/0.32.7 "-mlx lies" entries are version-bound); split-projector detection entry added.

**Next Step:** Merge via PR and cut a release with `bin/release.sh`. The weights-don't-converge gap (red-team 2026-08-14) is CLOSED by the menu bar auto-pull path: `_maybe_autopull` (kicked after services start and on each warm tick) serially pulls the active profile's missing Ollama tags via streaming `/api/pull`, with an hourly per-model failure cooldown and progress on the Ollama menu row. Wire loop verified live (tinyllama re-pull → success; planner reports [] on this fully-pulled 128gb machine). Still noted (LOW, not blocking): `lib/models.py` trusts a `capabilities` key *inside* model_info (inert, pre-existing) three lines under the NOTE disclaiming it.

## Checkpoint (2026-07-23) — ds4 backend port, final live verification (Task 13)

**Last Known Good State:** Branch `feat/ds4-backend`, all 12 implementation commits plus this checkpoint. Full unit+deployment suite: 558 passed / 5 skipped (0 failures; the brief's Step 1 command needs `--with pillow` added for the two image-correctness tests — same gap as the documented CLAUDE.md test command, not a code bug). Live gates on the 512gb-tier machine all passed for real: ds4 provisioned via the branch's `install.sh` ds4 section (reused the pinned local ds4 checkout at `bd89932`, symlinked into `~/.local/share/super-puppy/ds4`, no rebuild/redownload needed); real `~/.config/mlx-server/config.yaml` migrated (glm-5.2 MLX entry removed, whisper/ui-venus untouched, `bin/migrate-mlx-config.py` re-run is a confirmed no-op, `bin/post-update.sh` full gate run live and idempotent); ds4-server launched via the branch's `start-local-models` (cwd-pinned, cold load 69s); `/v1/models` on :8002 → 200; MCP `local_generate(model="glm-5.2")` routed to ds4 and logged `backend="ds4"` in the activity DB; `local_models_status` lists `glm-5.2 | 380B (32B active) | 128K ctx | [ds4]`; profile-server `/api/models` reports `"backend": "ds4"`; `/api/test/stream` streamed glm-5.2's reasoning_content+content deltas through to a clean `{"done": true}`; `/api/diagnostics` shows `services.ds4: true`; the live correctness gate (`test_ds4_glm52_chat_correctness`) PASSED (not skipped); `tailscale serve status` confirms :8002 is not exposed (ds4 stays internal-only). Observed throughput ~10.7–12.7 tok/s (avg ~11.5 tok/s) across several live chat/stream calls. Full detail, raw command output, and the yaml backup path are in `.superpowers/sdd/task-13-report.md`.

**What changed on the live machine as part of verification (intentional, now the new steady state):** `~/.local/bin/*` symlinks (start-local-models, local-models-menubar, local-models-mcp-detect, local-models-mcp-auth, tailscale-status, post-update.sh, sp-doctor, sp-session-ping) now point at this worktree instead of the main checkout; the MCP server (:8100) and profile-server (:8101) were restarted running the worktree's code so the ds4 dispatch path could be exercised live; `~/.config/mlx-server/config.yaml`'s glm-5.2 entry is gone (ds4 owns it now) — backup at the path in the report. The menu bar app itself was left down throughout, per the dispatch's safety rails (was already down before this session; not relaunched) — so "menu bar shows the ds4 row green" was not visually verified, only its data source (`/api/diagnostics` → `services.ds4: true`).

**Not performed (out of scope for this single-machine dispatch):** Brief Step 4's laptop-side client-mode spot check (`local_generate` through the desktop's MCP from a second machine) — no laptop was available in this session. The desktop-side half (`tailscale serve status` excludes :8002) was verified.

**Next Step:** Merge `feat/ds4-backend` via PR (see `superpowers:finishing-a-development-branch`) — not done as part of this task, which was scoped to live verification plus this checkpoint commit only. After merge, cut a release with `bin/release.sh vX.Y.Z`: remember a shipped tag goes live fleet-wide within ~2 minutes, and `bin/release.sh` now exercises the ds4 correctness case as part of its gate. Once merged, re-run `bin/post-update.sh` (or let auto-update do it) so the live symlinks point at `main` instead of this worktree — they currently point at the worktree as a side effect of this verification.

## Checkpoint (2026-07-22)

- **Uncommitted in `install.sh` (4 changes, tested, ready to commit):** `hf auth login --force` when whoami fails (stale token no-ops the login → 401); post-install message branches on sp-doctor exit code; HF download loop counts failures instead of `|| true` false-success; failed downloads retry once with `HF_HUB_DISABLE_XET=1` (xet backend fails on large files — see model-playbook 2026-07-22 entry).
- **FLUX.1-Kontext-dev fully downloaded** (23.8GB root checkpoint was missing since an April partial; xet kept failing, HTTP fallback completed, verified vs remote etag).
- **ds4/GLM-Q2K experiment staged, comparison NOT yet run:** quant verified at the local ds4 checkout's `gguf/` (244GiB, etag-checked), ds4 binaries built. `experiments/ds4-bigbox-compare.sh` on `origin/experiment/ds4-integration` has two bugs — co-residency OOM (244+390GB > 448GB wired ceiling) and ds4-server needing cwd=$DS4_DIR for its Metal shader. Fixed staged runner exists (a staged `ds4-compare.sh`, ~30-40 min run) — port fixes onto the branch before writing up. User killed the first run for time; re-run when the box is free.
- **Morning hard-reset root cause** is in the model playbook (2026-07-22): Ollama scheduler blind to MLX residency → co-load OOM death spiral.

## Last Known Good State

MCP-first architecture working with 16 tools:
- `local_generate`, `local_review`, `local_vision`, `local_computer_use`, `local_image`, `local_image_edit`
- `local_transcribe`, `local_speak`, `local_translate`, `local_candidates`, `local_summarize`
- `local_embed`, `local_similarity_search`, `local_dispatch`, `local_collect`, `local_models_status`
- Menu bar app: service status, model profiles, playground, task preferences, auto-update (tag-based)
- Interactive `install.sh`: server/client setup, auth tokens, Tailscale walkthrough, profile-based model pulling
- Model Profiles UI (`profiles.html`) and Playground UI (`tools.html`) served by profile-server
- Single-instance lock, auto-update with crash rollback, session-based MCP auth
- Active param calculation for hybrid MoE (nemotron, deepseek, known-model lookup)
- GPLv3 licensed, prepared for public release

## Recently Fixed (2026-06-29)

- **`local_vision` routed to a blind model.** Ollama's `-mlx`/`-mlx-bf16` tags advertise `capabilities:["vision"]` but ship no vision tower and silently hallucinate. Fixes: `model_has_vision()` detects via `model_info` vision keys only (never the lying `capabilities` array); `pick_model`/`_pick_model_for_task` are capability-gated so a vision pref that resolves to a tower-less model is skipped; vision presets repointed to GGUF `qwen3.6:27b` (PROFILES_VERSION 27→28); an unresolvable model override now errors instead of silently substituting.
- **Correctness harness** (`tests/test_tools_correctness.py`, `correctness` marker): asserts each tool's chosen model actually honors its input (e.g. solid-color image → model names the color). Excluded from the default run; `bin/release.sh` runs it on version bumps. Proven to fail on the broken `-mlx-bf16` model.
- **All tiers' vision → GGUF `qwen3.6:27b`** (PROFILES_VERSION 28→29). The `:8000` MLX path can't serve vision reliably (see below), so `32gb`/`512gb` were repointed off `qwen3.5-small`/`qwen3.5:122b` to the GGUF tag that's verified working end-to-end.
- **Correctness harness extended** to chat, summarize, transcription (real speech fixture), and embedding — plus xfail(run=False) trackers for the two known-broken tools below.

## Known Issues — `:8000` MLX-openai-server (as of 2026-07-02)

Root cause: **mlx 0.31.2 made compute streams thread-local**; mlx-openai-server loads a model on one thread and generates on another, so array eval crashes/hangs (`There is no Stream(gpu, 1) in current thread`; mlx-lm #1256, structural fix PR #1088 closed unmerged). No released version combo fixes it (mlx 0.31.2 is newest; deps forbid downgrade). Verified tool matrix on a clean server:

| Tool | Backend | State |
|---|---|---|
| vision, image_gen | Ollama | ✅ works |
| transcription (whisper) | :8000 | ✅ works |
| text chat (Qwen models) | :8000 | ✅ works |
| text chat (`llama-3b`, Llama arch) | :8000 | ❌ `Stream(gpu,1)` — but **unused** (health-check only) |
| **computer_use** (multimodal VLM) | ~~:8000~~ → **mlx_vlm subprocess** | ✅ **FIXED** — see below |
| **tts** (`local_speak`) | mlx-audio | ✅ **FIXED** — GPU-tracking dict KeyError'd on non-ollama/mlx backends; now a defaultdict |

### computer_use fix — one-shot mlx_vlm subprocess (`lib/mlx_vlm.py`)

Rather than the persistent `:8000` server (which hangs), MLX grounding
models are now dispatched as a one-shot `mlx_vlm generate` subprocess —
load + generate in a single process/thread, sidestepping the thread-local
stream bug (same pattern as mflux/mlx-audio). Shared by the MCP server
(async) and profile server (sync). Output is normalized: UI-Venus/Qwen-VL
`Click(box=(x,y))` (0-1000 space) → pixel-coord JSON click action.
`install.sh` installs a dedicated `mlx-vlm` uv tool env with torch +
torchvision. Verified end-to-end (MCP tool + profile-server + harness).

Remaining `:8000` notes (not blocking any tool):
- `llama-3b` (Llama arch) still `Stream(gpu,1)` on `:8000`, but it's the
  unused startup health-check model. SP's MLX status is liveness-only
  (`/v1/models`), so it reports "up" regardless — no false-down.
- The persistent-server LM/whisper paths that DO work (Qwen text,
  transcription) are unaffected. Track mlx-lm #1256 for the real fix.

## Next Steps

### Auto-Update: Remaining Items
- **Heavy MCP user**: 10-minute max deferral may interrupt long inference jobs. Consider longer ceiling or smarter detection.
- **`post-update.sh` only reloads the LaunchAgent when `ProgramArguments` changes**, so edits to any other plist key (`KeepAlive`, `ProcessType`, …) sit on disk without launchd ever picking them up. Widen the comparison to the whole plist.

~~**`KeepAlive` policy**: `SuccessfulExit: false` means a clean exit (0) permanently kills the app.~~ **Done** — the intentional-quit marker this asked for already exists (`stay_down`, added in `ad3ef7d`), and `app/super-puppy.c` ends in `return 1` unconditionally, so a Python-level `exit(0)` can never reach launchd as success. Exit 0 means a deliberate Quit and nothing else. Leaving this listed as open cost real debugging time on 2026-08-09.

### MCP Server Improvements
- Add `/health` endpoint returning service status, model counts, memory pressure
- Add progress notifications for first-time model loads (30-60s waits with no feedback)
- Add `computer_use` to default `mcp_preferences.json`

### Operational
- Add `--status` MCP server check to `start-local-models --status`
- Add `--help` to all bin/ scripts
- Add disk space check before model pulls in install.sh
- Add log rotation for `/tmp/local-models-*.log` files

### Testing
- 198 unit tests passing (53 deployment + 33 core + 47 MCP + 56 profile + 4 playground + 5 remaining)
- `local_computer_use` needs e2e test coverage
- Laptop-away fallback path needs testing
