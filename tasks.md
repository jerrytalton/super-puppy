# Super Puppy — Tasks

## Checkpoint (2026-12-12) — Files in Remote (branch `feat/remote-files`, on top of `feat/local-api`; not released)

**Last Known Good State:** In Remote, every tool runs on the desktop with the laptop's files, and results are saved on the laptop. The local API has images and audio (generate, edit, speech, transcription). All clients on a Mac use `127.0.0.1:8100` in every mode. Tested with two real servers on one Mac: stand-in models for the failure cases, and real ones for image, edit, vision, speech, transcription, review and search. Also fixed: an image saved over an existing file now replaces it (mflux saved `name_1.png`, and the old file was reported); a tool that fails no longer damages the file it was saving over; and cancelling an image in Local no longer lets the next one load beside it. A fresh agent reviewed the code, and its findings are fixed.

**Not tested:** between two Macs over Tailscale, and the menu bar changes in the running app.

**Next Step:** After release, from a laptop in Remote: an image, a transcription, speech, and a cancel, through Claude and through the API. Restart Claude Code first; open sessions keep the desktop's address.

## Checkpoint (2026-12-12) — Local API (branch `feat/local-api`; not released)

**Last Known Good State:** Software on any Mac uses `http://127.0.0.1:8100/v1` in every mode: chat, streaming, tool calls, structured output, images in messages, embeddings. In Remote it runs on the desktop, else here. Tested with the real `openai` client over stand-ins, and over real Ollama and MLX models with two servers on one Mac, including cancels, over-long prompts and a desktop killed mid-reply. A fresh agent reviewed the code; its findings are fixed except one, noted below. A laptop's MCP server now runs in Remote too.

ds4 was tested directly on the desktop: streamed tool calls and token counts work, `response_format` is ignored (so refused), and a prompt that's too long is refused.

**Not tested:** between two Macs over Tailscale.

**Next Step:** After release, from a laptop in Remote: `code`, `general`, `vision`, `embedding` through the API.

**Found, not fixed:** A streamed reply cut short by `stop` has no token counts (documented). The MCP tools' own Ollama chats (`chat_ollama`) don't send `truncate: false`, so a GGUF model given a prompt that's too long drops part of it and answers anyway.

## Checkpoint (2026-12-12) — Remote safety fixes (branch `fix/remote-file-safety`; not released)

**Last Known Good State:** Two bugs in Remote. Switching to Local could SIGTERM a Claude session: the lookup for a running server on port 8100 also matched clients connected to it. And the desktop resolved a laptop's file paths on its own disk, so tools failed, saved to the wrong Mac, or read the wrong file; such calls are now refused with a message. Both tested with real processes.

**Next Step:** Release, then from a laptop in Remote confirm `local_vision` is refused and `local_generate` works (the headers it relies on were checked in Tailscale 1.106.3's source, not on the live desktop). Then the larger change: every Mac runs its own MCP server, which forwards to the desktop, carries files, and serves a standard API at `127.0.0.1:8100/v1`. Design on branch `docs/remote-files-design`.

## Checkpoint (2026-12-11) — Phone access, backends off the tailnet, auth hardening (branches `fix/phone-playground-access`, `fix/stop-serving-backends-to-tailnet`, `fix/auth-hardening`; not released)

**Last Known Good State:** The iPhone Playground answered `{"error": "unauthorized"}` on every reload and home-screen launch. `fix/phone-playground-access`: the static phone pages load without the token (`/api/` unchanged; no framing), the Playground keeps a verified token in localStorage and asks for a pasted link otherwise, share links use `#token=`, Tools → Copy Phone Link, the profile server's log redacts `token=`; and, found in review, output stashed during a tool switch was restored as raw HTML (model output could run script and read the token) and a run that finished on another tool never stopped its timer or `/api/gpu` poller. `fix/stop-serving-backends-to-tailnet`: Remote Access serves only 8100/8101 (MLX on 8000 answered the tailnet with no token), the MCP wrapper and client-mode model list no longer reach the desktop's backends directly, and on/off removes only Super Puppy's own `tailscale serve` entries (it used to `reset` everything, other apps' too) and says when that failed. `fix/auth-hardening`: the MCP's `/gpu` and `/activity` need the token (callers send it; a refusal is logged; a running MCP that rejects the token isn't adopted), token checks are constant-time, `esc()` escapes quotes, and `tests/test_remote_access.sh` checks what's served with and without the token. Each branch was red-teamed and its findings fixed; the suites pass, as do all three merged (973 before the review fixes). Not yet tried on an iPhone.

**Next Step:** Merge and release, toggle Remote Access off and on once on the desktop (drops the old 8000/11434 entries), then run `bash tests/test_remote_access.sh`: against v1.13.0 it failed exactly the 7 checks these branches fix. On the iPhone: delete the old home-screen icon, open a fresh 📱 Share link in Safari, add it to the home screen, paste the link once in the app. Delete the old `token=` lines in `/tmp/local-models-profile-server.log`. Left alone: `_mcp_recently_active` and `/api/gpu`'s `other_active` ignore ds4, so a glm-5.2 request doesn't hold off an update; `test_html_escaping.py` and `test_playground_stash.py` skip without node.

## Checkpoint (2026-12-10) — MCP restart on lib/ changes (branch `fix/mcp-restart-on-lib-changes`; not released)

**Last Known Good State:** An update restarted the MCP server only when `mcp/` changed, so v1.12.1 (only `lib/` and `app/`) left every updated machine serving v1.12.0's model discovery. `_mcp_code_changed` now checks `lib/` too, tested against a real git repo.

**Next Step:** Ships with the next release, and works from the update after it. Until then, Tools → Restart on each machine moves its MCP server to v1.12.1.

## Checkpoint (2026-12-10) — Profiles page downloads (released in v1.12.1, PR #52)

**Last Known Good State:** On a 128GB Mac updating to v1.12.0, the Downloads panel read "13.55 GB of 11.44 GB" for FLUX 3. Fixed, test-first:
- The size listed only the repo root (the tree API needs `recursive`), and the page's pull ignored `hf_download_args`, so it fetched 43GB instead of 20GB.
- The page listed the auto-puller's running download as "interrupted"; Resume killed it and started a second one. It now shows as running with no buttons, and a second pull is skipped.
- A pull counted as done by cache size, so files outside its scope could finish it with a needed file missing. Now only `hf` exiting 0 does.
- A partial left by a killed download (hf 2.x never resumes or deletes them) made the auto-puller retry a complete model hourly and hid it from model discovery. Partials beside a finished blob are now ignored.

Unit suite 933 passed / 1 skipped; panel rendered at 1100px and 390px; sizes and progress checked against the real cache.

**Found, not fixed:**
- hf 2.x stores xet downloads in a shared `hub/blobs/` and symlinks to it from the repo. `_hf_cache_bytes` skips symlinks, so an MLX model downloaded that way would show as ~0 GB. None on the 128GB Mac are yet.
- The pull worker's 180s stall watchdog assumes a restart resumes mid-file; with hf 2.x it restarts the file. Its comment in `_pull_worker_hf` is out of date too.
- `test_api_test_media_jobs_wait_for_one_running_in_another_process` fails when `tests/test_profile_server.py` runs alone (also on v1.12.0) and passes in the full suite.

**Next Step:** None; the items above are open.

## Checkpoint (2026-12-10) — Remote shows the desktop's profile (branch `feat/remote-shows-desktop-profile`, on top of `fix/remote-mode`; not released)

**Last Known Good State:** In Remote, the Models page and the Playground used this Mac's profile while Claude's tools used the desktop's (General: qwen3.8 shown, glm-5.2 in use). Both pages and the menu now read the desktop's profile live and follow changes within about 10s. Checked in Chrome against two real profile servers and, read-only, against the 512GB desktop.

**Known, not changed:** Pre-load Models doesn't work from the page: `warm()` in `profiles.html` sends no token, gets a 403 and says "Already loaded". It's hidden in Remote.

**Next Step:** Ships with the next release, after `fix/remote-mode`.

## Checkpoint (2026-12-10) — Remote mode with a wrong token (branch `fix/remote-mode`; not released)

**Last Known Good State:** A laptop whose token didn't match the desktop's was offered Remote, because the reachability check fell back to `/api/mcp-models`, which needs no token. Claude was then pointed at a server that refused every call, and the Models page read "undefinedGB". The menu bar now asks `/mcp`, stays local and says "token rejected"; the page names the problem. Switching modes no longer re-picks a profile by RAM (a Custom profile marked 128GB beat the 128GB preset).

**Known, not changed:** `https://{fqdn}:11434` answers 403 to every request: Ollama, bound to localhost, refuses the Tailscale name as Host. SP's own tools don't need it (they go through 8100/8101), but direct API use does. `start-local-models`' `server_is_reachable` probes the same port over plain http, which always fails, so a client never skips its own servers. Don't just repair that probe: the menu bar's token-rejected fallback runs the same script, and would then start nothing (it would need `--local`).

**Next Step:** Ships with the next release.

## Checkpoint (2026-12-09) — media model upgrades + model scan follow-ups (branch `feat/media-model-upgrades`, PROFILES_VERSION 40; unreleased, not pushed)

**Last Known Good State:** The 2026-12-08 model scan's items, worked in the user's order 6, 3, 4, 2, 1:
- **6 (TTS, images), done.** Fish Audio Drama 3 TTS on 128/512GB with shipped reference voices. Images: Ming-Image-0.2-Design generates on 128/512GB, FLUX 3 Klein on 32/64GB, FLUX 3 Klein edits on 64/128/512GB (user's decision). mflux pinned to 0.24.0 (the menu bar upgrades installed copies), every mflux run caps MLX's buffer cache at 2GB, FLUX 3 and Ming draw from prompts the vision pick expands with their vendors' upsampler prompts. FLUX 3 is gated: klein-4B downloads as its fallback, the pickers (playground download-on-demand included) use it until FLUX 3's weights are on disk, and a 401 notifies with the license URL. Red-teamed (fresh sub-agent); fixed: the playground picking an undownloaded gated FLUX 3 (blocker), no license guidance, a raw FileNotFoundError when mflux is too old, fixed step counts overriding mflux's per-model schedules (klein ran 20 steps, 5× its own), parallel image calls on 32GB (MCP now runs one at a time), 12MP edits (507s on an M3 Ultra; edits now run at ≤1MP), plus nits.
- **3 (transcription), done.** Cohere Transcribe 2.0 takes calls naming one of its 14 languages; Whisper v3 turbo the rest.
- **4 (32GB), done.** qwen3.5-small stays (beats mimo-v2.6:9b). The bake-off found thinking-on (the default) broken through the MCP's 4096-token cap (70% of prompts returned only reasoning; code 11/40 vs 38/40 off), so the 32gb preset turns thinking off for its text tasks.
- **2 (code), done.** Code runs on `qwen3.8:27b-mlx` on 64/128/512GB, thinking on (the qwen3.6 coding tune's 0/40 with thinking was the 4096 cap, not thinking). `local_generate`, `local_review` and `local_candidates` default to 8192 tokens; Ollama/MLX chat requests time out at 600s.
- **No-answer replies are errors, cut-off answers are marked.** `lib/chat_replies.py` holds the rules for both servers (MCP chat functions, `local_vision`, Playground `_chat`). MLX Qwen entries keep no reasoning parser (mlx-openai-server 1.7.0's `qwen3_5` parser drops the answer).
- **1 (512GB GLM-5.3), paused.** The 197 GiB GGUF download stopped early; ds4 main is built separately from the pinned `glm5.2` build. Ask the user before touching a running ds4.
- **Red-team findings, fixed:** EXIF-rotated portrait edits and the 4MP reference (edits now get an upright ≤1MP copy, 73s vs 507s for a 12MP photo on an M3 Ultra), a literal `</think>` cutting answers, Activate dropping `fallbacks`/`warm`, Voxtral ignoring `ref_audio` (shared cloning rule), token budgets and the cut-off marker, the license notice repeating after restarts, image picks on an old mflux (binary gate), Playground/vision reply parity, a cross-process image/video lock, the README footnote clash and the 32GB thinking-off surviving a tier move.
- **Decided (user, 2026-12-09):** ship FLUX 3 as the 32GB image pick (klein-4B fallback). Still unmeasured on a base-chip Mac.
- **Second red-team (fresh sub-agent) of the fixes, all addressed:** cancelling a queued MCP image/video call froze the whole MCP server until the Playground's job ended (macOS blocks `close()` on a file another thread is `flock()`ing; the lock is now polled, and a cancelled call holds it until its generator exits); the Playground's streamed chat (`_chat_stream`, how its chat tools run) now sends reasoning as `thinking` events and judges replies by `lib/chat_replies.py` (verified live on MLX, Ollama and ds4); the Playground UI sends the profile's pick as `model`, which now counts as unnamed (clone and binary-gate fallbacks match the MCP), and a named image model with no binary fails before the upsampler; only a download the Hub refused gets the license notice; the menu bar's activation uses `merge_profile_picks`; translate/dispatch/vision take `max_tokens`; one shared `thinking_default`; edit-copy hardening (16px floor, palette images, off the event loop). Not fixed: `capped_edit_size` rounds each side to 16 separately (0.45% stretch for 4:3, 2.8% at 8:1).
- **Fixed (pre-existing):** every fresh install ran the 64GB picks: the seeded `profiles.json` says `"active": "64gb"`, `install.sh` never activated the profile it pulled, and `_ensure_active_profile` kept any valid active profile. `install.sh` now activates its profile after the downloads (`lib.models.activate_profile`), and the menu bar's first start, with no `profiles.json`, activates the RAM pick (the "skip" path). Install glue checked by running its snippet with system `python3` against a scratch config. Not changed: Remote/Local still activates the RAM pick, overriding a manual choice.
- **Fixed (pre-existing, found checking the code pick):** Ollama's `/api/tags` has no `parameter_size` for safetensors (MLX-engine) tags; the Playground guessed 2 bytes a parameter (qwen3.8:27b-mlx 9.1B, under reasoning's 10B floor; qwen4 nvfp4 18B) and the MCP showed 0B. Both now use `/api/show`'s `general.parameter_count` (`ollama_total_params_b`; matches every label that exists). And `active_params_b` parses "-a3b" before requiring expert counts, which those tags lack (qwen4 nvfp4: 3B active, not 56.8B). Open (pre-existing, cosmetic): the 32GB preset gives qwen3.5-small (9B, 32K context) reasoning and long_context, whose filters (10B active, 64K context) exclude it, so it's missing from those tasks' lists on the Profiles page; the pickers don't consult the filters for chat tasks.
- **Merged:** PR #49 (Tools → Restart and Quit end the process) is on main. No separate v1.11.1: it ships with this branch, which carries the test isolation `release.sh` needs.
- **Live recheck (2026-12-10, after Tools → Restart onto this branch, which also restarted the MCP):** through the running Playground with UI-shaped requests: streamed chat answers "391" with thinking events on ds4 (glm-5.2), Ollama (qwen3.8:27b-mlx) and MLX (qwen3.5-small); vision (qwen3.8:27b) "Fox"; a Drama 3 clone 14s; a FLUX 3 edit of an EXIF-portrait phone photo 84s, upright 880×1168, verified by eye.
- **Fixed (pre-existing, found in the recheck):** a Profiles page opened right after a restart showed glm-5.2 as broken and offered to download laya-multilingual (whose download finished at once and changed nothing): the profile server built its model list before ds4 and laya were up and cached it 60s. Such a list is now cached 5s, and the missing-model check counts an HF repo on disk as present. The page also re-reads its model list after a download it never saw running (checked in headless Chrome against the live page: 0 refreshes before, 1 after, still 1 for a download seen running).
Unit suite (`-m "not smoke and not slow and not correctness and not e2e"`) 904 passed. Live smoke (`-m "smoke and not slow"`, the branch's Playground code against the running backends) 11 passed, 3 skipped (32GB-tier models not pulled here). Earlier counts in this checkpoint included `tests/test_e2e.py`, which the old command didn't exclude (read-only against the running servers).

**Next Step:** Push + PR + merge this branch, then release from main (with the user's approval). Then GLM-5.3 with the user's go-ahead, and a laptop (64/128GB) check of memory, speed and the 8192-token default under the 600s timeout.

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
