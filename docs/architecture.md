# Architecture

Super Puppy is a local AI model server for Apple Silicon, managed from the macOS menu bar. It exposes models via standard APIs (Ollama, OpenAI-compatible) and MCP tools for Claude Code.

## Components

```
┌─────────────────────────────────────────────────────┐
│  SuperPuppy.app (menu bar)                          │
│  ├── menubar.py          rumps-based menu bar app   │
│  ├── profile-server.py   Flask: Profiles + Playground│
│  └── manages:                                       │
│      ├── Ollama          localhost:11434             │
│      ├── MLX server      localhost:8000              │
│      ├── ds4-server      localhost:8002 (512GB tier)  │
│      ├── laya-server     localhost:8003 (decisions)   │
│      └── MCP server      localhost:8100              │
└─────────────────────────────────────────────────────┘
         │ tailscale serve (optional)
         ▼
  https://{fqdn}:{port}  ← remote clients
```

### Menu bar app (`app/menubar.py`)

The central coordinator. Launches via a native macOS app bundle (`SuperPuppy.app`) so it appears in Cmd-Tab. Manages the lifecycle of Ollama, MLX, ds4 (512GB tier), laya (typed decisions, every tier), MCP, and profile server processes. Handles auto-update, mode detection (server/client/offline), service health monitoring, and Tailscale remote access toggling.

### MCP server (`mcp/local-models-server.py`)

Persistent streamable-HTTP service on port 8100. Discovers models from Ollama, MLX, ds4, and laya at startup and every 30s after, so late-starting backends and newly pulled models appear without a restart. Exposes 18 tools (generation, vision, image, audio, video, embeddings, typed decisions via `local_decide`, etc.) as MCP resources. Requires bearer token auth — fails closed without a token — on every route but `/api/mcp-models` (the media models' names, read without the token by the menu bar on this Mac and by releases before v1.0.21 checking whether the desktop is up); `/gpu` and `/activity` needed none through v1.13.0. Session IDs are tracked per-connection.

It also serves the local API (`lib/local_api.py`): `/v1/chat/completions`, `/v1/embeddings` and `/v1/models` at `http://127.0.0.1:8100/v1`, for software on that Mac. The server runs on every Mac in every mode. In Remote it passes API requests to the desktop's server (`lib/mac_to_mac.py`), and runs them on its own backends when the desktop can't. See the [guide](local-api.md) and the [design](superpowers/specs/2026-12-12-local-api-design.md).

### Profile server (`app/profile-server.py`)

Flask app serving the Profiles UI and Playground. Fixed port 8101 on desktop, random port on laptop. The Playground is a PWA installable on phones/tablets. Bearer token auth required on every request except the static phone pages (Playground, Models, Activity, and the web app's manifest, service worker and icons), which hold no data and must load before a home-screen app can ask for its link; every `/api/` route requires it. Share links carry the token in the URL fragment, which never reaches the server, and the server's log redacts `token=`. There is no localhost shortcut, because `tailscale serve` forwards remote requests as if they came from `127.0.0.1`. The menu bar's WKWebView injects the token via `window.__SP_TOKEN__` and an `Authorization` header on the initial nav request. Refuses to start without `MCP_AUTH_TOKEN` (`SP_ALLOW_NO_AUTH=1` is the explicit dev/test escape hatch).

### Shared library (`lib/models.py`)

Single source of truth for model constants, task definitions, capability filters, and config paths. Used by all three Python components to ensure consistent behavior.

## Networking

All services bind to `127.0.0.1`. Remote access uses Tailscale exclusively — no mDNS, no LAN binding. The menu bar's "Remote Access" toggle manages `tailscale serve`, which proxies local ports with automatic TLS:

| Port | Service |
|------|---------|
| 8100 | MCP server |
| 8101 | Profile server / Playground |

Ollama (11434) and MLX (8000) are internal-only too: neither checks a token, so serving them let any tailnet device run models without one. A client's profile server gets its model list from the desktop's profile server only (an empty list when that refuses or is unreachable) and forwards every model call there, and a client's own MCP server uses only its local backends, or sends tool calls and local API requests to the desktop's MCP server. ds4-server (8002, glm-5.2 on the 512GB tier) is internal-only and never added to `tailscale serve`; remote clients reach glm-5.2 through the MCP server (8100) and profile server (8101). laya-server (8003, typed decisions) is likewise internal-only — but unlike ds4 it runs on every tier (it's ~1GB), resident only where it serves (server/offline mode, not on a client that routes decisions to the desktop).

Both the MCP server and profile server enforce bearer token auth on every request except the few routes listed under each server above. There is no localhost shortcut: `tailscale serve` proxies remote requests as if they originated from `127.0.0.1`, so trusting the loopback address would silently bypass auth for any tailnet peer. Native `<img>`/`<audio>`/`<video>` elements that can't set headers may pass `?token=` on GETs only.

## Usage Telemetry Data Flow

Every machine logs its own requests locally (`lib/activity.py`, SQLite at `~/.config/local-models/activity.db`); nothing here leaves the user's own tailnet. Attribution and fleet rollup:

```
Claude Code (laptop) ──MCP, X-SP-Client: jerry-laptop──▶ MCP server (fleet server)
                                                            └─ activity.db (machine='jerry-laptop')
SessionStart hook ──▶ sp-session-ping ──▶ laptop's own activity.db (source='session')

menubar heartbeat (laptop, every 15 min)
  └─ POST https://{fqdn}:8101/api/fleet/report  (7-day usage summary + sp-doctor audit)
                                                            └─▶ fleet server: fleet_usage, fleet_machines

Fleet view (app/activity.html, GET /api/fleet) ◀── fleet server aggregates all machines' reports
```

The MCP server reads the `X-SP-Client` header off each request (validated, `unknown-client` if absent/invalid) to attribute usage to the calling machine rather than folding it into the server's own hostname. The menu bar's heartbeat is fire-and-forget and fails silently — an unreachable fleet server just leaves that machine's `last_seen` stale in the Fleet view, which is itself a signal. See `docs/usage-telemetry.md` for the full design and `sp-doctor` usage.

## Server / Client Model

| Mode | Condition | Behavior |
|------|-----------|----------|
| **Server** | `IS_SERVER=true` in network.conf | Runs all services locally. Tailscale exposes the MCP and profile servers when Remote Access is on. |
| **Client** | Server reachable via Tailscale | Every client on the Mac uses its own MCP server, which sends tool calls (with their files) and local API requests on to the server's. |
| **Offline** | Server unreachable | Falls back to local Ollama/MLX. |

Clients discover the server by querying `tailscale status --json` for a peer matching the configured `TAILSCALE_HOSTNAME` (the menu bar app, `resolve_desktop_tailscale`). The MCP wrapper script (`bin/local-models-mcp-detect`) launches a Mac's own MCP server against its own backends only.

## Auto-update

The menu bar app fetches git tags every 2 minutes. When a newer tag exists:

1. Verifies the tag's GPG/SSH signature against the **existing** `allowed_signers` (current trust root must approve the next one — see Trust root rotation below)
2. Saves pre-update commit hash and service health snapshot
3. Installs any new `allowed_signers` shipped in the verified tag
4. Checks out the tag (detached HEAD)
5. Exits non-zero so launchd's KeepAlive restarts on new code

Crash rollback: if the app dies within 90 seconds of an update (`UPDATE_CRASH_WINDOW`), it checks out the previous tag.

**Trust root rotation.** A tag may carry an updated `config/git/allowed_signers`. We verify the tag against the current file *first*, then install the new file only if verification passed. Rotations therefore have to ride a tag signed by the *outgoing* key — old installs upgrade through it, then accept the new key on the next round. Verifying *after* installing the new file would let any pushed tag self-approve, defeating the entire signed-update model.

## Security Model

- **Auth**: MCP server and profile server both require a bearer token (`MCP_AUTH_TOKEN`, sourced from 1Password) on every request except the few routes listed under each server — no localhost shortcut. Both fail closed: refuse to start without a token unless `SP_ALLOW_NO_AUTH=1` is set explicitly.
- **Network**: All services localhost-only. Tailscale provides encrypted, peer-authenticated remote access. `tailscale serve` listens on https only.
- **Files in Remote**: a laptop's server sends a tool call's input files to the desktop's `POST /forward`, which needs the token like every route. The laptop applies the tools' path and extension rules first, so a file they would refuse never leaves it. The desktop keeps the files in a private folder for the length of the call, decides from its own table (`lib/tool_files.py`) which arguments are files, and refuses any whose file wasn't sent. A call that comes straight to `/mcp` through `tailscale serve`, as older laptops send, is refused if it uses files: its paths mean the caller's disk but would resolve here. It's recognized by the `X-Forwarded-*` headers, which `tailscale serve` sets itself; `Host` is the caller's choice.
- **Path validation**: MCP tools that accept file paths validate them against `$HOME` and `/tmp` — no traversal outside these roots. Roots configurable via `MCP_ALLOWED_PATHS` in `network.conf`. Per-tool extension allowlists (`_IMAGE_EXTS`, `_AUDIO_EXTS`, `_VIDEO_EXTS`, `_TEXT_EXTS`) gate the file types each tool can read, so a prompt-injected call can't feed `~/.ssh/id_rsa` or `~/.aws/credentials` to a model.
- **Playground path restriction**: The Playground web UI restricts file access to `/tmp/` only (uploaded files), with an extension allowlist, a 100 MB cap, and a randomized basename per upload.
- **Computer use**: `local_computer_use` requires the caller to supply `screenshot_path`. There is no auto-capture — that would let a tailnet peer with a leaked token harvest screenshots silently.
- **Update verification**: Auto-update refuses unsigned git tags. Verification runs against the existing `allowed_signers` *before* any new trust root from the tag is installed (see Auto-update / Trust root rotation).
- **Install script**: Hostname inputs validated against DNS-safe characters. Config writes use grep+append (no sed injection).

### Known Limitations

- **Single shared bearer token**: All clients share one auth token. No per-user accounts, quotas, or audit trail. Revoking one user's access requires rotating the token for everyone. Tailscale ACLs provide per-device access control as a partial mitigation.
- **Auto-update polling**: Fetches git tags from GitHub every 2 minutes. Disable with `AUTO_UPDATE=false` in `network.conf`.

## Task System

Profiles map task types to models. Defined in `lib/models.py`:

- **Standard tasks**: `code`, `general`, `reasoning`, `long_context`, `translation`
- **Special tasks** (matched by model capability): `vision`, `computer_use`, `image_gen`, `image_edit`, `video`, `transcription`, `tts`, `embedding`, `unfiltered`, `decision`

Task filters and the `model_matches_filter()` function are shared across all three Python consumers.

## Key Files at Runtime

| What | Where |
|------|-------|
| Profiles | `~/.config/local-models/profiles.json` |
| MCP preferences | `~/.config/local-models/mcp_preferences.json` |
| Network config | `~/.config/local-models/network.conf` |
| Auth token | `~/.config/local-models/mcp_auth_token` |
| MLX server config | `~/.config/mlx-server/config.yaml` |
| Menu bar log | `/tmp/local-models-menubar.log` |
| Instance lock | `~/.config/local-models/menubar.lock` |
