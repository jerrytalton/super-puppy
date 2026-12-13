# Files in Remote — design

**Status:** built on branch `feat/remote-files` · **Date:** 2026-12-12, against v1.14.1 · **Shares a foundation with:** [Local API](2026-12-12-local-api-design.md)

## Problem

In Remote, the menu bar points Claude straight at the desktop's MCP server. Fourteen of the 18 tools
take or write file paths, and the desktop resolves those paths on its own disk. Checked 2026-12-11 from
a laptop in Remote:

| Call | Result |
|---|---|
| `local_vision` on an image in the laptop's `/tmp` | `File not found` |
| `local_speak` | audio saved on the desktop, path reported as if local |
| `local_summarize` on a path that exists on both Macs | **the desktop's copy was read, with no warning** |

A remote caller can also read any allowed file type under the desktop's home directory, and write an
output anywhere under it.

Two more failures share the cause, which is that the address Claude uses changes with the mode:

- The menu bar rewrites only `~/.claude.json`. A second Claude account and Codex on the same laptop stay
  on `http://127.0.0.1:8100/mcp`, where nothing listens in Remote, so they have no local models at all.
- A running client keeps the address it started with, so switching modes cuts off its tools.

## Goals

1. In Remote, every tool reads the caller's files and saves results on the caller's Mac.
2. SP never silently uses a same-named file on the wrong Mac.
3. Every client on every Mac uses one address, which never changes.
4. If the desktop is unreachable, work runs on the caller's Mac, and the reply says so.

**Not a goal: choosing a Mac per request for speed.** Measured 2026-12-11, M5 Max 128GB against M3 Ultra
512GB, same models, network included:

| | M5 Max laptop | M3 Ultra desktop |
|---|---|---|
| qwen3.8:27b-mlx writing, rested → sustained | 213 → 125 chars/s | ~250 chars/s throughout |
| Four requests at once | 111s | 24s (split across both Macs: 39s) |
| FLUX 3 / Ming image | 64s / 82s | 46s / 59s |
| Read a 12K-token prompt, qwen3.8 | 14s | 21s |
| Transcribe, embed, decide | 0.01–0.45s | 0.12–0.70s |

The laptop's wins are about 6s on long prompts and fractions of a second elsewhere. Section "Later" says
when to look again.

## Design

Every Mac always runs its own MCP server, and clients only ever talk to that one. When the Mac is in
Remote, its server **forwards** each tool call to the desktop, and the files travel with it.

```
Claude / Codex ──▶ this Mac's MCP (127.0.0.1:8100)
                     ├─ Local:  run the tool here, as today
                     └─ Remote: POST /forward to the desktop: arguments + input files
                                ◀── reply + output files, saved at the caller's paths
```

### 1. Who decides where calls go

The menu bar keeps that decision. It writes `~/.config/local-models/mcp_route.json` whenever the answer
changes, and the MCP server reads it on every call, so switching modes restarts nothing.

```json
{"state": "remote", "reason": "", "desktop_name": "super-puppy", "desktop_url": "https://<fqdn>:8100"}
```

| `state` | Calls run | Note in the reply |
|---|---|---|
| `remote` | On the desktop | none |
| `fallback` | Here | yes, with `reason`: desktop unreachable, too old to forward to, or it refused this Mac's token |
| `local` | Here, because the user chose Local | none |

The desktop's address stays in the file in every state, so `local_collect` can still ask for a job started
before a switch. The address is this tailnet's peer name from `tailscale status`. The desktop
(`IS_SERVER=true`) writes `local`.

The state is `remote` while the desktop is reachable, takes this Mac's token, and serves the local API (one too old
answers `GET /v1/models` with 404). A desktop that is only slow stays `remote`, and each call finds out for itself.

### 2. Forwarding a call

`FastMCP.call_tool` is the single point every tool call passes through; a subclass overrides it, with the
logic in `lib/tool_forwarding.py`.

**This Mac** checks the caller's paths with the same roots and extension lists the tools use. That happens before
anything is sent, or a prompt-injected `image_path=~/.ssh/id_rsa` would leave the laptop. It sends the real paths it
checked, with links followed: after a link, `..` means another folder than the text suggests. It fills in a default
output path when the caller gave none, makes the output folder and checks that the result can be saved there (not after
15 minutes of work), then sends one `POST /forward`: a JSON line with the tool's name, arguments
and file sizes, then the files' bytes. The reply has the same form, inside the framing the local API uses
(`lib/mac_to_mac.py`).

**The desktop** saves the inputs in a new private directory that mirrors the caller's paths
(`<staging>/in/Users/me/a.png`), runs its own tool on them, and sends back the reply followed by the
output file. Mirroring means the caller's paths are restored by deleting the staging prefix wherever it
appears in the reply, and same-named files stay distinct. Any call's prefix, not only this one's: a background job's
reply is collected by a later call. Outputs go under `<staging>/out`, so editing an image in place can't send the
untouched input back as the result. The desktop never forwards a forwarded call.

The desktop decides which arguments are files from its own table, never from the request, and refuses any input
path whose file wasn't sent. Otherwise a caller could leave one off the list and read the desktop's own file.

**The reply** is one JSON line, with the output's size if the tool wrote one, then its bytes. It is sent for every
outcome: a tool that raises (no model available, token budget spent) comes back as an error with its
message, not as an empty success. Text appears twice in an MCP result, in `content` and `structuredContent`; staging
paths are removed and notes added in both, and `call_tool` returns a `CallToolResult`.

**Staging directories** are deleted when the request ends, however it ends, including during the upload. The staging
root is emptied when the server starts, for calls cut off by a restart. Files are read and written in chunks, so a
large one doesn't delay other calls' keep-alives.

**This Mac** writes the output to a temporary file beside its destination, and renames it only once it's whole, so a
dropped connection can't truncate an existing file. The tools themselves save the same way, only when they worked, so a
failed one has no output to send.

A table names each tool's file arguments: input or output, allowed extensions, default output name. A test
walks every registered tool's signature and fails if a path-like argument is missing from it.

### 3. Failures

The desktop sends `200` only after the whole request has arrived, files included, and immediately before the
tool starts. So without a `200`, the tool almost certainly never ran:

| What happens | Result |
|---|---|
| No `200`: no connection, lost during upload, refused, 5xx because the desktop's MCP server is down, 404 because the desktop is older, files over 1 GB, or no answer 45s after the upload ends | Close the connection, run it here, and say why |
| The tool ran and failed | Its error, unchanged. Not run again here |
| Connection lost after the `200`, or 45s of silence | Error, never retried: it may have finished, and a second run could take minutes |
| `local_collect` can't reach the desktop | Error: the job may still be there, so "Unknown job" would be wrong |

The exception is a network that delivers the request but loses the reply: both Macs then do the work. The result is
still right, and the cost is wasted time on the desktop, so that is accepted.

The desktop sends a blank line every 15s while a tool runs, which is how silence is recognized. Closing the laptop's
lid drops the connection and loses the result. Claude Code already prevents idle sleep while it works.

In Remote a laptop doesn't run MLX or laya, so just after the desktop disappears only Ollama models can
run here. The menu bar starts the rest when it notices (it polls every 8s).

### 4. Cancelling

Closing the connection is the cancel. A spike showed how easily this goes wrong, so it is part of the design:

- With the tool's lifetime tied to a `StreamingResponse` generator, 4 of 6 cancels were missed in one test,
  and the server hung in another, because the generator can be closed late.
- With the lifetime owned by the response's own `__call__`, which waits for either the tool or
  `http.disconnect`, 30 of 30 cancels stopped the tool within 0.02s, with five other calls in flight. All 150
  of those finished correctly.
- Deleting the staging directory must be shielded from the cancel, or it is skipped.

This stops what a cancel stops today: chat and vision. Image and video jobs run to the end holding the one-job lock,
and speech and transcription finish on their threads, exactly as they do for a local call. The staging directory is
deleted once such a job or a speech thread exits. For the rest it's deleted at once; a transcription thread that still
needs it fails, with nobody waiting for the result.

Dropping a connection through the real `tailscale serve` was checked on the existing Playground stream:
the desktop recorded the request as cancelled.

### 5. Calls that come straight from another Mac

`/mcp` stays reachable over Tailscale for laptops that haven't updated, but there it refuses any call that
reads or writes a file, including one that would use a default output path: "super-puppy can't open files on
your Mac. Update Super Puppy there, then restart Claude Code." This meets goal 2 for those laptops, and
leaves remote callers no way to name a path on the desktop.

A call is from another Mac if it has `X-Forwarded-Host` or `X-Forwarded-For`, which `tailscale serve` sets itself,
replacing anything the caller sent (`ipn/ipnlocal/serve.go`). `Host` alone isn't enough, because the caller picks it.
Pull request #60 adds this refusal, worded for versions that can't forward yet.

`/forward` sits behind the same bearer token.

### 6. Other code this touches

**Menu bar**
- **Finding the running server.** `lsof -ti tcp:8100` also lists clients connected to port 8100, here or on
  the desktop, and the menu bar may then stop one: it can end a Claude session. Use
  `lsof -nP -t -iTCP:8100 -sTCP:LISTEN`, as the code for other ports already does. (Not `-ti` plus `-iTCP`:
  that lists every listening program on the Mac.) **This bug exists today and ships first, on its own.**
- **Health** means `/api/mcp-models` answers 200. Today an empty list counts as unhealthy, so a laptop with no
  image or speech models would have its server restarted on every switch.
  Adoption also checks the token since v1.14.0, which stays.
- **Adopting a running server** checks that it accepts the desktop's hostname, which a laptop's server doesn't need
  to, so a healthy one could be stopped. Only the desktop should make that check.
- **`~/.claude.json`** moves to the local address only once the local server answers. If it can't start, the
  laptop keeps the desktop's address, and tools without files still work. Since it never changes after that, SP stops
  rewriting a file Claude also writes.
- A dead local server is restarted in Remote too, and Quit stops it. The MCP row is yellow while the desktop answers
  and the local server doesn't.
- **Auto-update** waits for running work, but `_mcp_recently_active` counts only Ollama and MLX. It must count
  every backend and forwarded calls, or an update could restart the laptop's server in the middle of one.

**Elsewhere**
- **`MCP_ALLOWED_PATHS`:** staging directories are in `/tmp`, which is allowed whatever this is set to. Their names
  carry the server's process id, so a server that starts deletes only what a dead one left: the tests start servers too.
- **Activity:** the desktop logs forwarded calls under the caller's name, as now. `/forward` has no MCP request to
  read the name from, so it sets it explicitly. The laptop doesn't log them.
- **`local_models_status`** starts with which Mac it describes.
- **Playground and Models page:** unchanged. They already upload and download through port 8101.

## Alternatives rejected

- **Only refuse remote file paths (section 5 alone).** Small and honest, but the file tools stay useless in
  Remote. It is the fallback if the rest proves harder than expected.
- **Forward over MCP, with separate upload and download routes.** This was the first draft. It works, but needs
  a shared session, unique request ids across callers, recovery when the desktop restarts, explicit cancel
  messages, and cleanup of abandoned uploads, and it can't always tell whether a failed call ran.
- **Run tools on the laptop and send only model requests to the desktop.** Images, video, speech and
  Cohere transcription run from the server process, not behind an API; and since v1.14.0 the desktop
  deliberately keeps its model backends off the tailnet, because they check no token.
- **Run file tools on the laptop, others on the desktop.** Images would be slower, and the weaker laptops
  can't run those models.

## Testing

Two real MCP servers on one Mac, one forwarding to the other, with a stand-in model backend. Test files live
outside the second server's allowed paths, so a test can only pass if the bytes were carried. (`/tmp` is always
allowed, so it can't be used for this.)

- Each file tool, input and output; two inputs with the same name; an output path that already exists.
- A path with a disallowed extension is refused, and nothing reaches the second server.
- Cancel, alone and with other calls in flight: the backend's request is dropped, the others finish, and no
  staging directory is left.
- Every row of the failure table. For a kill after the `200`: an error, and the backend saw one request.
- A tool that raises, one that returns an error and writes nothing, and a connection cut halfway through an output:
  the caller sees an error, and an existing file at that path is untouched.
- A path argument whose file wasn't sent is refused.
- A 2 MB text argument, and a 200 MB file while another call is running.
- No staging directory is left after an upload is cut off, or after the server is killed and restarted.
- A direct `/mcp` call with `X-Forwarded-Host` is refused if it names a file or would write one.
- The server lookup, with a client connected whose process id is lower than the server's.
- A desktop without the route: the call runs on the laptop, with the note.

Then, after release, from a laptop in Remote: an image, a transcription, speech, and a cancel.

## Rollout

The order of work is in [One local API for software](2026-12-12-local-api-design.md): the safety fixes, then the
local server with the API, then files. Macs update within about two minutes of each other. In between, a new laptop
with an old desktop switches to its own models and says so; an old laptop with a new desktop keeps its tools without
files and gets the message above for the rest. The same goes for Claude sessions already open in Remote, until they
are restarted.

## Later

Per-request routing would be one function that picks here or the desktop, called where forwarding begins.
Look again after a month of use in Remote, if requests often wait for each other on the desktop. The log so
far (one week, 23 requests) shows no overlap.
