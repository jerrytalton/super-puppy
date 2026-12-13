# One local API for software — design

**Status:** built on branch `feat/local-api` · **Date:** 2026-12-12, against v1.14.1 plus pull request #60 ·
**Shares a foundation with:** Files in Remote (`2026-12-11-remote-files-design.md`, on branch
`docs/remote-files-design`) · **User guide:** [Local API](../../local-api.md)

## Goal

Software running on any of these Macs can use the best models available to it, through one address that always
works, without a cloud API. In particular, something running on a laptop uses the desktop's models when the desktop
is reachable, with nothing to configure per mode.

Today it can't. Checked 2026-12-12 from a laptop in Remote:

| Address | Result |
|---|---|
| `localhost:8000/v1`, which the README tells apps to use | connection refused: MLX doesn't run here in Remote |
| `localhost:11434/v1` (Ollama) | this laptop's 16 models only |
| The desktop's Ollama, MLX and ds4 | not shared, because they check no token |
| The desktop's two shared ports, 8100 and 8101 | no standard API |

## What an app sees

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8100/v1", api_key=os.environ["SP_MCP_TOKEN"])
client.chat.completions.create(model="code", messages=[...])
```

The address is the same on every Mac and in every mode. The docs show it set per app, never as a shell-wide
`OPENAI_API_KEY`: that would send SP's token to OpenAI from any program that ignores `OPENAI_BASE_URL`.

| Route | Notes |
|---|---|
| `POST /v1/chat/completions` | Streaming, tool calls, structured output, images in messages |
| `POST /v1/embeddings` | |
| `GET /v1/models` | Each job with the model it means now, then every model this API serves and the Mac it's on |

Images and audio follow with the Files work. `/v1/responses`, which newer OpenAI libraries may use by default, is not
served at first; the docs say so, and the `404` names the chat route.

### Naming a model

**A job:** `code`, `general`, `reasoning`, `long_context`, `translation`, `vision`, `embedding`, `unfiltered`. It means
the serving Mac's profile pick, so an app keeps working when picks change.

**An exact name,** such as `qwen3.8:27b-mlx`. It means that model and nothing else.

The reply's `model` field names the model that answered. Neither kind is ever quietly swapped. The tools' picker does
swap: asked for `embedding` without its pick installed, it returned a chat model. So the API has its own strict lookup.
A job means the active profile's pick and nothing else: the preference list behind it still holds picks from earlier
profiles. A name must match in full. MLX models count only once they're on disk, and speech models never do: the MLX
server's settings also list models it would download on first use, such as glm-5.2 at 418GB. If that model isn't available, the answer is `503` (a job) or `404` (a name).

### Thinking

Off, unless the app asks for it with `reasoning_effort` or uses the `reasoning` job on a model that can. With thinking on, "Is this
positive or negative?" and a 20-token limit returned an empty answer from the `code` pick; with it off, the answer took
1 token. For code it made no difference to quality (28 of 40 either way).

## Design

### 1. One handler, on every Mac

`lib/local_api.py` adds the `/v1` routes to the MCP server on port 8100, behind the same bearer token. They are never
exempt from it and send no CORS headers, so a web page can't use them.

- **In Remote,** it sends the request to the desktop and relays the reply. `X-SP-Forwarded: 1` marks it, and a server
  never forwards a marked request.
- **Otherwise,** it looks up the model, adapts the request for that backend, and relays the reply.

This step takes these parts of the Files design, and no others:

- **The server always runs,** in Remote too. Starting it and pointing Claude at it become separate. After each poll the
  menu bar points Claude at the desktop in Remote and at this Mac otherwise, so Claude also moves back when the desktop
  returns; before, it stayed on this Mac until the next toggle.
- **The route file** (section 1), where `remote` means the desktop is reachable and serves this API. One from before
  this step answers `GET /v1/models` with `404`, so the laptop uses its own models. A desktop that is slow or
  restarting stays `remote`: each request finds out for itself. Step 3 adds its own entry for tools. The file also
  holds the desktop's `embedding` pick, so a laptop still knows it once the desktop is gone.
- **From section 6:** health is a `200`, only the desktop checks the hostname when adopting a server, a dead local
  server is restarted (at most once a minute) and Quit stops it in Remote too, and updates wait for work on every backend.

### 2. Between the Macs

A model can take minutes to produce its first token (323s measured for a full glm-5.2 prompt), so silence can't mean
failure. The desktop answers a forwarded request with `200` at once, then a heartbeat every 15s, then the real status,
headers and body. 45s without a byte means the connection is dead. `/forward` in the Files design uses the same
framing, so it is written once, in `lib/mac_to_mac.py`.

To the app, streaming replies carry heartbeats as comments, which clients ignore. Sending one commits the app's `200`,
so the laptop holds the app's headers until the real status arrives or 15s pass, whichever is first. After 15s the
served-by and fallback headers can no longer be added. The laptop relays only whole events: what arrives can end
inside one, and its own heartbeat or an error must not land there. An error after the headers are sent becomes an error event, which the Python and JavaScript clients both raise. A reply that isn't streamed can't
carry heartbeats, and clients give up on silence: Node after 300s, the Python client after 600s, and it then retries up to
twice, queueing more work. The docs tell apps to stream long jobs. Errors after work has begun carry
`x-should-retry: false`, which cut three attempts to one.

### 3. Backends

The API serves Ollama and ds4 fully, and MLX narrowly. On the 64GB tiers and up, MLX is the pick only for
`unfiltered`; on 32GB, also for the small general model. Making its tool calls and reasoning look standard would mean
repairing one server version's output, so the API refuses those instead.

| | Ollama | ds4 (glm-5.2) | MLX |
|---|---|---|---|
| Thinking off | `reasoning_effort: "none"` | its own `thinking` switch | `enable_thinking: false`, always |
| Thinking on | yes; on a model that can't think, the setting is dropped | yes | `400` if the app asked; the `reasoning` job just runs without |
| Tool calls | yes | yes | `400` |
| Structured output | yes | `400`: it ignores the option (tested 2026-12-12) | `400` |
| `logprobs` | yes | `400`, not tested | `400`, not tested |
| Images | yes, on vision models | `400` | `400` |

Gaps between what apps send and what the backends do, each confirmed against Ollama 0.40.21:

| The app sends | The backend does | The API does |
|---|---|---|
| `max_completion_tokens` | ignores it | sends it as `max_tokens` |
| `tool_choice: "none"` | calls the tool anyway | leaves the tools out |
| `tool_choice` required, or a named tool | may answer in text | passes it on; a reply without that call is an error, at the end of a stream |
| No temperature | Ollama uses the model's own | sends the value SP's tools use for that model, if there is one |
| `n` above 1 | returns one | `400` |
| `logit_bias` | ignores it | `400` |
| `parallel_tool_calls: false` | calls several tools anyway | returns the first call only |
| `tool_choice` of any other kind, such as `allowed_tools` | ignores it | `400` |
| Half an emoji, as JavaScript sends after cutting a text | can't be passed on | replaces it with `?` |
| `stop` | Ollama's MLX-engine models, which are most of the picks, ignore it. The rest apply it to the thinking too: Ollama then returns an empty answer, and ds4 its cut-off thoughts | cuts the answer itself, on every backend, and doesn't pass it to a model that is thinking |
| A prompt too long for the model | Ollama's GGUF models drop part of it and answer anyway | `400` with the token count. When the text has more bytes than the model has room for tokens, it first asks `/api/chat` with `truncate: false`, which refuses at once or leaves the prompt cached |
| A streamed request without usage | no token counts | asks for them, and drops that chunk |
| An embedding input that is too long | cuts it short, so different texts can match | `400`, using Ollama's own `/api/embed` with `truncate: false` |
| An embedding input as token numbers (LangChain's default) | `400` | `400` that names the setting to change |
| An image as a web address or file path | Ollama refuses; MLX opens it | `400`: only images inside the message |

ds4 needs lenient JSON parsing, and a complete reply cut off mid-thought has its reasoning in `content`, which the API
moves to `reasoning`. MLX reports `stop` at the token limit, so the API compares the count and reports `length`.
`lib/chat_replies.py` isn't reused: it adds a "cut off" note to the answer, which would break JSON.

### 4. Limits

8192 output tokens unless the app sets another number. MLX otherwise allows 1,000,000 and ds4 393,216, and both keep
generating after the caller leaves, blocking everyone else. At the limit, `finish_reason` is `length`.

Requests wait their turn at the backend, as now. ds4 handles one at a time. Ollama ran four at once on the desktop in
24s, against 111s on the laptop.

### 5. Failures

Chat and embeddings have no side effects, so anything that fails before the desktop's real status arrives can safely
run here instead.

| What happens | Result |
|---|---|
| Desktop unreachable, or its backend is down; the app asked for a job | This Mac's pick for that job answers |
| The same, for `embedding` | Only if this Mac has the **same** model. Otherwise `503`: vectors from two models can't be compared, and mixing them ruins an index |
| The same, with an exact name | This Mac answers if it has that model. Otherwise `503` |
| The desktop doesn't have an exact model, and this Mac does | This Mac answers |
| Any other `4xx` from the desktop | Goes to the app. Never a reason to run here |
| Connection lost mid-reply | Streaming: an error event, since a stream that merely stops looks complete to the Python client. Otherwise `502` |
| Wrong or missing token | `401` |

Errors use OpenAI's error format. Every reply has `X-SP-Served-By`, and `X-SP-Fallback-Reason` when it ran here
unexpectedly.

### 6. Seeing what it saves

Each request is logged with `source: "api"` and its real input and output token counts (except a stream that ends early,
because backends count only at the end), enough to work out what the
same tokens would have cost in the cloud. An optional `X-SP-App` header names the app, in its own column.

`main` has no token columns. The unmerged branch `feat/local-offload-invocation` adds `input_tokens` and
`output_tokens` as database version 3, and at least this laptop's database already has them. The migration uses the
same names, and checks for each column rather than trusting the version number. Logging hides its own errors, so a
missing column would otherwise stop all logging without a sign.

## Order of work

1. **Safety fixes.** Done, pull request #60.
2. **This API.** With the always-running local server and the route file. Claude's own address and tools don't change,
   but Codex and other Claude accounts, which already use the local address, get tools in Remote. Those run on the
   laptop, files included, with two differences from Local: the menu says Remote, and tools that need MLX or laya
   (`local_decide`, transcription without a language) fail, because those don't run there.
3. **Files in Remote.** Claude's tools forward to the desktop with their files, and the API gains images and audio.
   Until then, file tools stay refused for the Claude account that uses the desktop's address.

## Known limits

- A long prompt that falls back to a smaller Mac may not fit its model, and gets a `400`.
- An update waits for running work, but not forever: after five tries, about 10 minutes, it restarts the server.
- SP has one token. An app that holds it can also use the tools and the Playground.

## Alternatives rejected

- **Share the backends' own ports over Tailscale.** v1.14.0 stopped doing that because none checks a token. Apps
  would also need a different address in each mode.
- **A ready-made gateway, such as LiteLLM.** The hard parts here are Remote, fallback and profiles, which it doesn't
  know about. It would be another service to install, update and secure on every Mac.
- **Take over ports 8000 and 11434,** so existing apps need no change. Ollama's app owns 11434, and neither port's
  clients send a token.

## Testing

With the official `openai` client, against a real SP server and stand-in backends that replay recorded Ollama, MLX and
ds4 replies:

- Every row of the three tables above, streaming and not.
- Two servers, one forwarding: the same reply as calling directly; a first token that takes longer than 45s; a dropped
  client closes the request to the second one's backend. (Ollama then stops; ds4 and MLX finish anyway.)
- No token and a wrong token, on this Mac and forwarded.
- The migration, on a new database, on `main`'s, and on one that already has the columns.

Live, as part of the release check: `code`, `general`, `vision` and `embedding` through the client in both modes.

## Docs

The README's "Standard APIs" section starts with this address, and keeps the direct Ollama and MLX ports as local
extras. A short guide covers Python, JavaScript and `curl`, jobs and exact names, streaming long jobs, and what isn't
served.
