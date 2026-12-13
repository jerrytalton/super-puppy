# Local API

Software on any of your Macs can use your models through one OpenAI-style address, with no cloud API:

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8100/v1", api_key=os.environ["SP_MCP_TOKEN"])

reply = client.chat.completions.create(
    model="code",
    messages=[{"role": "user", "content": "Write a regex for ISO dates."}],
)
print(reply.choices[0].message.content)
```

```js
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8100/v1", apiKey: process.env.SP_MCP_TOKEN });
const reply = await client.chat.completions.create({
  model: "code",
  messages: [{ role: "user", content: "Write a regex for ISO dates." }],
});
```

```bash
curl http://127.0.0.1:8100/v1/chat/completions \
  -H "Authorization: Bearer $(cat ~/.config/local-models/mcp_auth_token)" \
  -H "Content-Type: application/json" \
  -d '{"model": "code", "messages": [{"role": "user", "content": "hello"}]}'
```

The address never changes. In Remote, requests run on the desktop. If it can't be reached, they run on this Mac
instead, and the reply says so (see [When the desktop is away](#when-the-desktop-is-away)).

**The key** is your Super Puppy token, in `~/.config/local-models/mcp_auth_token`. Set it for each app. Don't export it
as `OPENAI_API_KEY` for your whole shell: any program that ignores the address would send it to OpenAI.

## Choosing a model

| Ask for | You get |
|---|---|
| A job: `code`, `general`, `reasoning`, `long_context`, `translation`, `vision`, `embedding`, `unfiltered` | The model your active profile picks for it. Your app keeps working when you change picks |
| An exact name, such as `qwen3.8:27b-mlx` | That model, or an error. Never a different one |

`GET /v1/models` lists the jobs, the model each means now (`root`), and the Mac each model is on (`owned_by`). Every
reply's `model` names the model that answered.

**If you store embeddings, name the model.** Vectors from different models can't be compared, and the `embedding` job
changes model when you change its pick.

## What works

| | Ollama models | glm-5.2 | MLX models |
|---|---|---|---|
| Chat, streaming, `stop` | yes | yes | yes |
| Thinking (`reasoning_effort`) | yes | yes | no |
| Tool calls | yes | yes | no |
| JSON output (`response_format`) | yes | no | no |
| `logprobs` | yes | no | no |
| Images | models that see | no | no |

Asking a model for something it can't do gets an error that says so, rather than being ignored. `logit_bias` and `n`
above 1 aren't supported on any model. Also:

- **Thinking is off** unless you send `reasoning_effort` or use the `reasoning` job. A thinking model can otherwise
  spend a small `max_tokens` before it answers. The reasoning comes back in the message's `reasoning` field.
- **Replies stop at 8192 tokens** unless you set `max_tokens` or `max_completion_tokens`.
- **Stream long jobs.** A reply that isn't streamed sends nothing until it's finished, and clients give up: Node after
  5 minutes, the Python client after 10.
- **For one tool call at a time,** send `parallel_tool_calls: false`. You get the first call the model makes.
- **Send images inside the message,** as `data:image/png;base64,…`. Web addresses and file paths aren't opened.
- **Prompts and embedding texts that are too long** get a `400` with the code `context_length_exceeded`.
- **In LangChain,** set `check_embedding_ctx_length=False` on `OpenAIEmbeddings`, which otherwise sends token numbers.

The routes are `/v1/chat/completions`, `/v1/embeddings` and `/v1/models`. There is no `/v1/responses`, so tell newer
OpenAI tools to use chat completions. Images and audio aren't available here yet.

## When the desktop is away

| Your app asked for | What happens |
|---|---|
| A job | This Mac's pick answers |
| An exact name this Mac has | It answers here |
| An exact name this Mac doesn't have | `503`, naming the model |
| `embedding` | Runs only if this Mac has the model the desktop was using. Otherwise `503` |

The reply's headers say which Mac answered (`x-sp-served-by`) and, when it ran here unexpectedly, why
(`x-sp-fallback-reason`). A stream whose first words took over 15 seconds doesn't have them. If the desktop drops out
mid-reply, your app gets an error, not half an answer.

## Seeing what you use

Each request is in the Activity page as `api-chat` or `api-embeddings`. Its input and output tokens are in
`~/.config/local-models/activity.db`, on the Mac that ran it. A streamed reply that ends early, at a `stop` or because
your app left, has no token counts, and no usage chunk. To name your app there, send the header
`X-SP-App: my-app`:

```bash
sqlite3 ~/.config/local-models/activity.db \
  "SELECT app, model, SUM(input_tokens), SUM(output_tokens) FROM requests WHERE source = 'api' GROUP BY 1, 2"
```
