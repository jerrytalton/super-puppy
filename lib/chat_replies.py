"""Turn a chat backend's reply into its answer, for both servers.

A reply can carry no answer: a thinking model spent its whole budget
reasoning, or the backend put reasoning where the answer goes. Returning
that as the answer hands the caller a wrong answer that looks like a right
one, so it is an error. An answer cut off at the cap is returned, marked.

max_tokens is None when the caller sent no cap (the Playground), which
leaves the backend's own limit and no token count to compare against.
"""


def no_answer(model: str, max_tokens: int | None, out_of_budget: bool) -> RuntimeError:
    if out_of_budget:
        budget = f"all {max_tokens} tokens" if max_tokens else "its whole token budget"
        return RuntimeError(f"{model} used {budget} thinking and never answered. "
                            "Raise max_tokens, or turn thinking off for this task.")
    return RuntimeError(f"{model} returned no answer.")


def marked_if_cut_off(answer: str, max_tokens: int | None, out_of_budget: bool) -> str:
    if not out_of_budget:
        return answer
    limit = f"the {max_tokens}-token limit" if max_tokens else "the token limit"
    return f"{answer}\n\n[Cut off at {limit}: this answer is incomplete.]"


def mlx_model_thinks_by_default(model: str) -> bool:
    # Qwen3.x chat templates open <think> in the prompt; other MLX models don't think.
    return "qwen3" in model.lower()


def ollama_answer(model: str, reply: dict, max_tokens: int | None) -> str:
    answer = reply["message"]["content"]
    out_of_budget = reply.get("done_reason") == "length"
    if not answer.strip():
        raise no_answer(model, max_tokens, out_of_budget)
    return marked_if_cut_off(answer, max_tokens, out_of_budget)


def mlx_answer(model: str, reply: dict, max_tokens: int | None, think: bool) -> str:
    # finish_reason reads "stop" even at the cap; the token count doesn't lie.
    out_of_budget = (max_tokens is not None
                     and reply.get("usage", {}).get("completion_tokens", 0) >= max_tokens)
    content = reply["choices"][0]["message"].get("content") or ""
    # No reasoning parser is configured (mlx-openai-server 1.7.0's qwen3_5
    # parser drops the answer), so Qwen's reasoning arrives in content,
    # closed by </think>; the template opened it in the prompt. The first
    # </think> closes it: the answer may quote the tag too.
    answer = content
    if think and mlx_model_thinks_by_default(model):
        _reasoning, closed, after = content.partition("</think>")
        if closed:
            answer = after
        elif out_of_budget:
            raise no_answer(model, max_tokens, True)
    answer = answer.strip()
    if not answer:
        raise no_answer(model, max_tokens, out_of_budget)
    return marked_if_cut_off(answer, max_tokens, out_of_budget)


def ds4_answer(model: str, reply: dict, max_tokens: int | None, think: bool) -> str:
    message = reply["choices"][0]["message"]
    answer = message.get("content") or ""
    out_of_budget = reply["choices"][0].get("finish_reason") == "length"
    # Cut off mid-thought, ds4 puts the reasoning in content and leaves
    # reasoning_content empty.
    if think and out_of_budget and not message.get("reasoning_content"):
        raise no_answer(model, max_tokens, True)
    if not answer.strip():
        raise no_answer(model, max_tokens, out_of_budget)
    return marked_if_cut_off(answer, max_tokens, out_of_budget)
