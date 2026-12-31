"""Token sequences of prompts and answers, identical to what the model server sees.

The server applies the chat template of the model folder with ``add_generation_prompt`` and ``enable_thinking:
false``. With these settings the template ends the prompt with an empty thought block, which the plain rendering
of a finished conversation does not contain. The prompt is therefore rendered as for generation, and the answer
and the end-of-turn token are appended.

The server also passes the text of a message as a list with one text part, for which the template writes one
space after the system message. The same form is used here. The token sequences were compared with the
``/tokenize`` endpoint of the server and are equal.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

MODEL = Path.home() / "models/gemma-4-12b-it"
TEMPLATE_OPTIONS = {"enable_thinking": False}      # chat_template_kwargs of configs/engines/gemma.yaml
END_OF_TURN = "<turn|>"
PROMPT_END = "<|turn>model\n<|channel>thought\n<channel|>"
MAX_TOKENS = 8192                                  # --max-model-len of the server


@lru_cache(maxsize=1)
def tokenizer(model: str = str(MODEL)):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model, local_files_only=True)


def prompt_ids(tok, messages: list[dict]) -> list[int]:
    messages = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **TEMPLATE_OPTIONS)
    if not text.endswith(PROMPT_END):
        raise ValueError("the chat template does not end with an empty thought block")
    return tok(text, add_special_tokens=False)["input_ids"]


def answer_ids(tok, answer: str) -> list[int]:
    return tok(answer + END_OF_TURN, add_special_tokens=False)["input_ids"]
