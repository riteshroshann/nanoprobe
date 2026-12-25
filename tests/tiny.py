"""A random two-layer Qwen3 and a one-token-per-byte tokenizer, so that tests need no download."""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


class Bytes:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode())}

    def apply_chat_template(self, chat, tokenize, add_generation_prompt, enable_thinking):
        return "".join(f"<{m['role']}>{m['content']}\n" for m in chat) + "<assistant>"


def tiny_model():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3ForCausalLM(config).eval(), Bytes()
