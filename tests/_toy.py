"""Tiny HF-shaped causal LM + tokenizer for CPU unit tests (no transformers needed).

Layout mirrors Qwen3.5: model.layers[i].{input_layernorm, self_attn | linear_attn, post_attention_layernorm,
mlp.{gate_proj, up_proj, down_proj}}, model.norm with (1 + w) gain, tied-or-not lm_head, decoder layers
returning tuples like HF."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

VOCAB, D, DFF, LAYERS = 64, 16, 40, 3


class RMSNorm(nn.Module):
    def __init__(self, d, offset=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d) * 0.1 if offset else 1 + torch.randn(d) * 0.1)
        self.offset = offset
        self.eps = 1e-6

    def forward(self, x):
        g = (1 + self.weight) if self.offset else self.weight
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * g


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(D, D, bias=False) for _ in range(4))

    def forward(self, x):
        T = x.shape[1]
        s = self.q_proj(x) @ self.k_proj(x).transpose(1, 2) / D ** 0.5
        s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
        return self.o_proj(torch.softmax(s, -1) @ self.v_proj(x)), None


class LinearAttn(nn.Module):  # causal running-mean mixer standing in for Gated DeltaNet
    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(D, D, bias=False)
        self.out_proj = nn.Linear(D, D, bias=False)

    def forward(self, x):
        h = self.in_proj(x).cumsum(1) / torch.arange(1, x.shape[1] + 1).view(1, -1, 1)
        return self.out_proj(h)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(D, DFF, bias=False)
        self.up_proj = nn.Linear(D, DFF, bias=False)
        self.down_proj = nn.Linear(DFF, D, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, linear: bool):
        super().__init__()
        self.input_layernorm = RMSNorm(D)
        if linear:
            self.linear_attn = LinearAttn()
        else:
            self.self_attn = Attn()
        self.post_attention_layernorm = RMSNorm(D)
        self.mlp = MLP()

    def forward(self, x):
        mixer = getattr(self, "linear_attn", None) or self.self_attn
        a = mixer(self.input_layernorm(x))
        a = a[0] if isinstance(a, tuple) else a
        x = x + a
        x = x + self.mlp(self.post_attention_layernorm(x))
        return (x,)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, D)
        self.layers = nn.ModuleList([Layer(linear=(i % 2 == 0)) for i in range(LAYERS)])
        self.norm = RMSNorm(D)

    def forward(self, input_ids=None, use_cache=False, **_):
        x = self.embed_tokens(input_ids)
        for l in self.layers:
            x = l(x)[0]
        return SimpleNamespace(last_hidden_state=self.norm(x))


class ToyLM(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.model = Backbone()
        self.lm_head = nn.Linear(D, VOCAB, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids=input_ids).last_hidden_state))


class ToyTokenizer:
    eos_token = "~"
    chat_template = None

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % VOCAB for c in text]

    def convert_ids_to_tokens(self, ids):
        return [f"tok{i}" for i in ids]


def write_base_dir(model: ToyLM, path: Path, dtype=torch.bfloat16, prefix="model.language_model.", sharded=False) -> Path:
    """Save the toy model as an HF-style checkpoint dir (VLM-style key prefix by default, like Qwen3.5)."""
    path.mkdir(parents=True, exist_ok=True)
    sd = {}
    for k, v in model.state_dict().items():
        key = prefix + k[len("model."):] if k.startswith("model.") else k
        sd[key] = v.detach().to(dtype).contiguous()
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}))
    if not sharded:
        save_file(sd, str(path / "model.safetensors"))
    else:
        keys = sorted(sd)
        half = len(keys) // 2
        parts = {"model-00001-of-00002.safetensors": keys[:half], "model-00002-of-00002.safetensors": keys[half:]}
        wm = {}
        for fn, ks in parts.items():
            save_file({k: sd[k] for k in ks}, str(path / fn))
            wm.update({k: fn for k in ks})
        (path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    return path


def load_base_into(model: ToyLM, path: Path, dtype=torch.bfloat16) -> ToyLM:
    """Make an in-memory model hold exactly the (rounded) weights stored in `path`."""
    from safetensors.torch import load_file

    sd = {}
    for f in sorted(Path(path).glob("*.safetensors")):
        sd.update(load_file(str(f)))
    model.to(dtype)
    with torch.no_grad():
        for n, p in model.named_parameters():
            key = "model.language_model." + n[len("model."):] if n.startswith("model.") else n
            p.copy_(sd[key])
    return model
