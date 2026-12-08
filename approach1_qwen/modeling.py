"""Model and tokenizer loading for approach 1, and where its checkpoints and outputs go."""
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import paths

# the base model can be swapped through TEXT2SQL_QWEN_BASE (any chat model on the Hub)
BASE = os.environ.get("TEXT2SQL_QWEN_BASE", "Qwen/Qwen3-1.7B")
# both folders are git-ignored. On a cloud GPU point them at a persistent disk
CKPT_DIR = os.environ.get("TEXT2SQL_CKPT_DIR", os.path.join(paths.REPO_DIR, "checkpoints"))
OUT_DIR = os.environ.get("TEXT2SQL_OUT_DIR", os.path.join(paths.REPO_DIR, "outputs", "approach1"))


def adapter_path(name):
    """An adapter is given by name (a folder in checkpoints/) or by path."""
    return name if os.path.isdir(name) else os.path.join(CKPT_DIR, name)


def load_tokenizer(base=None):
    tok = AutoTokenizer.from_pretrained(base or BASE)
    tok.padding_side = "left"   # left pad, otherwise batched generate breaks for a decoder-only model
    return tok


def load_model(adapters=(), base=None):
    """Base model with the LoRA adapters merged in one after another.
    e.g. adapters=["sft_spider", "dpo_spider"] is the SFT + DPO model."""
    # bfloat16 on GPU. on CPU fall back to float32, slow but enough for the demo
    if torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(base or BASE, dtype=torch.bfloat16).cuda()
    else:
        model = AutoModelForCausalLM.from_pretrained(base or BASE, dtype=torch.float32)
    for name in adapters:
        model = PeftModel.from_pretrained(model, adapter_path(name)).merge_and_unload()
    return model


def target_token_logprobs(model, ids, mask, labels):
    """Log-prob of each label token as a (batch, length - 1) tensor, 0 where the label is -100.

    lm_head is only applied at positions that have a label. Doing it for every prompt
    token too means vocab-sized logits everywhere, which would take several GB.
    """
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = core.model(input_ids=ids, attention_mask=mask).last_hidden_state
    # hidden state at t predicts token t+1, so shift by one
    hidden, targets = hidden[:, :-1], labels[:, 1:]
    keep = targets != -100
    logits = core.lm_head(hidden[keep]).float()
    logp = torch.log_softmax(logits, dim=-1).gather(1, targets[keep].unsqueeze(1)).squeeze(1)
    out = torch.zeros(targets.shape, device=ids.device)
    out[keep] = logp
    return out
