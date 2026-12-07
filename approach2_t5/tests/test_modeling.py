"""Tests for approach2_t5/modeling.py. No network and no model downloads.

AutoTokenizer / AutoModelForSeq2SeqLM.from_pretrained are replaced with
small fakes, so these tests check our logic: when tokens are added, which
embedding rows are copied, and when nothing must change.
"""

from __future__ import annotations

import pytest
import torch
import transformers

from approach2_t5 import modeling
from approach2_t5.modeling import SQL_TOKENS, load_tokenizer, load_tokenizer_and_model

BASE_VOCAB = ["<pad>", "</s>", "<unk>", ">", '"', "a", "b"]


class FakeBackend:
    pre_tokenizer = "original"


class FakeTokenizer:
    """Just enough of a HF tokenizer: a vocab, add_tokens, and a backend."""

    unk_token_id = 2

    def __init__(self, vocab):
        self.vocab = {token: i for i, token in enumerate(vocab)}
        self.backend_tokenizer = FakeBackend()
        self.add_tokens_calls = []

    def get_vocab(self):
        return dict(self.vocab)

    def add_tokens(self, tokens):
        self.add_tokens_calls.append(list(tokens))
        for token in tokens:
            self.vocab.setdefault(token, len(self.vocab))
        return len(tokens)

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)

    def __len__(self):
        return len(self.vocab)


class FakeModel(torch.nn.Module):
    """Input embeddings plus a separate (untied) output projection, like FLAN-T5."""

    def __init__(self, rows, dim=4, tied=False):
        super().__init__()
        torch.manual_seed(0)
        self.shared = torch.nn.Embedding(rows, dim)
        self.lm_head = torch.nn.Linear(dim, rows, bias=False)
        if tied:
            self.lm_head.weight = self.shared.weight
        self.resized_to = None

    def get_input_embeddings(self):
        return self.shared

    def get_output_embeddings(self):
        return self.lm_head

    def resize_token_embeddings(self, n):
        self.resized_to = n
        old_in, old_out = self.shared.weight.data, self.lm_head.weight.data
        self.shared = torch.nn.Embedding(n, old_in.shape[1])
        self.shared.weight.data[: old_in.shape[0]] = old_in
        self.lm_head = torch.nn.Linear(old_in.shape[1], n, bias=False)
        self.lm_head.weight.data[: old_out.shape[0]] = old_out


@pytest.fixture
def fake_hub(monkeypatch):
    """Replace from_pretrained; returns a dict to set what each checkpoint loads."""
    hub = {"tokenizers": {}, "models": {}, "loaded": []}

    def tokenizer_from_pretrained(name, *args, **kwargs):
        hub["loaded"].append(("tokenizer", name))
        return hub["tokenizers"][name]

    def model_from_pretrained(name, *args, **kwargs):
        hub["loaded"].append(("model", name))
        return hub["models"][name]

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer_from_pretrained)
    monkeypatch.setattr(transformers.AutoModelForSeq2SeqLM, "from_pretrained", model_from_pretrained)
    monkeypatch.setattr(modeling, "fix_pre_tokenizer", lambda tok: setattr(tok.backend_tokenizer, "pre_tokenizer", "fixed"))
    return hub


def test_base_checkpoint_adds_tokens_and_copies_embeddings(fake_hub):
    tokenizer = FakeTokenizer(BASE_VOCAB)
    model = FakeModel(rows=10)  # more rows than tokens, like flan-t5 (32128 vs 32100)
    fake_hub["tokenizers"]["google/flan-t5-base"] = tokenizer
    fake_hub["models"]["google/flan-t5-base"] = model
    before_in = model.shared.weight.detach().clone()
    before_out = model.lm_head.weight.detach().clone()

    tok, mdl = load_tokenizer_and_model("google/flan-t5-base")

    assert tokenizer.add_tokens_calls == [list(SQL_TOKENS)]
    assert tok.backend_tokenizer.pre_tokenizer == "fixed"
    assert mdl.resized_to is None  # the new ids fit in the existing rows
    lt, bq = tok.convert_tokens_to_ids("<"), tok.convert_tokens_to_ids("`")
    gt, dq = tok.convert_tokens_to_ids(">"), tok.convert_tokens_to_ids('"')
    for weight, before in ((mdl.shared.weight, before_in), (mdl.lm_head.weight, before_out)):
        assert torch.equal(weight[lt], before[gt])
        assert torch.equal(weight[bq], before[dq])
        # Every other row is unchanged.
        others = [i for i in range(weight.shape[0]) if i not in (lt, bq)]
        assert torch.equal(weight[others], before[others])
    # Output projection rows are copied from the output projection, not the input embeddings.
    assert not torch.equal(mdl.lm_head.weight[lt], before_in[gt])


def test_own_checkpoint_does_not_add_tokens_again(fake_hub):
    tokenizer = FakeTokenizer(BASE_VOCAB + list(SQL_TOKENS))
    model = FakeModel(rows=10)
    fake_hub["tokenizers"]["outputs/exp/best"] = tokenizer
    fake_hub["models"]["outputs/exp/best"] = model
    before_in = model.shared.weight.detach().clone()
    before_out = model.lm_head.weight.detach().clone()

    tok, mdl = load_tokenizer_and_model("outputs/exp/best")

    assert tokenizer.add_tokens_calls == []
    assert len(tok) == len(BASE_VOCAB) + 2
    assert torch.equal(mdl.shared.weight, before_in)
    assert torch.equal(mdl.lm_head.weight, before_out)
    # The pre-tokenizer fix is applied on every load, ours included.
    assert tok.backend_tokenizer.pre_tokenizer == "fixed"
    # Tokenizer and model both come from the checkpoint itself.
    assert fake_hub["loaded"] == [("tokenizer", "outputs/exp/best"), ("model", "outputs/exp/best")]


def test_partially_added_tokens_are_an_error(fake_hub):
    fake_hub["tokenizers"]["weird"] = FakeTokenizer(BASE_VOCAB + ["<"])
    with pytest.raises(ValueError, match="some but not all"):
        load_tokenizer("weird")


def test_add_sql_tokens_false_leaves_tokenizer_alone(fake_hub):
    tokenizer = FakeTokenizer(BASE_VOCAB)
    fake_hub["tokenizers"]["base"] = tokenizer
    fake_hub["models"]["base"] = FakeModel(rows=10)
    tok, _ = load_tokenizer_and_model("base", add_sql_tokens=False)
    assert tokenizer.add_tokens_calls == []
    assert len(tok) == len(BASE_VOCAB)


def test_resize_when_new_ids_do_not_fit(fake_hub):
    fake_hub["tokenizers"]["base"] = FakeTokenizer(BASE_VOCAB)
    fake_hub["models"]["base"] = FakeModel(rows=len(BASE_VOCAB))  # no spare rows
    tok, mdl = load_tokenizer_and_model("base")
    assert mdl.resized_to == len(BASE_VOCAB) + 2
    gt, lt = tok.convert_tokens_to_ids(">"), tok.convert_tokens_to_ids("<")
    assert torch.equal(mdl.shared.weight[lt], mdl.shared.weight[gt])
    assert torch.equal(mdl.lm_head.weight[lt], mdl.lm_head.weight[gt])


def test_resize_that_ties_untied_weights_is_an_error(fake_hub):
    class TyingModel(FakeModel):
        def resize_token_embeddings(self, n):
            super().resize_token_embeddings(n)
            self.lm_head.weight = self.shared.weight  # what tie_weights() would do

    fake_hub["tokenizers"]["base"] = FakeTokenizer(BASE_VOCAB)
    fake_hub["models"]["base"] = TyingModel(rows=len(BASE_VOCAB))
    with pytest.raises(RuntimeError, match="tied"):
        load_tokenizer_and_model("base")


def test_tied_model_copies_rows_once(fake_hub):
    fake_hub["tokenizers"]["base"] = FakeTokenizer(BASE_VOCAB)
    fake_hub["models"]["base"] = FakeModel(rows=10, tied=True)
    tok, mdl = load_tokenizer_and_model("base")
    lt, gt = tok.convert_tokens_to_ids("<"), tok.convert_tokens_to_ids(">")
    assert torch.equal(mdl.shared.weight[lt], mdl.shared.weight[gt])
    assert mdl.lm_head.weight.data_ptr() == mdl.shared.weight.data_ptr()


def test_fix_pre_tokenizer_round_trips_added_tokens():
    """The real fix on a tiny in-memory SentencePiece-style tokenizer (no download)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = [("<unk>", 0.0), ("▁", -1.0), ("▁a", -1.0), ("▁b", -1.0),
             ("a", -2.0), ("b", -2.0), (">", -2.0), ('"', -2.0), ("▁x", -1.0)]
    backend = Tokenizer(models.Unigram(vocab, unk_id=0))
    # The T5 pipeline that loses spaces around added tokens.
    backend.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.WhitespaceSplit(),
        pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=True),
    ])
    backend.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always", split=True)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    tokenizer.add_tokens(list(SQL_TOKENS))

    def round_trip(text):
        ids = tokenizer.encode(text, add_special_tokens=False)
        return tokenizer.decode(ids, clean_up_tokenization_spaces=False)

    assert round_trip("a < b") != "a < b"  # the bug this fix is for
    modeling.fix_pre_tokenizer(tokenizer)
    for text in ["a < b", "a<b", "x <> b", "`a b` < x", "a `b`"]:
        assert round_trip(text) == text
