"""Load the T5 tokenizer and model, with the two SQL characters T5 is missing.

T5's SentencePiece vocabulary has no "<" and no "`" (see tokenizer_check.py),
so a plain T5 can never write ``a < b`` or a backquoted identifier. We add
both as new tokens. Their embeddings start as copies of ">" and '"', the
closest characters the model already knows, instead of random vectors.

Three details matter here, all handled by :func:`load_tokenizer` and
:func:`load_tokenizer_and_model`:

1. **Spacing around added tokens.** T5's fast tokenizer splits the text at
   added tokens and then pre-tokenizes each piece with
   ``WhitespaceSplit + Metaspace(prepend_scheme="always")``. That drops the
   space before an added token and invents one after it, so ``"a < b"``
   comes back as ``"a< b"``. We replace the pre-tokenizer with
   ``Metaspace(prepend_scheme="first")``, which keeps spaces as "▁" and adds
   the leading "▁" only at the start of the text. Text without the added
   characters is tokenized exactly as before (inputs and targets are
   whitespace-normalized). transformers 5 rebuilds the T5 pre-tokenizer on
   every load and ignores the one saved in tokenizer.json, so this fix is
   applied in code on *every* load: always load the tokenizer with
   :func:`load_tokenizer`, never with ``AutoTokenizer`` directly.

2. **No resize for flan-t5.** The embedding matrix has 32128 rows but the
   tokenizer only 32100 entries, so the new ids (32100, 32101) already have
   rows and nothing is resized. This also avoids a transformers 5 pitfall:
   ``resize_token_embeddings`` calls ``tie_weights()``, and T5Config forces
   ``tie_word_embeddings=True``, which would silently tie FLAN-T5's separate
   output projection (lm_head) to the input embeddings. If a resize is ever
   needed, we check that it did not tie them.

3. **Base vs. our checkpoint.** A checkpoint whose tokenizer already has both
   tokens is one we saved; tokens are not added again and its trained
   embeddings are left alone. A checkpoint that has neither is a Hugging
   Face base checkpoint. One that has only one of them is an error.

Decode with ``clean_up_tokenization_spaces=False`` everywhere (see
:data:`DECODE_KWARGS`): the default cleanup removes spaces before
punctuation and so rewrites SQL.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# New token -> existing token whose embedding it starts from.
SQL_TOKENS: dict[str, str] = {"<": ">", "`": '"'}

# Keyword arguments for every tokenizer.decode / batch_decode call.
DECODE_KWARGS = {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


def fix_pre_tokenizer(tokenizer) -> None:
    """Make added tokens keep the spaces around them (see the module docstring, point 1).

    Idempotent. Raises TypeError for a tokenizer without a ``tokenizers``
    backend, because the fix could not be applied to it.
    """
    from tokenizers import pre_tokenizers

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise TypeError(f"{type(tokenizer).__name__} has no fast (tokenizers) backend")
    backend.pre_tokenizer = pre_tokenizers.Metaspace(
        replacement="▁", prepend_scheme="first", split=True
    )


def missing_sql_tokens(tokenizer) -> list[str]:
    """The tokens of :data:`SQL_TOKENS` that the tokenizer does not have yet."""
    vocab = tokenizer.get_vocab()
    return [token for token in SQL_TOKENS if token not in vocab]


def load_tokenizer(checkpoint: str, add_sql_tokens: bool = True) -> tuple[Any, bool]:
    """Load a tokenizer, apply the pre-tokenizer fix, and add the SQL tokens if needed.

    Args:
        checkpoint: A Hugging Face model id or a local checkpoint directory.
        add_sql_tokens: Add "<" and "`" if the tokenizer has neither. With
            False, the tokenizer is returned as loaded (plus the fix).

    Returns:
        ``(tokenizer, added)``, where ``added`` is True if the tokens were
        added now, i.e. ``checkpoint`` is a base checkpoint whose model
        embeddings still need initializing.

    Raises:
        ValueError: If the tokenizer has only some of the SQL tokens.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    fix_pre_tokenizer(tokenizer)
    if not add_sql_tokens:
        return tokenizer, False

    missing = missing_sql_tokens(tokenizer)
    if not missing:  # our own checkpoint: tokens were saved with it
        return tokenizer, False
    if len(missing) != len(SQL_TOKENS):
        raise ValueError(
            f"Tokenizer of {checkpoint!r} has some but not all of the SQL tokens "
            f"{list(SQL_TOKENS)} (missing {missing}); refusing to guess how it was built."
        )
    tokenizer.add_tokens(list(SQL_TOKENS))
    return tokenizer, True


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


def _token_id(tokenizer, token: str) -> int:
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id == tokenizer.unk_token_id:
        raise ValueError(f"token {token!r} is not in the vocabulary")
    return token_id


def _shares_storage(a, b) -> bool:
    return a.data_ptr() == b.data_ptr()


def init_sql_token_embeddings(model, tokenizer) -> None:
    """Make room for the added tokens and copy their embeddings from the source tokens.

    Copies rows of both the input embeddings and, if it is a separate matrix
    (as in FLAN-T5), the output projection.
    """
    import torch

    input_weight = model.get_input_embeddings().weight
    output_layer = model.get_output_embeddings()
    was_untied = output_layer is not None and not _shares_storage(output_layer.weight, input_weight)

    if len(tokenizer) > input_weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
        input_weight = model.get_input_embeddings().weight
        output_layer = model.get_output_embeddings()
        if was_untied and _shares_storage(output_layer.weight, input_weight):
            raise RuntimeError(
                "resize_token_embeddings tied the output projection to the input embeddings; "
                "this would discard the pretrained lm_head."
            )

    weights = [input_weight]
    if output_layer is not None and not _shares_storage(output_layer.weight, input_weight):
        weights.append(output_layer.weight)

    with torch.no_grad():
        for new_token, source_token in SQL_TOKENS.items():
            new_id = _token_id(tokenizer, new_token)
            source_id = _token_id(tokenizer, source_token)
            for weight in weights:
                weight[new_id] = weight[source_id]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def load_tokenizer_and_model(checkpoint: str, add_sql_tokens: bool = True):
    """Load tokenizer and model from a Hugging Face base checkpoint or one of ours.

    From a base checkpoint (its tokenizer has neither SQL token), the tokens
    are added and their embeddings initialized by copying. From our own saved
    checkpoint (its tokenizer already has them), nothing is added or changed.

    Returns:
        ``(tokenizer, model)``.
    """
    from transformers import AutoModelForSeq2SeqLM

    tokenizer, added = load_tokenizer(checkpoint, add_sql_tokens=add_sql_tokens)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)
    if added:
        init_sql_token_embeddings(model, tokenizer)
        logger.info("Added tokens %s to %s (embeddings copied from %s)",
                    list(SQL_TOKENS), checkpoint, list(SQL_TOKENS.values()))
    elif len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        raise ValueError(
            f"{checkpoint!r}: tokenizer has {len(tokenizer)} tokens but the model only "
            f"{model.get_input_embeddings().weight.shape[0]} embedding rows"
        )
    return tokenizer, model
