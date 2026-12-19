"""Offline "tiny-random" backbones for smoke tests, CI and CPU-only demos.

These are *architecturally identical* to the real families (BERT / DeBERTa-v2 / ELECTRA /
T5) but tiny and randomly initialised, with a word-level tokenizer fitted on the training
corpus. They require no internet access. Use them to validate the pipeline end-to-end;
use the real checkpoints (``configs/default.yaml``) to reproduce the paper's numbers.
"""

from __future__ import annotations

from typing import Sequence

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "</s>"]


def build_wordlevel_tokenizer(corpus: Sequence[str], vocab_size: int = 3000, for_t5: bool = False):
    from tokenizers import Tokenizer, normalizers, pre_tokenizers, processors
    from tokenizers.models import WordLevel
    from tokenizers.trainers import WordLevelTrainer
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(WordLevel(unk_token="[UNK]"))
    tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace(), pre_tokenizers.Punctuation()])
    from reqstack.data.torch_dataset import T5_PREFIX, T5_VERBALIZER

    extra = list(corpus) + [T5_PREFIX] + list(T5_VERBALIZER)
    trainer = WordLevelTrainer(vocab_size=vocab_size, special_tokens=SPECIAL, min_frequency=1)
    tok.train_from_iterator(extra, trainer)
    if for_t5:
        tok.post_processor = processors.TemplateProcessing(
            single="$A </s>", special_tokens=[("</s>", tok.token_to_id("</s>"))]
        )
        fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", eos_token="</s>")
    else:
        tok.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]",
            pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))],
        )
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
            sep_token="[SEP]", mask_token="[MASK]",
        )
    fast.model_input_names = ["input_ids", "attention_mask"]
    return fast


def tiny_encoder(family: str, vocab_size: int, num_labels: int, max_length: int, hidden: int = 64, layers: int = 2):
    from transformers import (
        BertConfig, BertForSequenceClassification, DebertaV2Config, DebertaV2ForSequenceClassification,
        ElectraConfig, ElectraForSequenceClassification,
    )

    common = dict(
        vocab_size=vocab_size, hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=2,
        intermediate_size=hidden * 2, max_position_embeddings=max(64, max_length + 2), num_labels=num_labels,
        pad_token_id=0, type_vocab_size=1,
    )
    if family == "bert":
        return BertForSequenceClassification(BertConfig(**common))
    if family == "deberta":
        cfg = DebertaV2Config(**common, relative_attention=True, position_buckets=32, max_relative_positions=-1,
                              pos_att_type=["p2c", "c2p"], position_biased_input=False)
        return DebertaV2ForSequenceClassification(cfg)
    if family == "electra":
        return ElectraForSequenceClassification(ElectraConfig(embedding_size=hidden // 2, **common))
    raise ValueError(family)


def tiny_t5(vocab_size: int, mode: str = "text2text", d_model: int = 64, layers: int = 2):
    from transformers import T5Config, T5EncoderModel, T5ForConditionalGeneration

    cfg = T5Config(
        vocab_size=vocab_size, d_model=d_model, d_ff=d_model * 2, d_kv=d_model // 2, num_layers=layers,
        num_decoder_layers=layers, num_heads=2, pad_token_id=0, eos_token_id=5, decoder_start_token_id=0,
        feed_forward_proj="relu", tie_word_embeddings=True,
    )
    return (T5ForConditionalGeneration if mode == "text2text" else T5EncoderModel)(cfg)
