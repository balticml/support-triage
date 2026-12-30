import json

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from support_triage import tokenizer_prune as tp

CORPUS = [
    "where is my order",
    "please cancel my order",
    "i want my money back",
    "gdzie jest moje zamówienie",
    "ich möchte meine bestellung stornieren",
    "my parcel never arrived",
    "the invoice for order number",
] * 20


def bpe() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    bytes_ = [f"<0x{i:02X}>" for i in range(256)]
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<unk>", *bytes_])
    tok.train_from_iterator(CORPUS, trainer)
    return tok


def test_a_derivation_starts_from_characters_and_ends_in_the_token() -> None:
    tok = bpe()
    model = json.loads(tok.to_str())["model"]
    ranks = {(m[0], m[1]): r for r, m in enumerate(model["merges"])}
    for token in ["▁order", "▁my", "▁cancel"]:
        steps = tp.derivation(token, ranks)
        assert steps[-1] == token
        assert set(token) <= set(steps)


def test_the_pruned_tokenizer_keeps_ids_and_splits_kept_text_identically() -> None:
    tok = bpe()
    full = json.loads(tok.to_str())
    keep = set(tok.encode("where is my order please cancel").ids)
    pruned_json, stats = tp.prune(full, keep)
    assert stats["vocab"][1] < stats["vocab"][0]
    assert stats["merges"][1] < stats["merges"][0]
    pruned = Tokenizer.from_str(json.dumps(pruned_json))
    for t, i in pruned_json["model"]["vocab"].items():
        assert full["model"]["vocab"][t] == i  # ids unchanged
    texts = [
        "where is my order",
        "please cancel my order",
        "my order is where",
        "invoice zamówienie",
    ]
    got = tp.compare(tok, pruned, keep, texts)
    assert got["in_vocab"] == 3
    assert got["in_vocab_identical"] == got["in_vocab"]
    # a word outside the kept tokens comes out in smaller pieces instead
    assert pruned.encode("invoice").ids != tok.encode("invoice").ids


def test_random_texts_are_seeded_and_never_empty() -> None:
    a = tp.random_texts(CORPUS, 50, seed=1)
    assert a == tp.random_texts(CORPUS, 50, seed=1)
    assert len(a) == 50
    assert all(a)
