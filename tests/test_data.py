"""Kiểm tra đọc CoNLL, vocab và gom span BIO."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data_loader import (
    LABEL2ID,
    Vocabulary,
    build_word_vocab,
    collate_batch,
    read_conll,
)
from src.utils import bio_tags_to_entities, load_config

SAMPLE_CONLL = """-DOCSTART- -X- -X- O

EU NNP B-NP B-ORG
rejects VBZ B-VP O
German JJ B-NP B-MISC
call NN I-NP O
. . O O

Peter NNP B-NP B-PER
Smith NNP I-NP I-PER
"""


def test_load_config_has_model_and_paths() -> None:
    config = load_config()
    assert config["model"]["word_embed_dim"] == 100
    assert config["model"]["use_crf"] is True
    assert config["training"]["batch_size"] == 32
    assert config["data"]["train_path"].endswith("eng.train")


def test_read_conll_skips_docstart_and_splits_sentences(tmp_path: Path) -> None:
    path = tmp_path / "eng.train"
    path.write_text(SAMPLE_CONLL, encoding="utf-8")
    sentences = read_conll(path)
    assert len(sentences) == 2
    assert sentences[0][0] == ("EU", "B-ORG")
    assert sentences[0][-1] == (".", "O")
    assert [tag for _, tag in sentences[1]] == ["B-PER", "I-PER"]


def test_read_conll_rejects_unknown_label(tmp_path: Path) -> None:
    path = tmp_path / "broken.conll"
    path.write_text("Acme NNP B-NP B-CORP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nhãn không hỗ trợ"):
        read_conll(path)


def test_word_vocab_reserves_special_tokens(tmp_path: Path) -> None:
    path = tmp_path / "eng.train"
    path.write_text(SAMPLE_CONLL, encoding="utf-8")
    vocab = build_word_vocab(read_conll(path))
    assert vocab.itos[0] == "<PAD>"
    assert vocab.itos[1] == "<UNK>"
    assert vocab.encode("EU") == vocab.stoi["EU"]
    assert vocab.encode("không-có-trong-vocab") == vocab.unk_id
    assert "B-PER" in LABEL2ID


def test_collate_pads_and_masks_labels() -> None:
    batch = [
        {
            "token_ids": [2, 3, 4],
            "char_ids": [[5], [6, 7], [8]],
            "tags": [1, 0, 2],
        },
        {
            "token_ids": [3],
            "char_ids": [[6, 7]],
            "tags": [4],
        },
    ]
    collated = collate_batch(batch)
    assert tuple(collated["token_ids"].shape) == (2, 3)
    assert tuple(collated["char_ids"].shape) == (2, 3, 2)
    assert collated["lengths"].tolist() == [3, 1]
    assert collated["tags"][1].tolist() == [4, -100, -100]
    assert collated["token_ids"][1, 1].item() == 0


def test_vocabulary_roundtrip(tmp_path: Path) -> None:
    vocab = Vocabulary(["<PAD>", "<UNK>", "EU"])
    destination = tmp_path / "word_vocab.json"
    vocab.save(destination)
    loaded = Vocabulary.load(destination)
    assert loaded.itos == vocab.itos


def test_bio_tags_merge_person_span() -> None:
    text = "Tim Cook arrived in Paris"
    spans = [(0, 3), (4, 8), (9, 16), (17, 19), (20, 25)]
    tags = ["B-PER", "I-PER", "O", "O", "B-LOC"]
    scores = [0.9, 0.7, 0.1, 0.2, 0.8]
    entities = bio_tags_to_entities(text, spans, tags, scores)
    assert [(item["text"], item["label"]) for item in entities] == [
        ("Tim Cook", "PER"),
        ("Paris", "LOC"),
    ]
    assert entities[0]["start"] == 0
    assert entities[0]["end"] == 8
    assert entities[0]["confidence"] == pytest.approx(0.8)
