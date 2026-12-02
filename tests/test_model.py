"""Kiểm tra forward, loss và giải mã của BiLSTM-CRF."""

from __future__ import annotations

import torch

from src.model import BiLSTMCRF


def _tiny_model(use_crf: bool, use_char: bool) -> BiLSTMCRF:
    return BiLSTMCRF(
        vocab_size=30,
        char_vocab_size=20,
        num_labels=9,
        word_embed_dim=10,
        char_embed_dim=6,
        char_lstm_hidden_dim=5,
        hidden_dim=8,
        num_layers=2,
        dropout=0.1,
        use_crf=use_crf,
        use_char=use_char,
    )


def _batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    token_ids = torch.randint(1, 30, (2, 5))
    char_ids = torch.randint(1, 20, (2, 5, 4))
    lengths = torch.tensor([5, 3])
    tags = torch.randint(0, 9, (2, 5))
    tags[1, 3:] = -100
    return token_ids, char_ids, lengths, tags


def test_crf_forward_decode_and_backward() -> None:
    model = _tiny_model(use_crf=True, use_char=True)
    token_ids, char_ids, lengths, tags = _batch()
    output = model(token_ids, char_ids, lengths, tags=tags, decode=True)
    loss = output["loss"]
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert len(output["predictions"]) == 2
    assert len(output["predictions"][0]) == 5
    assert len(output["predictions"][1]) == 3
    loss.backward()
    assert model.word_emb.weight.grad is not None


def test_softmax_and_word_only_variants() -> None:
    token_ids, char_ids, lengths, tags = _batch()
    for use_crf, use_char in ((False, True), (True, False), (False, False)):
        model = _tiny_model(use_crf=use_crf, use_char=use_char)
        output = model(token_ids, char_ids, lengths, tags=tags, decode=True)
        assert output["loss"].ndim == 0
        assert len(output["predictions"][1]) == 3
        output["loss"].backward()


def test_pretrained_embedding_shape_is_checked() -> None:
    bad = torch.zeros(4, 10)
    try:
        _ = BiLSTMCRF(
            vocab_size=5,
            char_vocab_size=4,
            num_labels=9,
            word_embed_dim=10,
            pretrained_embeddings=bad,
        )
    except ValueError as exc:
        assert "pretrained_embeddings" in str(exc)
    else:
        raise AssertionError("Ma trận embedding sai kích thước phải bị từ chối.")
