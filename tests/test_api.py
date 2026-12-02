"""Kiểm tra safeguard, metric span và contract HTTP của FastAPI."""

from __future__ import annotations

import torch
from fastapi.testclient import TestClient

from api.main import NERPipeline, app, load_pipeline
from api.safeguards import apply_safeguards
from src.data_loader import Vocabulary
from src.evaluator import score_sequences
from src.model import BiLSTMCRF


def test_safeguard_removes_email_tagged_as_person() -> None:
    text = "Write to ada@npr.org today"
    start = text.index("ada@npr.org")
    end = start + len("ada@npr.org")
    entities = [
        {
            "text": "ada@npr.org",
            "label": "PER",
            "start": start,
            "end": end,
            "confidence": 0.42,
        }
    ]
    kept, flags = apply_safeguards(text, entities)
    assert kept == []
    assert flags[0]["type"] == "EMAIL"
    assert flags[0]["text"] == "ada@npr.org"


def test_macro_f1_perfect_and_type_mismatch() -> None:
    perfect = [["B-PER", "I-PER", "O", "B-LOC"]]
    scores = score_sequences(perfect, perfect)
    assert scores["f1"] == 1.0
    missed = score_sequences([["B-PER", "O"]], [["B-ORG", "O"]])
    assert missed["f1"] == 0.0


def _tiny_pipeline() -> NERPipeline:
    labels = [
        "O",
        "B-PER",
        "I-PER",
        "B-ORG",
        "I-ORG",
        "B-LOC",
        "I-LOC",
        "B-MISC",
        "I-MISC",
    ]
    word_vocab = Vocabulary(["<PAD>", "<UNK>", "Apple", "Tim", "Cook"])
    char_vocab = Vocabulary(["<PAD>", "<UNK>", * [chr(code) for code in range(32, 127)]])
    model = BiLSTMCRF(
        vocab_size=len(word_vocab),
        char_vocab_size=len(char_vocab),
        num_labels=len(labels),
        word_embed_dim=8,
        char_embed_dim=4,
        char_lstm_hidden_dim=4,
        hidden_dim=8,
        num_layers=1,
        dropout=0.0,
        use_crf=True,
        use_char=True,
    )
    model.eval()
    return NERPipeline(
        model=model,
        word_vocab=word_vocab,
        char_vocab=char_vocab,
        id2label=labels,
        device=torch.device("cpu"),
        checkpoint="memory://tiny",
    )


def test_health_and_empty_text_and_missing_model(monkeypatch) -> None:
    monkeypatch.setattr("api.main.load_pipeline", lambda: None)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
        assert health.json()["status"] == "degraded"

        empty = client.post("/predict", json={"text": "   "})
        assert empty.status_code == 400

        missing = client.post("/predict", json={"text": "Apple hired Tim Cook."})
        assert missing.status_code == 503


def test_predict_with_tiny_model_returns_spans(monkeypatch) -> None:
    monkeypatch.setattr("api.main.load_pipeline", _tiny_pipeline)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        assert health.json()["use_crf"] is True

        response = client.post(
            "/predict",
            json={"text": "Mail tim@apple.com about Tim Cook in Paris."},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["elapsed_ms"] >= 0
        assert isinstance(body["entities"], list)
        assert any(flag["type"] == "EMAIL" for flag in body["safeguards"])
        for entity in body["entities"]:
            assert entity["label"] in {"PER", "ORG", "LOC", "MISC"}
            assert body["text"][entity["start"] : entity["end"]] == entity["text"]


def test_load_pipeline_symbol_is_patchable() -> None:
    assert callable(load_pipeline)
