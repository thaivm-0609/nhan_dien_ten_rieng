"""Kiến trúc BiLSTM-CRF: CharLSTM + word embedding + BiLSTM + CRF/softmax."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torchcrf import CRF


class BiLSTMCRF(nn.Module):
    """Mô hình gán nhãn chuỗi cho NER.

    Luồng tính toán khi bật đầy đủ các thành phần:

    1. Char embedding đưa qua Char-BiLSTM, lấy trạng thái cuối hai chiều.
    2. Nối ``[word embedding ; char representation]``.
    3. BiLSTM ngữ cảnh (mặc định 2 lớp, ``hidden_dim`` mỗi hướng).
    4. Chiếu tuyến tính ra logit nhãn.
    5. CRF tính NLL và giải mã Viterbi, hoặc softmax độc lập khi tắt CRF.

    Args:
        vocab_size: Kích thước từ vựng từ.
        char_vocab_size: Kích thước từ vựng ký tự.
        num_labels: Số nhãn BIO, không tính vị trí padding.
        word_embed_dim: Chiều embedding từ.
        char_embed_dim: Chiều embedding ký tự.
        char_lstm_hidden_dim: Hidden size mỗi hướng của Char-BiLSTM.
            Vector ký tự sau khi nối hai hướng có chiều ``2 * char_lstm_hidden_dim``.
        hidden_dim: Hidden size mỗi hướng của BiLSTM ngữ cảnh.
        num_layers: Số lớp BiLSTM ngữ cảnh.
        dropout: Xác suất dropout trước lớp phân loại.
        use_crf: Bật lớp CRF. Tắt thì dùng softmax và cross-entropy.
        use_char: Bật nhánh Char-BiLSTM.
        pretrained_embeddings: Ma trận GloVe kích thước ``(vocab_size, word_embed_dim)``.
    """

    def __init__(
        self,
        vocab_size: int,
        char_vocab_size: int,
        num_labels: int,
        word_embed_dim: int = 100,
        char_embed_dim: int = 30,
        char_lstm_hidden_dim: int = 50,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.5,
        use_crf: bool = True,
        use_char: bool = True,
        pretrained_embeddings: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.char_vocab_size = char_vocab_size
        self.num_labels = num_labels
        self.word_embed_dim = word_embed_dim
        self.char_embed_dim = char_embed_dim
        self.char_lstm_hidden_dim = char_lstm_hidden_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_crf = use_crf
        self.use_char = use_char

        self.word_emb = nn.Embedding(vocab_size, word_embed_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            if tuple(pretrained_embeddings.shape) != (vocab_size, word_embed_dim):
                raise ValueError(
                    "pretrained_embeddings phải có shape "
                    f"({vocab_size}, {word_embed_dim}), nhận {tuple(pretrained_embeddings.shape)}."
                )
            self.word_emb.weight.data.copy_(pretrained_embeddings)
            self.word_emb.weight.data[0].zero_()

        char_out_dim = 0
        if use_char:
            self.char_emb = nn.Embedding(char_vocab_size, char_embed_dim, padding_idx=0)
            self.char_lstm = nn.LSTM(
                char_embed_dim,
                char_lstm_hidden_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            char_out_dim = char_lstm_hidden_dim * 2
        else:
            self.char_emb = None
            self.char_lstm = None

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            word_embed_dim + char_out_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.hidden2tag = nn.Linear(hidden_dim * 2, num_labels)
        nn.init.xavier_uniform_(self.hidden2tag.weight)
        nn.init.zeros_(self.hidden2tag.bias)

        self.crf: Optional[CRF]
        if use_crf:
            self.crf = CRF(num_labels, batch_first=True)
        else:
            self.crf = None
        self.token_loss = nn.CrossEntropyLoss(ignore_index=-100)

    def _char_representation(self, char_ids: torch.Tensor) -> torch.Tensor:
        """Lấy vector hình thái từ từ chuỗi ký tự.

        Args:
            char_ids: Tensor ``(batch, seq_len, max_word_len)``.

        Returns:
            Tensor ``(batch, seq_len, 2 * char_lstm_hidden_dim)``.
        """
        if self.char_emb is None or self.char_lstm is None:
            raise RuntimeError("Nhánh ký tự chưa được khởi tạo.")
        batch_size, seq_len, max_word_len = char_ids.shape
        flat = char_ids.view(batch_size * seq_len, max_word_len)
        embedded = self.char_emb(flat)
        lengths = (flat != 0).sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.char_lstm(packed)
        forward = hidden[-2]
        backward = hidden[-1]
        combined = torch.cat([forward, backward], dim=-1)
        return combined.view(batch_size, seq_len, -1)

    def _encode(
        self,
        token_ids: torch.Tensor,
        char_ids: torch.Tensor,
        seq_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Dựng emission logit cho cả batch.

        Args:
            token_ids: Chỉ số từ, shape ``(batch, seq_len)``.
            char_ids: Chỉ số ký tự, shape ``(batch, seq_len, max_word_len)``.
            seq_lengths: Độ dài thật của từng câu.

        Returns:
            Logit shape ``(batch, seq_len, num_labels)``.
        """
        word_vectors = self.word_emb(token_ids)
        if self.use_char:
            char_vectors = self._char_representation(char_ids)
            features = torch.cat([word_vectors, char_vectors], dim=-1)
        else:
            features = word_vectors
        features = self.dropout(features)

        lengths = seq_lengths.detach().cpu().clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            features, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        decoded, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=token_ids.size(1)
        )
        return self.hidden2tag(self.dropout(decoded))

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> List[List[int]]:
        """Giải mã nhãn tối ưu cho từng câu.

        CRF dùng Viterbi. Khi tắt CRF, lấy ``argmax`` độc lập trên từng token
        rồi cắt bỏ phần padding.

        Args:
            emissions: Logit ``(batch, seq_len, num_labels)``.
            mask: Mask bool ``(batch, seq_len)``, các vị trí thật nằm bên trái.

        Returns:
            Danh sách chuỗi id nhãn, mỗi chuỗi dài bằng số token thật.
        """
        if self.crf is not None:
            return self.crf.decode(emissions, mask=mask)
        pred_ids = emissions.argmax(dim=-1)
        predictions: List[List[int]] = []
        for index, length in enumerate(mask.sum(dim=1).tolist()):
            predictions.append(pred_ids[index, : int(length)].tolist())
        return predictions

    def forward(
        self,
        token_ids: torch.Tensor,
        char_ids: torch.Tensor,
        seq_lengths: torch.Tensor,
        tags: Optional[torch.Tensor] = None,
        decode: bool = True,
    ) -> Dict[str, object]:
        """Lan truyền xuôi, tùy chọn tính loss và giải mã.

        Args:
            token_ids: Chỉ số từ ``(batch, seq_len)``.
            char_ids: Chỉ số ký tự ``(batch, seq_len, max_word_len)``.
            seq_lengths: Độ dài thật ``(batch,)``.
            tags: Nhãn vàng ``(batch, seq_len)``. Vị trí pad dùng ``-100``.
            decode: Giải mã nhãn dự đoán. Tắt ở bước train để giảm chi phí CPU.

        Returns:
            Dict gồm ``loss`` (hoặc ``None``), ``predictions`` và ``emissions``.
        """
        if token_ids.size(0) == 0:
            raise ValueError("Batch rỗng.")
        emissions = self._encode(token_ids, char_ids, seq_lengths)
        mask = self._length_mask(seq_lengths, emissions.size(1), emissions.device)

        loss: Optional[torch.Tensor] = None
        if tags is not None:
            if self.crf is not None:
                crf_tags = tags.clone()
                crf_tags = crf_tags.masked_fill(~mask, 0)
                log_likelihood = self.crf(emissions, crf_tags, mask=mask, reduction="mean")
                loss = -log_likelihood
            else:
                loss = self.token_loss(emissions.view(-1, self.num_labels), tags.view(-1))

        predictions: Optional[List[List[int]]] = None
        if decode:
            predictions = self.decode(emissions, mask)
        return {"loss": loss, "predictions": predictions, "emissions": emissions}

    @staticmethod
    def _length_mask(seq_lengths: torch.Tensor, max_len: int, device: torch.device) -> torch.Tensor:
        """Tạo mask bool căn trái từ độ dài câu."""
        positions = torch.arange(max_len, device=device).unsqueeze(0)
        return positions < seq_lengths.unsqueeze(1)


def build_model(
    config: dict,
    vocab_size: int,
    char_vocab_size: int,
    num_labels: int,
    pretrained_embeddings: Optional[torch.Tensor] = None,
    use_crf: Optional[bool] = None,
    use_char: Optional[bool] = None,
) -> BiLSTMCRF:
    """Khởi tạo mô hình từ khối ``model`` trong config.

    Args:
        config: Toàn bộ dictionary cấu hình.
        vocab_size: Số từ, gồm ``<PAD>`` và ``<UNK>``.
        char_vocab_size: Số ký tự, gồm token đặc biệt.
        num_labels: Số nhãn BIO.
        pretrained_embeddings: Ma trận GloVe đã căn vocab, nếu có.
        use_crf: Ghi đè ``model.use_crf`` khi chạy ablation.
        use_char: Ghi đè nhánh ký tự. Config gốc không có khóa này; mặc định bật.

    Returns:
        Mô hình chưa chuyển device.
    """
    model_cfg = config["model"]
    crf_enabled = model_cfg["use_crf"] if use_crf is None else use_crf
    char_enabled = True if use_char is None else use_char
    return BiLSTMCRF(
        vocab_size=vocab_size,
        char_vocab_size=char_vocab_size,
        num_labels=num_labels,
        word_embed_dim=int(model_cfg["word_embed_dim"]),
        char_embed_dim=int(model_cfg["char_embed_dim"]),
        char_lstm_hidden_dim=int(model_cfg["char_lstm_hidden_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_layers=int(model_cfg["num_layers"]),
        dropout=float(model_cfg["dropout"]),
        use_crf=bool(crf_enabled),
        use_char=bool(char_enabled),
        pretrained_embeddings=pretrained_embeddings,
    )


def model_hyperparameters(model: BiLSTMCRF) -> Dict[str, object]:
    """Thu siêu tham số cần thiết để dựng lại mô hình từ checkpoint."""
    return {
        "vocab_size": model.vocab_size,
        "char_vocab_size": model.char_vocab_size,
        "num_labels": model.num_labels,
        "word_embed_dim": model.word_embed_dim,
        "char_embed_dim": model.char_embed_dim,
        "char_lstm_hidden_dim": model.char_lstm_hidden_dim,
        "hidden_dim": model.hidden_dim,
        "num_layers": model.num_layers,
        "dropout": model.dropout.p,
        "use_crf": model.use_crf,
        "use_char": model.use_char,
    }


def load_model_from_checkpoint(
    path: str,
    device: torch.device,
) -> tuple[BiLSTMCRF, dict]:
    """Nạp mô hình và metadata từ file checkpoint.

    Args:
        path: Đường dẫn file ``.pt``.
        device: Thiết bị đặt mô hình sau khi nạp.

    Returns:
        Cặp ``(model, checkpoint_dict)``. Mô hình ở chế độ ``eval``.
    """
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    hyper = checkpoint["model_config"]
    model = BiLSTMCRF(
        vocab_size=int(hyper["vocab_size"]),
        char_vocab_size=int(hyper["char_vocab_size"]),
        num_labels=int(hyper["num_labels"]),
        word_embed_dim=int(hyper["word_embed_dim"]),
        char_embed_dim=int(hyper["char_embed_dim"]),
        char_lstm_hidden_dim=int(hyper["char_lstm_hidden_dim"]),
        hidden_dim=int(hyper["hidden_dim"]),
        num_layers=int(hyper["num_layers"]),
        dropout=float(hyper["dropout"]),
        use_crf=bool(hyper["use_crf"]),
        use_char=bool(hyper["use_char"]),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, checkpoint
