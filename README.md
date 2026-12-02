# 02VQ_NhanDienTenRieng

Hệ thống giám sát và phân tích tin tức truyền thông. Mô hình nhận dạng thực thể tên riêng (NER) trên tiếng Anh theo chuẩn CoNLL-2003, kiến trúc **Char-BiLSTM + GloVe + BiLSTM + CRF**.

Tên gói mã nguồn gốc trong spec là `news-ner-bilstm-crf`. Thư mục làm việc của bài tập là `02VQ_NhanDienTenRieng`.

Nhãn IOB2: `PER`, `ORG`, `LOC`, `MISC`, `O`.

Mục tiêu vận hành:

- Strict Span Macro-F1 trên tập test ≥ 0.88, tính bằng `seqeval`.
- Latency dự đoán API dưới 150 ms mỗi câu trên CPU.

## Cấu trúc

```text
02VQ_NhanDienTenRieng/
├── api/            # FastAPI: /health, /predict, regex safeguard
├── configs/        # Siêu tham số và đường dẫn dữ liệu
├── data/
│   ├── raw/        # eng.train, eng.testa, eng.testb
│   ├── processed/  # vocab, label map, ma trận GloVe đã căn
│   └── embeddings/ # glove.6B.100d.txt
├── src/            # data loader, model, trainer, evaluator
├── tests/
├── ui/             # Streamlit dashboard
├── Makefile
└── requirements.txt
```

Mọi đường dẫn dữ liệu đọc từ `configs/config.yaml`. Không sửa đường dẫn trong code khi đổi máy.

## Cài đặt

Python 3.10 trở lên.

```powershell
cd 02VQ_NhanDienTenRieng
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Dòng cài `torch` từ chỉ mục CPU giữ bản nhẹ, phù hợp ràng buộc latency trên CPU. Nếu máy có CUDA và muốn dùng GPU, bỏ dòng chỉ mục CPU rồi cài `requirements.txt` bình thường. Khóa `training.device` đang là `cuda`; code tự chuyển sang CPU khi không có GPU.

Trên môi trường có GNU Make:

```bash
make setup
make test
```

PowerShell không có `make`. Các lệnh tương đương nằm ở từng mục bên dưới.

## Dữ liệu

CoNLL-2003 không được đóng gói sẵn trong repo. Đặt ba file gốc vào `data/raw/`:

- `eng.train`
- `eng.testa` (validation)
- `eng.testb` (test)

Nguồn thường dùng: bản phát hành CoNLL-2003 NER của Đại học Antwerp (`https://www.clips.uantwerpen.be/conll2003/ner/`). Mỗi dòng có bốn cột `Token POS Chunk NER`, câu cách nhau bởi dòng trống.

GloVe 100 chiều:

1. Tải `https://nlp.stanford.edu/data/glove.6B.zip`.
2. Giải nén `glove.6B.100d.txt` vào `data/embeddings/`.

File này là bản chữ thường. Lúc căn embedding, token được tra đúng dạng gốc rồi tới dạng lower. Từ không có trong GloVe giữ vector ngẫu nhiên và vẫn được học khi train.

```powershell
python src/data_loader.py
```

Lệnh này ghi `data/processed/word_vocab.json`, `char_vocab.json`, `label_map.json` và `word_embeddings.pt`. Vocab chỉ học từ tập train. Nếu chưa có GloVe, vocab vẫn được ghi và trainer sẽ cảnh báo rồi khởi tạo embedding ngẫu nhiên. F1 khi đó không đạt mục tiêu 0.88.

## Huấn luyện

```powershell
python src/trainer.py --config configs/config.yaml
```

Checkpoint tốt nhất theo macro-F1 trên `eng.testa` được ghi tại:

- `checkpoints/bilstm_crf.pt`
- `checkpoints/best.pt` (bản API sẽ nạp)

Ablation, mỗi lệnh một lần train riêng:

```powershell
python src/trainer.py --config configs/config.yaml --use-crf false
python src/trainer.py --config configs/config.yaml --use-char false
```

Sinh ra `checkpoints/bilstm_only.pt` và `checkpoints/bilstm_crf_no_char.pt`. `best.pt` chỉ cập nhật ở cấu hình đầy đủ (word + char + CRF) để API không bị trỏ nhầm sang bản ablation.

## Đánh giá

```powershell
python src/evaluator.py --config configs/config.yaml
python src/evaluator.py --config configs/config.yaml --ablation
```

Báo cáo in ra stdout và lưu `checkpoints/eval_report.json` hoặc `checkpoints/ablation_report.json`. Metric là Strict Span Macro-F1 của `seqeval` (`average="macro"`).

Ba cấu hình ablation:

1. BiLSTM-CRF đầy đủ.
2. BiLSTM-Only: bỏ CRF, softmax độc lập từng token.
3. BiLSTM-CRF không Char embedding.

## API

```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

- `GET /health`: trạng thái process, thiết bị, cờ CRF/char, đường dẫn checkpoint.
- `POST /predict`: body `{"text": "US President Biden met with Apple CEO Tim Cook in Washington."}`.

Văn bản rỗng hoặc chỉ có khoảng trắng trả HTTP 400. Chưa có checkpoint trả HTTP 503. Lỗi không lường trước trả HTTP 500.

Câu dài được tách trước khi đưa vào BiLSTM vì mô hình học trên câu CoNLL, không học cả bài báo một mạch. Mỗi khúc tối đa 128 token. Độ tin cậy là xác suất softmax của nhãn đã chọn tại từng token (emission confidence), lấy trung bình trên span.

`api/safeguards.py` gỡ span NER nếu chồng lên email, URL hoặc số điện thoại. Các đoạn đó trả về trong trường `safeguards`, không gán thành PER/ORG/LOC/MISC.

Biến môi trường `NER_CHECKPOINT` trỏ tới file `.pt` khác `best.pt` khi cần phục vụ một checkpoint cụ thể.

## Dashboard

Chạy API trước, rồi:

```powershell
streamlit run ui/app.py
```

Giao diện hai cột:

- Trái: chọn bài mẫu hoặc dán tin tiếng Anh.
- Phải: bài được highlight (`PER` xanh dương, `ORG` đỏ, `LOC` xanh lá, `MISC` vàng), phân bố nhãn và top 5 thực thể.

Địa chỉ API mặc định lấy cổng trong `configs/config.yaml` và gọi `127.0.0.1`.

## Kiểm thử

```powershell
pytest tests/
```

`tests/test_data.py` kiểm tra định dạng CoNLL và span BIO. `tests/test_model.py` kiểm tra forward, Viterbi/softmax và backward của ba biến thể ablation. `tests/test_api.py` kiểm tra HTTP 400/503 và một pipeline nhỏ không cần checkpoint thật.

## Ghi chú triển khai

- Char-BiLSTM lấy hidden state cuối của hai hướng. Vector ký tự có chiều `2 * char_lstm_hidden_dim` (mặc định 100) rồi nối với GloVe 100d.
- BiLSTM ngữ cảnh 2 lớp, hidden 256 mỗi hướng, dropout 0.5.
- CRF dùng `pytorch-crf`: loss là negative log-likelihood, suy luận bằng Viterbi.
- Padding từ và ký tự dùng chỉ số 0. Nhãn pad là `-100` và không đi vào loss.
- DataLoader đặt `num_workers=0` để chạy trên Windows.
