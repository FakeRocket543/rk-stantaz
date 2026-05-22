# Stanza NLP ONNX 加速 — 技術筆記與操作說明

> Repo: `ssh://git@git.lcn.tw:2222/felix/rk-stantaz.git`
> 裝置: NanoPi M6 (RK3588S, 8GB RAM, aarch64)
> 最後更新: 2026-05-22

---

## 1. 專案目標

在 ARM64 邊緣裝置上加速 Stanza NLP 推理，聚焦 **NER（命名實體辨識）** 與 **Dep（依存句法分析）** 兩條 pipeline，目標是零修改 Stanza 原始碼、 monkey-patch 方式注入 ONNX Runtime。

## 2. 環境

| 項目 | 值 |
|------|------|
| OS | Debian, kernel 6.1.118 (FriendlyELEC) |
| CPU | RK3588S 4x A76 + 4x A55 |
| NPU | 6 TOPS (Mali-CORE, rknpu driver 0.9.8) |
| Python venv | `/home/felix/stanza-test/` (Python 3.12) |
| Stanza | 1.12.0 |
| PyTorch | 2.7.0 |
| ONNX Runtime | CPUExecutionProvider, 4 threads |
| ONNX | 1.16.2（注意：rknn-toolkit2 需 <1.21） |
| rknn-toolkit2 | 2.3.2（模型轉檔用） |
| rknn-toolkit-lite2 | 2.3.2（裝置端 NPU 推理用） |
| 工作目錄 | `/mnt/nvme/stanza-npu-test/` |

## 3. Stanza Pipeline 架構

```
 tokenize → pos (HighwayLSTM) → lemma → ner / depparse
                              ↑              ↑
                         CharLM fwd/bwd  CharLM fwd/bwd
```

### 3.1 CharacterLanguageModel (CharLM)

每個需要字元級特徵的 processor 都有一組 forward + backward CharLM：

```python
model.charmodel_forward   # 正向字元語言模型
model.charmodel_backward  # 反向字元語言模型
```

內部結構：
```
chars (int tensor, vocab_size=948)
  → char_emb (Embedding)
  → dropout
  → charlstm.lstm (Bidirectional LSTM)
  → decoder (Linear)
```

呼叫路徑：`build_char_representation(text)` → `forward(chars, charlens)` → 回傳 embeddings。

### 3.2 HighwayLSTM（Dep parser 使用）

Dep 的 `parserlstm` 是一個 3 層的 HighwayLSTM：

```python
parserlstm.num_layers = 3
parserlstm.lstm[i].lstm  # 每層是 Bidirectional LSTM (hidden=400)
parserlstm.gate[i]       # Linear: input_dim → hidden*2
parserlstm.highway[i]    # Linear: input_dim → hidden*2, activation=tanh
```

每層的 forward 邏輯：
```python
out, (ht, ct) = lstm[i](input, (h0, c0))
gate = sigmoid(gate[i](input))
hw  = tanh(highway[i](input))
output = out + gate * hw  # highway 連接
```

初始狀態來自 `dep_model.parserlstm_h_init` 和 `parserlstm_c_init`（可學習參數）。

### 3.3 Pipeline 中的 CharLM 數量

| Pipeline | Processors | CharLM 模型數 |
|----------|-----------|-------------|
| NER | pos + ner | 4（POS fwd/bwd + NER fwd/bwd） |
| Dep | pos + depparse | 4（POS fwd/bwd + Dep fwd/bwd） |

每個 CharLM 約 18 MB ONNX 模型，共 8 個。

## 4. 加速策略

### 4.1 CharLM ONNX（最大收益）

**原理**：將 `char_emb → LSTM → decoder` 中的 LSTM 子圖導出為 ONNX，用 ORT 推理。

**為什麼有效**：Stanza 的 PyTorch LSTM 在 CPU 上有大量 Python overhead（PackedSequence 處理、逐層迴圈），ORT 的 C++ 最佳化 + graph fusion 能消除這些 overhead。

**子圖加速比**：
- CharLM forward: 225ms → 36ms（**6.22x**）
- CharLM backward: 246ms → 37ms（**6.70x**）

### 4.2 Dep parserlstm ONNX（額外收益）

**原理**：將 HighwayLSTM 的每層 LSTM 分別導出 ONNX，highway gating 在 Python 端用矩陣乘法完成。

**為什麼不能整包導出**：PyTorch ONNX export 對 bidirectional LSTM 的 hidden state shape 有 trace 問題（batch 維度跟 seq 維度混淆），改為逐層導出避開此問題。

**為什麼 highway 在 Python 做**：gate/highway 只是簡單的 Linear 層，ONNX 導出的額外 overhead 不值得。直接用 PyTorch 的矩陣乘法即可。

**子圖加速比**：
- Dep core LSTM subgraph: 186ms → 34ms（**5.49x**）

### 4.3 NPU 路線（失敗）

**測試結果**：
| 配置 | CharLM seq=64 | CharLM seq=128 |
|------|-------------|--------------|
| CPU ORT | 46ms | 94ms |
| RK3588S NPU | 53ms | 106ms |

**結論**：LSTM 的 step-by-step 序列依賴特性讓 NPU 大量 core 閒置，NPU 是為 CNN/Transformer 大矩陣並行設計的。CPU ORT 是 LSTM 加速的最佳路線。

## 5. Monkey-Patch 技術

### 5.1 Instance-level Patch（CharLM）

用 `types.MethodType` 綁定到**實例**而非類別，確保每個 CharLM 用各自的 ONNX session：

```python
import types

def patch_charlm(charmodel, ort_session):
    def patched(self, chars, charlens, hidden=None):
        with torch.no_grad():
            np_in = chars.detach().cpu().numpy().astype(np.int64)
            out = ort_session.run(None, {"chars": np_in})[0]
            out_t = torch.from_numpy(out).to(chars.device)
            decoded = self.decoder(self.dropout(out_t))
            return out_t, hidden, decoded
    charmodel.forward = types.MethodType(patched, charmodel)
```

**關鍵**：
- 原版 `forward` 接受 `(chars, charlens, hidden=None)` 三個參數
- Patch 後用 ORT 跑 `char_emb + LSTM`，decoder 仍在 PyTorch 端
- 不做 `pack_padded_sequence`（ONNX LSTM 直接吃 padded tensor）

### 5.2 Per-layer LSTM Patch（Dep parserlstm）

```python
def patched_hlstm(self, input, seqlens, hx=None):
    # 1. Unpack PackedSequence → padded
    padded, lengths = pad_packed_sequence(input, batch_first=True)

    # 2. 準備初始狀態 h0, c0
    h0 = h_init.expand(num_layers*2, batch_size, hidden_dim)
    c0 = c_init.expand(...)

    # 3. 逐層跑 ORT LSTM
    x = padded.transpose(0, 1)  # (seq, batch, feat) for LSTM
    for l in range(num_layers):
        out = ort_sessions[l].run(None, {
            "x": x.cpu().numpy(), 
            "h0": h0[...], "c0": c0[...]
        })
        out_t = torch.from_numpy(out[0]).to(device)
        gate = torch.sigmoid(x @ gate_w[l].T + gate_b[l])
        hw   = torch.tanh(x @ highway_w[l].T + highway_b[l])
        x = out_t + gate * hw

    # 4. Repack 結果
    return pack_padded_sequence(x.transpose(0,1), lengths, batch_first=True)
```

**關鍵**：
- LSTM 輸入格式是 `(seq, batch, feat)` 不是 `(batch, seq, feat)`
- 初始狀態從 `dep_model.parserlstm_h_init` 取得（可學習參數）
- Highway gating 在 Python 做矩陣乘法（gate/highway 權重事先 extract）
- 輸出需要 repack 成 `PackedSequence` 給下游 biaffine parser

## 6. ONNX 匯出

### 6.1 CharLM 匯出

```python
class CharLMCore(nn.Module):
    """只包含 char_emb + LSTM 的子圖"""
    def __init__(self, charmodel):
        super().__init__()
        self.char_emb = charmodel.char_emb
        self.lstm = charmodel.charlstm.lstm
        self.drop = nn.Dropout(0.0)  # eval mode, 不丟棄
    def forward(self, chars):
        return self.lstm(self.drop(self.char_emb(chars)))[0]

# 匯出
dummy = torch.randint(0, 948, (1, 15))  # vocab_size=948
torch.onnx.export(
    core, dummy, path,
    input_names=["chars"], output_names=["hidden"],
    dynamic_axes={"chars": {0:"batch",1:"seq"}, "hidden":{0:"batch",1:"seq"}},
    opset_version=17, do_constant_folding=True, dynamo=False,
)
```

每個模型約 18 MB。

### 6.2 Dep LSTM 逐層匯出

```python
# 從 HighwayLSTM 中提取每層的 LSTM
for i, hlstm_layer in enumerate(parserlstm.lstm):
    lstm = hlstm_layer.lstm  # nn.LSTM(bidirectional=True)
    
    # 建立乾淨的 LSTM 實例並載入權重
    core = nn.LSTM(input_dim, 400, num_layers=1, bidirectional=True)
    core.load_state_dict(lstm.state_dict())
    
    # 用 dummy h0/c0 匯出
    dummy_x = torch.randn(1, 1, input_dim)
    dummy_h = torch.zeros(2, 1, 400)  # 2 directions
    dummy_c = torch.zeros(2, 1, 400)
    
    torch.onnx.export(core, (dummy_x, (dummy_h, dummy_c)), path,
        input_names=["x","h0","c0"],
        output_names=["out","hn","cn"],
        dynamic_axes={...},
        opset_version=17, ...)
```

三層模型大小：34.5 MB + 14.7 MB + 14.7 MB。

### 6.3 Pitfall：Bidirectional LSTM ONNX Shape

**問題**：PyTorch ONNX export 在 trace bidirectional LSTM 時，會把 `batch_size` 和 `seq_len` 維度搞混。如果匯出時 batch=1，trace 會把 seq_len 當成 batch 維度。

```
RuntimeError: Expected hidden[0] size (2, tensor(15), 400), got [tensor(2), tensor(1), tensor(400)]
```

**解法**：逐層匯出，每層是獨立的 `nn.LSTM(num_layers=1)`，避免多層堆疊造成的 trace 問題。

## 7. 完整操作步驟

### 7.1 環境準備

```bash
# 建立 venv
python3.12 -m venv /home/felix/stanza-test
source /home/felix/stanza-test/bin/activate

# 安裝依賴
pip install stanza torch onnxruntime onnx==1.16.2
pip install rknn-toolkit2 rknn-toolkit-lite2  # NPU 實驗用（可選）

# 下載 Stanza 模型（首次使用會自動下載）
python -c "import stanza; stanza.download('en')"
```

### 7.2 匯出 ONNX + Benchmark

```bash
cd /mnt/nvme/stanza-npu-test

# 完整 benchmark（CharLM + parserlstm，含正確性驗證）
PYTHONPATH=/home/felix/stanza-test/lib/python3.12/site-packages \
/home/felix/stanza-test/bin/python -u scripts/full_combined_bench.py
```

這個腳本會自動：
1. 載入 Stanza pipeline（NER + Dep）
2. 匯出所有 ONNX 模型到 `onnx/`
3. Monkey-patch CharLM + parserlstm
4. 驗證正確性（與原始 pipeline 比對）
5. 跑 baseline vs patched benchmark
6. 儲存結果到 `benchmarks/full_combined_v2_results.json`

### 7.3 只跑 CharLM 加速

```bash
PYTHONPATH=/home/felix/stanza-test/lib/python3.12/site-packages \
/home/felix/stanza-test/bin/python -u scripts/full_charlm_bench.py
```

### 7.4 只跑 Dep parserlstm 加速

```bash
PYTHONPATH=/home/felix/stanza-test/lib/python3.12/site-packages \
/home/felix/stanza-test/bin/python -u scripts/dep_parserlstm_bench.py
```

## 8. Benchmark 結果

### 8.1 Pipeline 總體

| Pipeline | Baseline | CharLM ONNX | CharLM + parserlstm ONNX | 正確性 |
|----------|----------|-------------|--------------------------|--------|
| **NER** | 1904 ms | 512 ms (3.8x) | **520 ms (3.66x)** | ✓ 完全匹配 |
| **Dep** | 2189 ms | 777 ms (2.86x) | **655 ms (3.34x)** | ✓ 完全匹配 |

> NER 的 CharLM-only 反而比 CharLM+parserlstm 快一點，因為 NER pipeline 不含 parserlstm（那個 patch 只影響 Dep pipeline）。

### 8.2 子圖加速

| 子圖 | PyTorch | ONNX ORT | 加速比 |
|------|---------|----------|--------|
| CharLM forward | 225 ms | 36 ms | 6.22x |
| CharLM backward | 246 ms | 37 ms | 6.70x |
| POS core LSTM | 49 ms | 5 ms | 9.06x |
| NER core LSTM | 59 ms | 4 ms | 14.97x |
| Dep core LSTM | 186 ms | 34 ms | 5.49x |

### 8.3 NPU 結果（已驗證不適用）

| 配置 | seq=32 | seq=48 | seq=64 | seq=128 |
|------|--------|--------|--------|---------|
| CPU ORT | 24 ms | 36 ms | 46 ms | 94 ms |
| RK3588S NPU | 0.31 ms | 0.31 ms | 53 ms | 110 ms |

seq≤48 時 NPU 看似極快（0.3ms），但 seq=64+ 時急劇退化。且 NPU 的 seq≤48 結果可信度存疑（可能是 NPU 內部 buffer 錯位）。實際使用句子長度通常 >64，NPU 無優勢。

## 9. 檔案結構

```
/mnt/nvme/stanza-npu-test/
├── doc/
│   └── NOTES.md              ← 本文件
├── scripts/
│   ├── full_combined_bench.py    # 主力：CharLM + parserlstm 完整 benchmark
│   ├── full_charlm_bench.py      # CharLM-only 8 模型 benchmark
│   ├── dep_parserlstm_bench.py   # Dep parserlstm 逐層 ONNX benchmark
│   ├── combined_bench.py         # 早期版本（HighwayLSTM 整包匯出，有正確性問題）
│   ├── monkey_patch_pipeline.py  # POS/NER/Dep core LSTM patches（早期版本）
│   ├── charlm_onnx_v2.py         # CharLM ONNX v2 export + patch
│   ├── bench_final.py            # LSTM subgraph export script
│   └── pipeline_integration.py   # Pipeline 整合測試
├── benchmarks/
│   ├── full_combined_v2_results.json  # 最終結果
│   ├── full_charlm_results.json       # CharLM-only 結果
│   ├── dep_parserlstm_results.json    # parserlstm 結果
│   └── charlm_v2_results.json         # 早期 CharLM v2 結果
├── onnx/                          # ONNX 模型（gitignored，約 1.1 GB）
│   ├── charlm_*_forward.onnx     # 8 個 CharLM forward/backward
│   ├── charlm_*_backward.onnx
│   ├── dep_lstm_l0.onnx          # Dep parserlstm 3 層
│   ├── dep_lstm_l1.onnx
│   ├── dep_lstm_l2.onnx
│   └── *.rknn                    # RKNN 實驗模型（已驗證不適用）
├── rknn/                          # RKNN 相關測試檔
├── data/                          # 測試資料
├── kernel-source/                 # FriendlyELEC kernel source（編譯 rknpu driver 用）
├── .gitignore
└── README.md
```

## 10. 已知問題與 Pitfalls

### 10.1 `onnx` 版本衝突

- `rknn-toolkit2` 內部 import `onnx.mapping`，在 `onnx>=1.21` 被移除
- **解法**：鎖定 `onnx==1.16.2`

### 10.2 NPU 權限

- NPU device 在 `/dev/dri/renderD129`（DRM 子系統）
- 需要 `render` group 權限
- 用 `sg render -c "python ..."` 或 `sudo` 執行
- udev rule 可設永久權限：
  ```
  # /etc/udev/rules.d/99-rknpu.rules
  SUBSYSTEM=="drm", KERNEL=="renderD129", MODE="0666"
  SUBSYSTEM=="drm", KERNEL=="card1", MODE="0666"
  ```

### 10.3 NPU Driver 版本

- FriendlyELEC 出廠 driver 是 rknpu 0.9.8（DRM-based）
- Runtime 是 librknnrt 2.3.0
- 兩者相容，但 driver 0.9.8 不建立 `/dev/rknpu` char device（只建立 DRM node）
- `rknn-toolkit-lite2` 可透過 DRM node 存取 NPU

### 10.4 PackedSequence 處理

- Stanza 大量使用 `PackedSequence` 處理變長序列
- ONNX 不支援 `PackedSequence`，需要在 patch 中手動 unpack → pad → ONNX → repack
- CharLM 的 patch 直接跳過 packing（padding 部分的 LSTM output 不影響結果，因為下游只取特定 offset）

### 10.5 LSTM 初始狀態

- Dep parserlstm 的 `h_init` / `c_init` 是**可學習參數**（不是 zeros）
- ONNX 推理時必須正確傳入這些初始狀態，否則 deprel 結果會完全錯誤
- CharLM 的 LSTM 也用 h0/c0，但從 zeros 開始即可（Stanza 預設行為）

### 10.6 Highway LSTM 的 `highway_func`

- Dep parserlstm 的 `highway_func = torch.tanh`
- 在 Python 端做 highway gating 時必須用 `torch.tanh`，不是 `torch.relu` 或其他激活函數

## 11. 後續可能方向

1. **POS pipeline 的 HighwayLSTM ONNX**：跟 Dep 同理，POS 也有 3 層 HighwayLSTM
2. **量化（INT8/FP16）**：ONNX Runtime 支援 quantization，可能在 ARM 上再加速
3. **多執行緒 parallel batch**：ORT 支援 intra-op parallelism，調整 thread count
4. **其他語言模型**：Stanza 支援 60+ 語言，同一 patch 理論上可通用
5. **其他 NLP 框架比較**：spaCy、Stanza-UDPipe 等在 ARM 上的效能

## 12. 快速參考

```bash
# 一鍵跑完整 benchmark
cd /mnt/nvme/stanza-npu-test && \
PYTHONPATH=/home/felix/stanza-test/lib/python3.12/site-packages \
/home/felix/stanza-test/bin/python -u scripts/full_combined_bench.py

# 查看 ONNX 模型
ls -lh onnx/*.onnx | awk '{print $5, $9}'

# 查看結果
cat benchmarks/full_combined_v2_results.json | python3 -m json.tool

# Git push
cd /mnt/nvme/stanza-npu-test && git add -A && git commit -m "..." && git push
```
