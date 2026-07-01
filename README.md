# 🎬 Temporal Video Question Answering using Fine-Tuned Qwen2-VL and vLLM

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?style=for-the-badge&logo=pytorch)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Datasets-yellow?style=for-the-badge)](https://huggingface.co/datasets/jylins/videomarathon)
[![vLLM](https://img.shields.io/badge/Inference-vLLM-3B82F6?style=for-the-badge)](https://github.com/vllm-project/vllm)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-GPU%20Accelerated-FFD600?style=for-the-badge&logo=googlecolab)](https://colab.research.google.com/)

A polished, end-to-end vision-language pipeline to teach a multi-modal model to reason about events in long videos and sequence actions over time. This project implements dataset loading, uniform frame sampling, QLoRA fine-tuning on the **VideoMarathon** dataset with **Qwen2-VL-2B-Instruct**, model merging, and high-performance inference serving via **vLLM**—all runnable in Google Colab.

---

## 📌 Project Architecture

```mermaid
flowchart TD
    A[Hugging Face: VideoMarathon Dataset] -->|Download & Split| B[prepare_dataset.py]
    B -->|Save splits| C[(data/train.csv & test.csv)]
    C -->|Load Metadata| D[Colab Notebook Training Loop]
    D -->|Uniform Frame Sampling| E[video_utils.py]
    E -->|Convert to PIL list| F[qwen_vl_utils Processor]
    F -->|Mask Prompt Labels -100| G[Custom VideoQA Collator]
    G -->|Train QLoRA Adapters| H[Qwen2-VL-2B-Instruct]
    H -->|Save Adapter| I[./qwen2_vl_lora_adapter]
    I -->|Merge Weights| J[FP16 Merged Model]
    J -->|Load & Benchmark| K[vLLM Inference Engine]
```

---

## ✨ Features

- **🚀 Dual-Environment Execution**: Fully optimized for local data preprocessing (Windows/macOS/Linux) and Google Colab GPU runtimes for resource-heavy training and serving.
- **🖼️ Custom Frame Sampling**: Seek-based uniform sampling extracting exact frame lists (e.g. 8 frames) across video durations, minimizing VRAM usage while preserving temporal progression.
- **🏷️ Smart Label Masking**: A custom PyTorch Data Collator that sets the prompt token labels to `-100` so the loss only propagates through the model's actual answer tokens.
- **🛡️ Fallback Downloader**: Integrates `yt-dlp` to download video clips, with a robust fallback that dynamically generates animated dummy video clips using OpenCV if YouTube rate limits are hit.
- **📊 Detailed Evaluation**: Base vs. Fine-tuned model comparison reporting multiple-choice accuracy, per-topic breakdowns (temporality, event, action), and qualitative comparisons.
- **⚡ High-Throughput Serving**: Merges the LoRA adapter weights and loads them into **vLLM** to benchmark Time-To-First-Token (TTFT) and token generation throughput.

---

## 🗂️ Project Structure

```text
.
├── README.md                 # Main documentation
├── requirements.txt          # GPU/Google Colab requirements (Transformers, PEFT, vLLM)
├── requirements-local.txt    # Lightweight local dependencies (no vLLM/bitsandbytes)
├── .gitignore                # Ignored caches, venvs, logs, CSVs, and weights
├── src/
│   ├── prepare_dataset.py    # Downloads & prepares train/test splits from HF
│   └── video_utils.py        # Custom OpenCV uniform frame sampling helper
└── notebooks/
    └── temporal_video_qa_colab.ipynb  # End-to-end Google Colab workbook
```

---

## 🚀 Quick Start

### Phase 1: Local Preprocessing & Split Generation

Run this step locally on your system to download the dataset metadata and construct the splits.

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Datahustler26/Temporal-Video-Question-Answering-using-Fine-Tuned-Qwen2-VL-and-vLLM.git
   cd Temporal-Video-Question-Answering-using-Fine-Tuned-Qwen2-VL-and-vLLM
   ```

2. **Install local requirements**:
   ```bash
   pip install -r requirements-local.txt
   ```

3. **Run dataset preparation**:
   ```bash
   python src/prepare_dataset.py
   ```
   This will download dataset partitions, sample multiple-choice QA pairs, and save splits inside:
   - `data/train.csv`
   - `data/test.csv`

---

### Phase 2: Google Colab Training & Serving

Upload the project folder to Google Drive or clone it directly inside Google Colab (with a GPU runtime: **T4**, **L4**, or **A100**).

1. **Open the Notebook**: Open [temporal_video_qa_colab.ipynb](notebooks/temporal_video_qa_colab.ipynb) in Colab.
2. **Install Dependencies**: The first cells run the Colab package installation:
   ```bash
   pip install -r requirements.txt
   ```
3. **Execute cells sequentially**:
   - Imports libraries and links `video_utils.py`.
   - Downloads/generates training video clips (using fallbacks if needed).
   - Initializes the 4-bit quantized base model and LoRA configs.
   - Performs a quick, convergent training loop (30 steps).
   - Merges adapters and benchmarks throughput using **vLLM**.

---

## ⚙️ Model Configurations

| Parameter | Configuration Value |
| :--- | :--- |
| **Base Model** | `Qwen/Qwen2-VL-2B-Instruct` |
| **Quantization** | 4-bit NF4 (`BitsAndBytesConfig`) |
| **LoRA Rank (r)** | 16 |
| **LoRA Alpha (α)** | 32 |
| **Target Modules** | `q_proj`, `v_proj`, `k_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| **Task Type** | `CAUSAL_LM` |
| **LoRA Dropout** | 0.05 |

---

## 📈 Scalability Guide (Handling 100,000+ Videos)

When moving from a local sandbox to production-scale training on 100k+ videos:
1. **Decoupled Pre-processing**: Extracting frames during training creates CPU bottlenecks. Pre-extract frames and save them in compressed formats (JPEG/WebP) in cloud object storage (S3/GCS) beforehand.
2. **Distributed Training**: Single GPU training will not scale. Use **PyTorch FSDP** or **DeepSpeed ZeRO-3** across multi-GPU nodes (e.g. 8x A100/H100) to shard model weights and gradients.
3. **Streaming Loaders**: Stream data shards just-in-time using libraries like `Ray Data` or Hugging Face's iterable datasets instead of saving all videos onto local disks.
