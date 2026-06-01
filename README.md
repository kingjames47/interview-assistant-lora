# LoRA Interview Assistant

A fully local, offline interview Q&A assistant built with Mistral-7B-Instruct fine-tuned using QLoRA, a RAG pipeline with ChromaDB, and a Streamlit UI.

---

## Project Structure

```
lora-interview-assistant/
├── lora_interview_assistant.py   # Single-file app: training + inference + UI
├── rag.py                        # ChromaDB ingestion + retrieval
├── train.py                      # Standalone LoRA fine-tuning script
├── requirements.txt              # Dependencies
└── README.md
```

---

## Requirements

- Python 3.10+
- NVIDIA GPU with ~12GB VRAM (tested on RTX 4070)
- CUDA 11.8+

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Fine-tune Mistral-7B with LoRA

```bash
python train.py
```

- Downloads `mistralai/Mistral-7B-Instruct-v0.2` from HuggingFace
- Trains on `ali-alkhars/interviews` dataset
- Uses QLoRA (4-bit NF4) — only ~0.05% of parameters are trained
- Saves LoRA adapter to `./mistral-lora-interview/`
- Takes ~1–2 hours on a single GPU

### 3. Launch the UI

```bash
streamlit run lora_interview_assistant.py
```

Opens at `http://localhost:8501`

---

## How It Works

```
User Question
     │
     ▼
RAG Retrieval (ChromaDB)
     │
     ▼
Context + Question → Mistral Instruct Prompt
     │
     ▼
LoRA Fine-tuned Mistral-7B (4-bit)
     │
     ▼
Structured Answer
```

1. **RAG** — query is embedded with MiniLM-L6 and matched against indexed docs in ChromaDB (top-4 chunks)
2. **Prompt** — context + question wrapped in Mistral `[INST]` format
3. **Generation** — LoRA adapter loaded on top of quantized base model; answer generated locally

---

## Adding Your Own Documents

Upload `.txt`, `.md`, or `.pdf` files via the sidebar in the UI — they get chunked (512 tokens, 64 overlap) and indexed into ChromaDB automatically.

Or ingest programmatically:

```python
from rag import RAGPipeline
rag = RAGPipeline()
rag.ingest("./my_docs_folder")
```

---

## Config

All key parameters are at the top of each file:

| Parameter | Default | File |
|---|---|---|
| LoRA rank | 16 | `train.py` |
| LoRA alpha | 32 | `train.py` |
| Epochs | 3 | `train.py` |
| Learning rate | 2e-4 | `train.py` |
| Chunk size | 512 tokens | `rag.py` |
| Top-K retrieval | 4 | `rag.py` |
| Max new tokens | 512 | `lora_interview_assistant.py` |
| Temperature | 0.7 | `lora_interview_assistant.py` |

---

## Dependencies

| Package | Purpose |
|---|---|
| `transformers` | Mistral model + tokenizer |
| `peft` | LoRA adapter |
| `trl` | SFTTrainer for fine-tuning |
| `bitsandbytes` | 4-bit quantization |
| `datasets` | HuggingFace dataset loader |
| `chromadb` | Vector store |
| `sentence-transformers` | MiniLM embeddings |
| `langchain` | Text splitter |
| `pymupdf` | PDF reading |
| `streamlit` | UI |

---

## Notes

- Run `train.py` once before launching the UI — the adapter folder `./mistral-lora-interview/` must exist
- If the adapter is missing, the UI will show a clear error message with instructions
- ChromaDB persists to `./chroma_db/` — delete this folder to reset the vector store
- The model runs fully offline after the initial HuggingFace download
- Model weights are not included in this repo — train locally or download from HuggingFace
