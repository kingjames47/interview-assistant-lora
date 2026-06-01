"""
╔══════════════════════════════════════════════════════════════╗
║         LoRA Interview Assistant — Single File App           ║
║  Mistral-7B-Instruct · QLoRA Fine-tune · RAG · Streamlit    ║
╚══════════════════════════════════════════════════════════════╝

SETUP:
    pip install torch transformers accelerate bitsandbytes peft trl \
                chromadb sentence-transformers langchain \
                langchain-text-splitters pymupdf datasets streamlit

STEP 1 — Fine-tune (run once, needs ~16GB VRAM):
    python lora_interview_assistant.py --train

STEP 2 — Launch UI:
    streamlit run lora_interview_assistant.py
"""

import sys
import os
import glob
import argparse
import tempfile

# ══════════════════════════════════════════════════════════════
# CONFIG — edit these to change behaviour
# ══════════════════════════════════════════════════════════════
BASE_MODEL     = "mistralai/Mistral-7B-Instruct-v0.2"
DATASET_ID     = "ali-alkhars/interviews"
ADAPTER_PATH   = "./mistral-lora-interview"
CHROMA_PATH    = "./chroma_db"
EMBED_MODEL    = "all-MiniLM-L6-v2"

# Training
LORA_RANK      = 16
LORA_ALPHA     = 32
LORA_DROPOUT   = 0.05
MAX_SEQ_LEN    = 512
BATCH_SIZE     = 2
GRAD_ACCUM     = 4
EPOCHS         = 3
LR             = 2e-4

# Generation
MAX_NEW_TOKENS     = 512
TEMPERATURE        = 0.7
TOP_P              = 0.9
REPETITION_PENALTY = 1.1

# RAG
CHUNK_SIZE    = 512
CHUNK_OVERLAP = 64
TOP_K         = 4


# ══════════════════════════════════════════════════════════════
# MODULE 1 — RAG PIPELINE
# ══════════════════════════════════════════════════════════════
class RAGPipeline:
    def __init__(self):
        import chromadb
        from chromadb.utils import embedding_functions
        from langchain.text_splitter import RecursiveCharacterTextSplitter

        self.client   = chromadb.PersistentClient(path=CHROMA_PATH)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name="interview_docs",
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        print(f"[RAG] ChromaDB ready — {self.collection.count()} chunks indexed")

    def ingest(self, path: str):
        if os.path.isdir(path):
            files = (
                glob.glob(f"{path}/**/*.txt",  recursive=True) +
                glob.glob(f"{path}/**/*.md",   recursive=True) +
                glob.glob(f"{path}/**/*.pdf",  recursive=True)
            )
        else:
            files = [path]

        if not files:
            print(f"[RAG] No documents found at {path}")
            return

        docs, ids, metas = [], [], []
        for fpath in files:
            raw = self._read_file(fpath)
            if not raw:
                continue
            chunks = self.splitter.split_text(raw)
            for i, chunk in enumerate(chunks):
                uid = f"{os.path.basename(fpath)}_chunk{i}"
                docs.append(chunk)
                ids.append(uid)
                metas.append({"source": fpath, "chunk": i})

        if docs:
            self.collection.upsert(documents=docs, ids=ids, metadatas=metas)
            print(f"[RAG] Ingested {len(docs)} chunks from {len(files)} file(s)")

    def _read_file(self, path: str) -> str:
        ext = path.lower().split(".")[-1]
        try:
            if ext in ("txt", "md"):
                with open(path, "r", encoding="utf-8") as f:
                    return f.read()
            elif ext == "pdf":
                import fitz
                doc  = fitz.open(path)
                text = "\n".join(page.get_text() for page in doc)
                doc.close()
                return text
        except Exception as e:
            print(f"[RAG] Could not read {path}: {e}")
        return ""

    def retrieve(self, query: str) -> str:
        if self.collection.count() == 0:
            return ""
        results = self.collection.query(
            query_texts=[query],
            n_results=min(TOP_K, self.collection.count()),
        )
        return "\n\n---\n\n".join(results["documents"][0])

    def clear(self):
        self.client.delete_collection("interview_docs")
        self.collection = self.client.get_or_create_collection(
            name="interview_docs",
            embedding_function=self.embed_fn,
        )


# ══════════════════════════════════════════════════════════════
# MODULE 2 — FINE-TUNING
# ══════════════════════════════════════════════════════════════
def run_training():
    import torch
    from datasets import load_dataset
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM,
        TrainingArguments, BitsAndBytesConfig,
    )
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
    from trl import SFTTrainer

    print("=" * 60)
    print("  LoRA Fine-Tuning: Mistral-7B-Instruct")
    print("=" * 60)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    print("\n[1/4] Loading tokenizer & base model (4-bit)...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    print("\n[2/4] Applying LoRA...")
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"\n[3/4] Loading dataset: {DATASET_ID}...")
    dataset = load_dataset(DATASET_ID, split="train")

    def format_sample(sample):
        question = sample.get("question", sample.get("Question", ""))
        answer   = sample.get("answer",   sample.get("Answer",   ""))
        return {
            "text": (
                f"<s>[INST] You are an expert interview coach. "
                f"Answer the following interview question clearly and concisely.\n\n"
                f"Question: {question} [/INST] {answer} </s>"
            )
        }

    dataset  = dataset.map(format_sample, remove_columns=dataset.column_names)
    split    = dataset.train_test_split(test_size=0.1, seed=42)
    train_ds = split["train"]
    eval_ds  = split["test"]
    print(f"  Train: {len(train_ds)} | Eval: {len(eval_ds)}")

    print("\n[4/4] Training...")
    training_args = TrainingArguments(
        output_dir=ADAPTER_PATH,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        tokenizer=tokenizer,
        packing=False,
    )

    trainer.train()
    trainer.model.save_pretrained(ADAPTER_PATH)
    tokenizer.save_pretrained(ADAPTER_PATH)
    print(f"\n✓ LoRA adapter saved → {ADAPTER_PATH}")
    print("  Now run:  streamlit run lora_interview_assistant.py")


# ══════════════════════════════════════════════════════════════
# MODULE 3 — INFERENCE ENGINE
# ══════════════════════════════════════════════════════════════
class InterviewAssistant:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import PeftModel

        print("[Model] Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        print("[Model] Loading base model (4-bit)...")
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb,
            device_map="auto",
        )

        print(f"[Model] Merging LoRA adapter from {ADAPTER_PATH}...")
        self.model = PeftModel.from_pretrained(base, ADAPTER_PATH)
        self.model.eval()

        print("[RAG] Initialising pipeline...")
        self.rag = RAGPipeline()
        print("[Model] Ready ✓")

    def _build_prompt(self, question: str, context: str) -> str:
        system = (
            "You are an expert interview coach. "
            "Answer the interview question based on the provided context when available. "
            "Be clear, structured, and concise. "
            "If the context is not relevant, rely on your training knowledge."
        )
        ctx_block = f"\n\nContext:\n{context}" if context.strip() else ""
        return f"<s>[INST] {system}{ctx_block}\n\nQuestion: {question} [/INST]"

    def ask(self, question: str):
        import torch
        context = self.rag.retrieve(question)
        prompt  = self._build_prompt(question, context)

        inputs  = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return answer, context


# ══════════════════════════════════════════════════════════════
# MODULE 4 — STREAMLIT UI
# ══════════════════════════════════════════════════════════════
def run_ui():
    import streamlit as st

    st.set_page_config(
        page_title="Interview Assistant",
        page_icon="🎯",
        layout="centered",
    )

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [data-testid="stAppViewContainer"] {
        background-color: #080b0f;
        color: #d4dce8;
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"]  { background: transparent; }
    [data-testid="stSidebar"] {
        background: #0c1018;
        border-right: 1px solid #1a2030;
    }

    /* Title */
    .title-block { margin-bottom: 2rem; }
    .title-block h1 {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.9rem;
        font-weight: 700;
        color: #e8f0ff;
        letter-spacing: -1px;
        margin: 0;
        line-height: 1.1;
    }
    .title-block .subtitle {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #3d5a8a;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-top: 0.4rem;
    }
    .accent-line {
        width: 48px; height: 2px;
        background: linear-gradient(90deg, #4a8fff, transparent);
        margin: 0.6rem 0 1.4rem;
    }

    /* Textarea */
    .stTextArea textarea {
        background: #0f1520 !important;
        color: #c8d8f0 !important;
        border: 1px solid #1e2d45 !important;
        border-radius: 6px !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.95rem !important;
        caret-color: #4a8fff;
    }
    .stTextArea textarea:focus {
        border-color: #2a4a80 !important;
        box-shadow: 0 0 0 2px rgba(74,143,255,0.08) !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #1e3a6e, #2a5aaa);
        color: #c8deff;
        border: 1px solid #2a4a80;
        border-radius: 6px;
        font-family: 'DM Sans', sans-serif;
        font-weight: 500;
        font-size: 0.9rem;
        padding: 0.55rem 1.4rem;
        transition: all 0.2s ease;
        width: 100%;
        letter-spacing: 0.2px;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2a4a8e, #3a6acc);
        border-color: #4a8fff;
        color: #e0eeff;
    }

    /* Answer box */
    .answer-box {
        background: #0c1520;
        border: 1px solid #1a2a40;
        border-left: 3px solid #4a8fff;
        border-radius: 8px;
        padding: 1.4rem 1.6rem;
        margin-top: 1rem;
        font-size: 0.93rem;
        line-height: 1.75;
        color: #c4d4ec;
        white-space: pre-wrap;
        font-family: 'DM Sans', sans-serif;
    }

    /* Badges */
    .badge-rag {
        display: inline-flex; align-items: center; gap: 6px;
        background: #0a1e12;
        color: #4ab86a;
        border: 1px solid #1a4a28;
        border-radius: 4px;
        font-size: 0.72rem;
        padding: 3px 10px;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.5px;
        margin-bottom: 0.6rem;
    }
    .badge-base {
        display: inline-flex; align-items: center; gap: 6px;
        background: #101520;
        color: #556070;
        border: 1px solid #1e2a38;
        border-radius: 4px;
        font-size: 0.72rem;
        padding: 3px 10px;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.5px;
        margin-bottom: 0.6rem;
    }

    /* History */
    .history-wrap { margin-top: 0.4rem; }
    .history-item {
        background: #0c1018;
        border: 1px solid #151e2a;
        border-radius: 6px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.5rem;
    }
    .history-q {
        color: #3d5a8a;
        font-size: 0.75rem;
        font-family: 'JetBrains Mono', monospace;
        margin-bottom: 0.35rem;
        letter-spacing: 0.3px;
    }
    .history-a { color: #7a90b0; font-size: 0.87rem; line-height: 1.5; }

    /* Sidebar meta */
    .meta-row {
        display: flex; justify-content: space-between; align-items: center;
        padding: 0.4rem 0;
        border-bottom: 1px solid #141e2c;
        font-size: 0.8rem;
    }
    .meta-key   { color: #3d5a8a; font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; }
    .meta-value { color: #8aaccc; font-size: 0.78rem; }

    .divider { border: none; border-top: 1px solid #141e2c; margin: 1.4rem 0; }

    /* Hide streamlit branding */
    #MainMenu, footer { visibility: hidden; }
    </style>
    """, unsafe_allow_html=True)

    # ── Sidebar ────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("""
        <div style="margin-bottom:1.2rem">
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;
                        color:#3d5a8a;letter-spacing:2px;text-transform:uppercase;
                        margin-bottom:0.8rem">System</div>
            <div class="meta-row"><span class="meta-key">BASE</span>
                <span class="meta-value">Mistral-7B-Instruct v0.2</span></div>
            <div class="meta-row"><span class="meta-key">ADAPTER</span>
                <span class="meta-value">LoRA r=16 α=32</span></div>
            <div class="meta-row"><span class="meta-key">QUANT</span>
                <span class="meta-value">QLoRA 4-bit NF4</span></div>
            <div class="meta-row"><span class="meta-key">RAG</span>
                <span class="meta-value">ChromaDB + MiniLM-L6</span></div>
            <div class="meta-row"><span class="meta-key">CHUNK</span>
                <span class="meta-value">512 tokens / 64 overlap</span></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(
            '<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.7rem;'
            'color:#3d5a8a;letter-spacing:2px;text-transform:uppercase;'
            'margin-bottom:0.6rem">Reference Docs</div>',
            unsafe_allow_html=True
        )
        uploaded = st.file_uploader(
            "Upload docs",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded:
            assistant = _load_assistant()
            with tempfile.TemporaryDirectory() as tmp:
                for f in uploaded:
                    fpath = os.path.join(tmp, f.name)
                    with open(fpath, "wb") as out:
                        out.write(f.read())
                assistant.rag.ingest(tmp)
            st.success(f"Indexed {len(uploaded)} doc(s)")

        st.markdown("---")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Clear docs"):
                _load_assistant().rag.clear()
                st.success("Cleared")
        with col_b:
            if st.button("Clear chat"):
                st.session_state.history = []
                st.rerun()

    # ── Main ───────────────────────────────────────────────────
    st.markdown("""
    <div class="title-block">
        <h1>🎯 Interview<br>Assistant</h1>
        <div class="accent-line"></div>
        <div class="subtitle">Mistral-7B · LoRA · RAG-grounded · Local GPU</div>
    </div>
    """, unsafe_allow_html=True)

    question = st.text_area(
        "question",
        placeholder=(
            "How do you handle conflict in a team?\n"
            "Walk me through your system design approach.\n"
            "Tell me about a challenging project you built."
        ),
        height=110,
        label_visibility="collapsed",
    )

    col1, col2 = st.columns([4, 1])
    with col1:
        ask_btn = st.button("Generate Answer →", use_container_width=True)
    with col2:
        st.button("↺", use_container_width=True)

    if "history" not in st.session_state:
        st.session_state.history = []

    if ask_btn and question.strip():
        if not os.path.isdir(ADAPTER_PATH):
            st.error(
                f"LoRA adapter not found at `{ADAPTER_PATH}`.\n\n"
                "Run training first:\n```\npython lora_interview_assistant.py --train\n```"
            )
        else:
            assistant = _load_assistant()
            with st.spinner("Generating…"):
                answer, context = assistant.ask(question)

            if context.strip():
                st.markdown('<div class="badge-rag">● RAG context applied</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="badge-base">○ model knowledge only</div>', unsafe_allow_html=True)

            st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)
            st.session_state.history.insert(0, {"q": question, "a": answer})

    if st.session_state.history:
        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.7rem;'
            'color:#3d5a8a;letter-spacing:2px;text-transform:uppercase;'
            'margin-bottom:0.8rem">History</div>',
            unsafe_allow_html=True
        )
        for item in st.session_state.history[:10]:
            preview = item["a"][:300] + ("…" if len(item["a"]) > 300 else "")
            st.markdown(
                f'<div class="history-item">'
                f'<div class="history-q">Q › {item["q"]}</div>'
                f'<div class="history-a">{preview}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


@st.cache_resource(show_spinner="Loading Mistral-7B + LoRA…")
def _load_assistant():
    return InterviewAssistant()


# ══════════════════════════════════════════════════════════════
# ENTRYPOINT
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Run LoRA fine-tuning")
    args, _ = parser.parse_known_args()

    if args.train:
        run_training()
    else:
        # When Streamlit runs this file it doesn't pass --train,
        # so we go straight to the UI.
        run_ui()
