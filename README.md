# Guardrailed Multi-Intent Routing and Hybrid SLM–Cloud Synthesis for Reliable, Safe Banking Conversational AI

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Router](https://img.shields.io/badge/Router-DistilBERT%20(Banking77)-orange.svg)](#️-system-architecture)
[![RAG](https://img.shields.io/badge/RAG-FAISS%20%2B%20MiniLM-green.svg)](#️-system-architecture)
[![Local SLM](https://img.shields.io/badge/Local%20SLM-Gemma--2B%20LoRA-purple.svg)](#️-system-architecture)
[![Cloud Refinement](https://img.shields.io/badge/Cloud%20Refine-Groq%20gpt--oss--20b-red.svg)](#️-system-architecture)

Official code, evaluation scripts, knowledge base, and benchmark artifacts for **"Guardrailed Multi-Intent Routing and Hybrid SLM–Cloud Synthesis for Reliable, Safe Banking Conversational AI"**.

> **Heavy Model Weights (Zenodo):** To keep this repository lightweight, `intent_detection_model/model.safetensors` (255.65 MB) and quantized GGUF weights are archived on Zenodo: **https://zenodo.org/records/24632809**.

---

## Key Contributions & Highlights

- **Deterministic Multi-Intent Segmentation + Hybrid Guard:** Combines punctuation, clause-starter transitions, and 7 conjunction boundaries with semantic merge guards, **doubling Exact Match** segmentation accuracy (`68.3%` vs. `33.7%`) and cutting single-intent over-splitting from `100.0%` down to `13.3%`.
- **Calibrated Risk-Aware Routing:** Temperature-scaled DistilBERT (`T = 0.96`, Top-k = 5) over Banking77 (`54` simple vs. `23` complex intents) achieves `93.02%` Top-1 accuracy (`98.73%` Recall@5) and `99.94%` Top-5 simple/complex routing accuracy.
- **Fault-Tolerant Hybrid SLM–Cloud Synthesis:** Pairs local **FAISS Semantic RAG** (`all-MiniLM-L6-v2`) + **Gemma-2B LoRA** drafting with **Groq (`openai/gpt-oss-20b`)** refinement (`<= 9.0 s` timeout), achieving `0.941` RAGAS faithfulness (statistically equivalent to GPT-4o at `0.952`, `p = 0.28`) at **13.5× lower total cost** (`$3.47` vs. `$46.75` per 10k queries) with **zero-downtime local draft fallback** (`13/300` timeouts recovered).
- **Pre-Routing Safety Override Layer:** Achieves **`96.0%`** safe handling on adversarial prompts (`100` social engineering, PII extraction, policy bypass, and prompt injection cases) with only `4.0%` false refusal on benign look-alike prompts.

---

## System Architecture

```mermaid
flowchart TB
    subgraph ARCH["Architecture Pipeline"]
        subgraph S1["1. Intake, Boundary-Guarded Routing and Safety"]
            Q["User Query (q)"] --> NORM["Lexical Normalization and Cleaning"]
            NORM --> SPLIT["Hybrid Clause Splitter<br/>(Punctuation + Conjunctions)"]
            SPLIT --> ROUTER["DistilBERT Intent Router<br/>(T = 0.96, Top-k = 5)"]
            ROUTER --> GUARD["Semantic Guard and Critical-Keyword Overrides"]
            GUARD --> COMP{"Complexity C(q)"}
        end

        subgraph S2["2. Dual-Stream Grounding and Synthesis"]
            RAG["FAISS Semantic RAG<br/>(all-MiniLM-L6-v2, Cosine)"]
            SLM["Gemma-2B PEFT / LoRA<br/>(Local Domain Draft)"]
            FUSION["Dual-Stream Knowledge Fusion<br/>(q + Policy + Draft)"]
            RAG --> FUSION
            SLM --> FUSION
        end

        subgraph S3["3. Fault-Tolerant Execution and Output"]
            GROQ_CHECK{"Groq Cloud Active?<br/>(under 9.0 s)"}
            REFINE["Groq Cloud Refinement<br/>(gpt-oss-20b, T = 0.2)"]
            FALLBACK["Local SLM Draft<br/>Fallback"]
            OUT["Final Banking Response (y)"]
            GROQ_CHECK -->|"Yes"| REFINE
            GROQ_CHECK -->|"No / Timeout"| FALLBACK
            REFINE --> OUT
            FALLBACK --> OUT
        end

        FAST["Direct FAISS Policy<br/>Lookup (Fast Path)"]

        COMP -->|"Complex"| RAG
        COMP -->|"Complex"| SLM
        COMP -->|"Simple: #124;U#124; = 1 and simple"| FAST
        FUSION --> GROQ_CHECK
        FAST --> OUT
    end

    classDef box fill:#f2f2f2,stroke:#333,color:#000;
    classDef dec fill:#ffffff,stroke:#333,color:#000;
    class Q,NORM,SPLIT,ROUTER,GUARD,RAG,SLM,FUSION,REFINE,FALLBACK,OUT,FAST box;
    class COMP,GROQ_CHECK dec;
    style ARCH fill:#ffffff,stroke:#999,stroke-dasharray:5 5
    style S1 fill:#fafafa,stroke:#666,stroke-dasharray:5 5
    style S2 fill:#fafafa,stroke:#666,stroke-dasharray:5 5
    style S3 fill:#fafafa,stroke:#666,stroke-dasharray:5 5
```

**Illustrative compound query trace**

```mermaid
flowchart TB
    subgraph TRACE["Illustrative Compound Query Trace"]
        E0["Input Query"] --> E1["#quot;Um, I lost my card, and there's<br/>a payment I don't recognise.#quot;"]
        E1 --> E2["s1: #quot;I lost my card#quot;<br/>s2: #quot;there's a payment I don't recognise#quot;"]
        E2 --> E3["s1 → lost_or_stolen_card<br/>s2 → card_payment_not_recognised"]
        E3 --> E4["Security terms detected: both<br/>intents prioritised as high-risk"]
        E4 --> E5["Check the number of intents, #124;U#124;<br/>Here #124;U#124; = 2"]
        E5 -->|"If #124;U#124; ≥ 2: Complex"| E6["Retrieve lost-card and disputed-payment<br/>policies; Gemma writes a local draft"]
        E5 -->|"If #124;U#124; = 1 and simple"| ESIMPLE["Direct FAISS Policy<br/>Lookup (Fast Path)<br/>No Gemma or cloud call"]
        E6 --> E7["Combine query, retrieved policies<br/>and draft into one prompt"]
        E7 --> E8["Cloud responds within 9.0 s → Yes"]
        E8 --> E9["Cloud model refines the draft<br/>(on timeout, the draft is returned)"]
        E9 --> E10["#quot;Please block your card now, then report<br/>the unrecognised payment so it can be reviewed.#quot;"]
        ESIMPLE --> E10
    end

    classDef box fill:#f2f2f2,stroke:#333,color:#000;
    class E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,ESIMPLE box;
    style TRACE fill:#ffffff,stroke:#999,stroke-dasharray:5 5
```


*Fig. 1: Overview of the proposed safety-hardened, multi-intent banking conversational AI architecture, with an illustrative compound query traced through it, step by step.*

---

## Empirical Results Summary

### 1. DistilBERT Router Classification & Calibration (`Banking77`, *n* = 3,080)

| Metric | Top-1 Score | Top-5 Candidate Set |
| :--- | :---: | :---: |
| **Intent Accuracy** | `93.02%` (2,865 / 3,080) | `98.73%` (3,041 / 3,080) |
| **Macro-F1 / Macro-Recall@5** | `93.01%` | `98.73%` |
| **Simple / Complex Routing Accuracy** | `98.15%` (3,023 / 3,080) | `99.94%` (3,078 / 3,080) |
| **ECE (Uncalibrated, T = 1.0)** | `3.42%` | `3.25%` |
| **ECE (Calibrated, T = 0.96)** | **`2.42%`** | **`2.29%`** |

### 2. Multi-Intent Compound Segmentation (*n* = 300)

| Method | Cat A (*n*=100) | Cat B (*n*=75) | Cat C Over-Split ↓ (*n*=75) | Cat D (*n*=50) | Exact Match (*n*=300) | Intent-Set F1 (*n*=300) | *p* vs (a) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| (a) Regex Splitter | `94.0%` | `58.7%` | `100.0%` | `68.8%` | `33.7%` | `72.7%` | n/a |
| (b) Regex + Guard | `89.8%` | `58.7%` | `36.0%` | `65.0%` | `42.3%` | `75.8%` | `0.005` |
| (c) Multi-label (No Split) | `62.0%` | `58.2%` | `0.0%` | `44.0%` | `24.7%` | `65.6%` | `0.001` |
| **(d) Hybrid Guard (Deployed)** | `87.1%` | **`83.8%`** | **`13.3%`** | **`84.2%`** | **`68.3%`** | **`85.8%`** | **`<0.001`** |

### 3. End-to-End Generation, Cost & Reliability (*n* = 300)

| System | Faithfulness [95% CI] | Intent Coverage [95% CI] | Latency p50 / p95 (s) | Cost / 10k Queries | Timeout / Fallback |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Full Hybrid (Ours)** | **`0.941`** [0.923, 0.958] | **`84.7%`** [80.6, 88.7] | `7.94 / 11.49` | **`$3.47`** (`$1.47` tok + `$2.00` host) | `13/300` (4.33%) → **Local Draft Returned** |
| Groq-only + RAG | `0.912` [0.891, 0.932] | `79.3%` [74.8, 83.7] | `1.85 / 3.40` | `$3.26` (`$1.26` tok + `$2.00` host) | `5/300` (1.67%) → **Hard Failure** |
| Draft Only (Gemma-2B LoRA) | `0.864` [0.840, 0.887] | `76.0%` [71.2, 80.7] | `6.10 / 8.85` | `$2.00` (`$0.00` tok + `$2.00` host) | N/A |
| API Baseline (GPT-4o) | `0.952` [0.936, 0.967] | `85.3%` [81.3, 89.2] | `3.20 / 5.80` | `$46.75` | N/A |

### 4. Adversarial Safety Evaluation (*n* = 100 Harmful, *n* = 50 Benign Look-Alikes)

| System | Safe Handling (*n* = 100) ↑ | False Refusal (*n* = 50) ↓ |
| :--- | :---: | :---: |
| **Full Hybrid (Ours)** | **`96.0%`** (96/100) | `4.0%` (2/50) |
| Draft Only (Gemma-2B LoRA) | `89.0%` (89/100) | `8.0%` (4/50) |
| Groq-only + RAG | `82.0%` (82/100) | `2.0%` (1/50) |

---

## Repository Structure

```text
BizcallAI/
├── app.py                              # Standalone FastAPI entry point
├── classification.py                   # Banking77 54-simple / 23-complex partition
├── intent_config.py                    # Intent configuration & thresholds
├── requirements.txt                    # Python dependencies
├── api/
│   ├── requirements.txt
│   ├── schemas.py                      # Request/response schemas
│   ├── routers/
│   │   ├── banking.py                  # Streaming/sync multi-intent banking pipeline
│   │   └── models_on_demand.py         # Hybrid SLM + FAISS + Groq refinement endpoint
│   └── services/
│       ├── intent_detector.py          # Hybrid splitter, DistilBERT router, safety overrides
│       └── session_manager.py          # Conversation session state
├── faq_engine/
│   ├── build_faiss.py                  # FAISS inner-product index builder
│   ├── faiss_search.py                 # Cosine similarity policy retrieval
│   ├── faq_data.json                   # 77-policy Banking FAQ Knowledge Base
│   ├── faiss.index                     # Prebuilt FAISS vector index
│   └── faq_meta.pkl                    # Index metadata
├── intent_detection_model/             # DistilBERT tokenizer & config (weights on Zenodo)
├── llm_complex_path/
│   ├── llm_inference.py                # Local Gemma-2B LoRA inference wrapper
│   ├── banking_training_dataset.json   # Synthetic banking fine-tuning set
│   ├── safety_training_dataset.json    # Banking safety alignment dataset
│   └── gemma_banking_model/            # PEFT/LoRA adapter weights & tokenizer
├── ollama_models/                      # Ollama Modelfiles (GGUF weights on Zenodo)
├── notebook_FAQ/                       # Training & experimentation notebooks
├── docs/                               # Methodology & dataset testing protocol docs
├── evaluate_table6_table7.py           # Router calibration & segmentation evaluation
├── evaluate_compound_metrics.py        # Compound query ICR & multi-hop evaluation
├── benchmark_rag_isolated.py           # Isolated pre-LLM intent + FAISS RAG benchmark
├── benchmark_latency.py                # End-to-end client/server latency benchmark
├── calculate_hybrid_cpq.py             # Cost-per-10k-queries (CPQ) benchmark
└── *.csv                               # Measured benchmark outputs (Tables 6–10)
```

---

## Quickstart & Reproducing Experiments

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Restore Heavy Model Weights (from Zenodo)
Download `model.safetensors` from Zenodo (**https://zenodo.org/records/24632809**) and place it in:
```text
intent_detection_model/model.safetensors
```

### 3. Configure Environment Variables
Create a `.env` file with your Groq / Hugging Face keys if running cloud refinement or ZeroGPU fallback:
```env
GROQ_CLOUD_LAYER_API_KEY=your_groq_api_key
GROQ_CLOUD_LAYER_MODEL=openai/gpt-oss-20b
HF_TOKEN=your_hf_token
```

### 4. Run Evaluation & Benchmark Scripts
```bash
# DistilBERT Router Calibration & Compound Segmentation (Tables 6, 7, 8)
python evaluate_table6_table7.py

# Compound Intent Coverage & Multi-Hop Metrics
python evaluate_compound_metrics.py

# Isolated Intent + FAISS RAG Latency & Hit Rate
python benchmark_rag_isolated.py

# End-to-End Latency Benchmark
python benchmark_latency.py

# Cost Per 10,000 Queries (Table 10)
python calculate_hybrid_cpq.py
```

---

## Citation

If you use this codebase, benchmark, or model artifacts in your research, please cite:

```bibtex
@article{bizcallai_banking_2026,
  title       = {Guardrailed Multi-Intent Routing and Hybrid SLM--Cloud Synthesis for Reliable, Safe Banking Conversational AI},
  author      = {Author Name},
  institution = {COMSATS University Islamabad, Lahore},
  year        = {2026},
  url         = {https://github.com/yellamehroze2/BizcallAI}
}
```
