# 4. System Architecture (Methodology)

Modern enterprise environments demand conversational agents capable of navigating high-stakes informational inquiries—such as banking transactions and account security—alongside outbound persuasive communications such as enterprise sales pitches. Single-monolithic Large Language Model (LLM) architectures frequently exhibit prohibitive operational inference costs, unbounded response latencies, and susceptibility to catastrophic domain interference and factual hallucinations. To overcome these limitations, this paper introduces a hybrid, multi-intent conversational artificial intelligence (AI) architecture designed for high-throughput enterprise deployment across banking and sales domains. The system couples a low-latency edge intent classification router with a dual-pipeline specialized Small Language Model (SLM) generation subsystem, augmented by a selective cloud refinement and verification layer.

```
                                      +-------------------------+
                                      |    Incoming Customer    |
                                      |       Query (q)         |
                                      +------------+------------+
                                                   |
                                                   v
                                      +-------------------------+
                                      |  Lexical Preprocessing  |
                                      |   & Filler Filtering    |
                                      +------------+------------+
                                                   |
                                                   v
                                      +-------------------------+
                                      |   Multi-Intent Parser   |
                                      |   (Regex Conjunctions)  |
                                      +------------+------------+
                                                   |
                                  +----------------+----------------+
                                  | Sub-segment s_1  ...  Sub-segment s_m
                                  v                                 v
                     +--------------------------+     +--------------------------+
                     | DistilBERT Intent Router | ... | DistilBERT Intent Router |
                     |   (77 Banking Classes)   |     |   (77 Banking Classes)   |
                     +------------+-------------+     +------------+-------------+
                                  |                                 |
                                  +----------------+----------------+
                                                   | Logits & Softmax (T=1.0)
                                                   v
                                      +-------------------------+
                                      | Rule-Based Guardrails   |
                                      | Overrides, Hints, Rules |
                                      +------------+------------+
                                                   |
                                                   v
                                      +-------------------------+
                                      | Complexity Classifier   |
                                      | (SIMPLE vs. COMPLEX)    |
                                      +------------+------------+
                                                   |
                        +--------------------------+--------------------------+
                        |                                                     |
             [Domain: Banking]                                     [Domain: Sales]
                        |                                                     |
                        v                                                     v
          +---------------------------+                         +---------------------------+
          |       PIPELINE A          |                         |       PIPELINE B          |
          | (Banking & Finance RAG)   |                         |  (Outbound Sales SLM)     |
          +-------------+-------------+                         +-------------+-------------+
          |             |                                                     |
          v             v                                                     v
   +------------+ +-------------+                               +---------------------------+
   | FAISS RAG  | | Gemma-2B    |                               | Gemma-2B Q4_K_M GGUF      |
   | Vector DB  | | LoRA SLM    |                               | 4-Paragraph Parallel      |
   | (MiniLM)   | | (ZeroGPU)   |                               | ThreadPoolExecutor Engine |
   +-----+------+ +------+------+                               +-------------+-------------+
         |               |                                                    |
         +-------+-------+                                                    |
                 |                                                            |
                 v                                                            v
          +---------------+                                            +---------------+
          | Ground Truth  |                                            | Structured    |
          | Context Fusion|                                            | Pitch Draft   |
          +-------+-------+                                            +-------+-------+
                  |                                                            |
                  +----------------------------+-------------------------------+
                                               |
                                               v
                                +-----------------------------+
                                |  Hybrid Cloud Refinement    |
                                |  Layer (Groq: gpt-oss-20b)  |
                                |  [9.0s Non-blocking Fallback|
                                +--------------+--------------+
                                               |
                                               v
                                +-----------------------------+
                                |    Aggregated Enterprise    |
                                |        Response (y)         |
                                +-----------------------------+
```

**Fig. 1.** End-to-end operational architecture of the hybrid conversational AI platform. An incoming query undergoes lexical normalisation and conjunction segmentation before being routed by a DistilBERT sequence classifier. Queries are categorised into complexity tiers that govern dispatch between Pipeline A (retrieval-augmented financial reasoning) and Pipeline B (parallelised persuasive sales synthesis), concluding with cloud-based zero-hallucination verification.

```mermaid
flowchart TD
    UserQuery([User Query q]) --> Preprocess[Lexical Normalisation & Filler Cleaning]
    Preprocess --> RegexSplit[Conjunction Segmentation: but, however, also, and, then, additionally, plus]
    RegexSplit --> Router[DistilBERT Intent Classifier: 77 Classes]
    Router --> Softmax[Temperature-Scaled Softmax T=1.0]
    Softmax --> Guardrails[Keyword Overrides, Soft Hints & Suppression Rules]
    Guardrails --> Complexity{Complexity Decision Logic}
    
    Complexity -->|Domain: Banking| PipeA[Pipeline A: Banking & Finance]
    Complexity -->|Domain: Sales| PipeB[Pipeline B: Persuasive Sales]

    subgraph Pipeline_A [Pipeline A: Banking Architecture]
        PipeA --> FAISS[FAISS Inner-Product Search: all-MiniLM-L6-v2, Cosine Sim >= 0.55]
        PipeA --> BankingSLM[Gemma-2B PEFT/LoRA Adapter: ZeroGPU Cloud Execution]
        FAISS --> Fusion[Dual-Stream Knowledge Fusion]
        BankingSLM --> Fusion
    end

    subgraph Pipeline_B [Pipeline B: Sales Architecture]
        PipeB --> ThreadPool[ThreadPoolExecutor: 4 Parallel Workers]
        ThreadPool --> P1[Paragraph 1: Market Context Seed]
        ThreadPool --> P2[Paragraph 2: Operational Friction Seed]
        ThreadPool --> P3[Paragraph 3: Technical Inefficiency Seed]
        ThreadPool --> P4[Paragraph 4: Quantitative ROI & Pilot Seed]
        P1 --> GGUF[Gemma-2B Q4_K_M GGUF Engine]
        P2 --> GGUF
        P3 --> GGUF
        P4 --> GGUF
        GGUF --> Stitch[Stitch & Assertive CTA Append]
    end

    Fusion --> CloudCheck{Groq Cloud Layer Active?}
    Stitch --> CloudCheck

    CloudCheck -->|Yes: Timeout <= 9.0s| GroqCloud[Groq Cloud Refinement: openai/gpt-oss-20b]
    CloudCheck -->|No / Timeout / Network Fault| LocalFallback[Non-Blocking Fallback to Local/SLM Draft]
    
    GroqCloud --> FinalOutput([Final Enterprise Response y])
    LocalFallback --> FinalOutput
```

The subsequent sections detail each architectural tier. Section 4.2 presents the intent classification, compound query segmentation, and routing logic. Section 4.3 describes the dual-pipeline execution infrastructure, contrasting retrieval-augmented banking generation against parallelised sales synthesis. Section 4.4 details the hybrid compute allocation, fault-tolerance mechanisms, and formal cost-per-query formulation. Finally, Section 4.5 outlines implementation specifications and hardware configurations.

---

## 4.1 System Overview

The system processes incoming queries via a decoupled, multi-stage pipeline designed to minimise computational overhead while strictly enforcing factual consistency in critical domains. When an enterprise customer submits a natural-language query $q$, the query enters the core API runtime. Lexical preprocessing strips extraneous disfluencies and token-level noise. Because natural-language utterances frequently bundle disparate objectives within a single turn, a rule-based segmentation parser partitions compound queries into ordered sub-segments based on coordinating conjunctions and discourse markers.

Each segment is evaluated by an intent classification model based on DistilBERT [CITE: Sanh et al., 2019], which maps lexical features to a 77-class intent distribution derived from the Banking77 benchmark. Raw model logits undergo temperature scaling followed by a deterministic safety layer comprising critical keyword overrides, soft probability hints, and semantic suppression masks. The resulting intent profile determines query complexity. Simple single-intent transactions are processed through high-precision cached retrieval, whereas complex or compound queries trigger domain-specific generative SLMs.

For banking inquiries, **Pipeline A** executes dual-stream knowledge fusion: semantic vector retrieval over an authoritative policy repository using Facebook AI Similarity Search (FAISS) [CITE: Johnson et al., 2019] runs in parallel with generative inference via a domain-adapted Gemma-2B model [CITE: Gemma Team, Google, 2024] fine-tuned via Low-Rank Adaptation (LoRA) [CITE: Hu et al., 2021]. For outbound persuasive communications, **Pipeline B** activates a 4-bit quantized Gemma-2B model in GGUF format executed across four parallel threads, constructing a four-paragraph structured pitch that terminates in an assertive call-to-action (CTA). Finally, complex outputs are mediated by a cloud-hosted Groq refinement layer running an open-weight foundation model (`openai/gpt-oss-20b`) to polish syntax and enforce zero-hallucination constraints against retrieved ground truth before returning response $y$.

---

## 4.2 Intent Classification and Query Routing

### 4.2.1 DistilBERT Intent Router Architecture
Intent classification acts as the computational gatekeeper of the platform. A monolithic LLM deployed for raw intent recognition introduces unnecessary latency (typically 800–2,000 ms) and prohibitive per-token expenditure. Consequently, an encoder-only DistilBERT architecture (`DistilBertForSequenceClassification`) was implemented. DistilBERT compresses the full BERT-base model by 40% while retaining 97% of language comprehension capabilities, operating with 6 Transformer layers, 12 attention heads, a hidden dimensionality of 768, and an intermediate feed-forward size of 3,072. The sequence classification head incorporates a dropout probability of 0.2 leading into a linear projection over 77 target classes.

The label topology encompasses the complete 77 intent categories of the Banking77 corpus [CITE: Casanueva et al., 2020], spanning debit card activation, international wire transfers, security breaches, and fee disputes. Tokenization relies on a Byte-Pair Encoding (BPE) vocabulary of 30,522 tokens. At inference time, inputs are padded or truncated to a fixed maximum sequence length $L_{\text{max}} = 128$ tokens. Gradients are disabled ($\text{torch.no\_grad()}$), and model weights remain pinned in host system memory via a thread-safe LRU cache (`@lru_cache(maxsize=1)`), allowing single-digit millisecond inference on standard CPU hardware without GPU acceleration.

### 4.2.2 Multi-Intent Parsing and Segmentation
Human conversational dialogue routinely conjoins distinct semantic intents into single sentences (e.g., *"My card was compromised and I want to know the fee for an international transfer"*). Processing such inputs as an atomic token sequence typically causes encoder self-attention to bias toward the dominant lexical clause, suppressing secondary intents. 

To resolve this issue without inducing model-based parsing latency, the system employs a deterministic boundary parser based on regular expressions that splits utterances along coordinating and subordinating conjunction boundaries:

$$\mathcal{B} = \{\text{'but'}, \text{'however'}, \text{'also'}, \text{'and'}, \text{'then'}, \text{'additionally'}, \text{'plus'}\}$$

Given an input string $q$, the parser extracts an ordered set of sub-queries $S = \{s_1, s_2, \dots, s_m\}$. Each sub-segment $s_k$ is independently processed through the DistilBERT encoder to extract the unnormalised logit vector $\mathbf{z}_k \in \mathbb{R}^{77}$. Probability distribution $\mathbf{p}_k$ is computed using temperature scaling:

$$p_{k, i} = \frac{\exp(z_{k, i} / T)}{\sum_{j=1}^{77} \exp(z_{k, j} / T)}$$

where the operational temperature is configured to $T = 1.0$. Candidates satisfying $p_{k, i} \ge \tau_{\text{conf}}$ (with threshold $\tau_{\text{conf}} = 0.05$) are preserved, whereas low-probability noise is discarded. 

To safeguard critical security workflows, candidate intents pass through a deterministic post-processing rules engine:
1. **Critical Keyword Overrides:** If high-risk terms (e.g., `"stolen"`, `"compromised"`, `"fraud"`, `"unauthorized"`) are detected in $s_k$, the corresponding security intent (e.g., `lost_or_stolen_card`) is injected with $p = 1.0$ and assigned maximum severity priority ($\rho = 10$).
2. **Soft Keyword Hints:** Domain indicators boost weak model confidences to predefined safety floors if specified lexemes appear.
3. **Suppression Rules:** Negative contextual cues suppress misleading classes (e.g., suppressing `card_arrival` if context explicitly indicates `card_swallowed`).

Candidate intents are subsequently ranked by architectural priority score $\rho_i \in [1, 10]$ and truncated to the top-3 candidates per segment.

### 4.2.3 Complexity Decision Logic (SIMPLE vs. COMPLEX)
Query dispatching is governed by a strict partition between 54 simple transactional intents ($\mathcal{I}_{\text{simple}}$) and 23 complex reasoning intents ($\mathcal{I}_{\text{complex}}$) defined in `classification.py`. Simple intents represent static, procedural inquiries where ground truth is invariant (e.g., `activate_my_card`, `exchange_rate`, `change_pin`). Complex intents encompass disputed transactions, security failures, and irreversible operational actions (e.g., `compromised_card`, `card_swallowed`, `direct_debit_payment_not_recognised`, `verify_source_of_funds`).

Let $U = \text{Unique}(\bigcup_{k=1}^m \{i_{k, 1}\})$ denote the set of primary intents identified across all segmented clauses. The system assigns complexity class $C(q) \in \{\text{simple}, \text{complex}\}$ according to the following decision rule:

$$C(q) = \begin{cases} \text{complex}, & \text{if } |U| \ge 2 \\ \text{simple}, & \text{if } |U| = 1 \text{ and } U \subseteq \mathcal{I}_{\text{simple}} \\ \text{complex}, & \text{if } |U| = 1 \text{ and } U \subseteq \mathcal{I}_{\text{complex}} \\ \text{complex}, & \text{if } |U| = 0 \end{cases}$$

An utterance containing multiple intents is universally classified as $\text{complex}$ regardless of individual constituent categories, ensuring that compound queries are escalated to multi-intent generative synthesis rather than truncated by a single FAQ lookup.

---

### Algorithm 1: Intent Parsing and Complexity Routing
```
Input: Raw query string q, Confidence threshold tau_conf = 0.05, Temperature T = 1.0
Output: Segment classifications R = {(s_k, I_k)}, Global complexity C in {simple, complex}

1:  q_clean <- PreprocessText(q)                       // Strip filler words: 'um', 'uh', etc.
2:  Segments S <- RegexSplit(q_clean, delimiter_set B)  // Split on conjunctions
3:  Initialize detected_intents <- []
4:  Initialize R <- []
5:  for each segment s_k in S do:
6:      inputs <- Tokenize(s_k, max_length=128, padding=True)
7:      logits <- DistilBERT_Forward(inputs)           // Inference under torch.no_grad()
8:      probs <- Softmax(logits / T)
9:      top_candidates <- Filter(probs, threshold=tau_conf, top_k=5)
10:     guarded_candidates <- ApplyOverridesAndHints(s_k, top_candidates)
11:     I_k <- PrioritizeAndFormat(guarded_candidates, top_n=3)
12:     Append (s_k, I_k) to R
13:     Append [intent.name for intent in I_k] to detected_intents
14: end for
15: unique_intents <- Unique(detected_intents)
16: if |unique_intents| >= 2 then
17:     C <- "complex"
18: else if |unique_intents| == 1 and unique_intents[0] in SIMPLE_INTENTS then
19:     C <- "simple"
20: else
21:     C <- "complex"                                 // 0 intents or intent in COMPLEX_INTENTS
22: end if
23: return R, C
```

### 4.2.4 Fallback Behavior
When lexical input falls outside known distribution parameters or yields zero intents above $\tau_{\text{conf}} = 0.05$, the system triggers a defensive fallback routing mechanism. Rather than raising unhandled exceptions or returning empty predictions, the router sets primary intent to `"general_inquiry"` with a default confidence floor of $0.85$ and defaults to $C(q) = \text{complex}$. This forces the query into generative evaluation where contextual reasoning can extract user intent.

---

## 4.3 Dual-Pipeline Execution

A central design choice of this architecture is the complete operational decoupling of domain execution into two specialized pipelines: **Pipeline A (Banking)** and **Pipeline B (Sales)**. In empirical deployments, unifying high-compliance factual banking reasoning and outbound persuasive sales copywriting within a single model parameter space leads to detrimental cross-task contamination: sales generation risks adopting excessively sterile and guarded legal disclaimers, while banking support risks hallucinating unverified promotional promises or inaccurate financial timelines. Decoupled pipelines allow distinct parameterizations, inference runtimes, and guardrails tailored to each operational objective.

### 4.3.1 Pipeline A: Banking (Retrieval-Augmented Generation)

#### Knowledge Base Construction and Chunking
The banking verification layer is anchored by a curated knowledge base comprising 77 structured policy records stored in `faq_data.json`. Each entry corresponds directly to a Banking77 intent category and encapsulates an authoritative policy answer, multiple synthetic and real-world semantic question variations, explicit security designations (e.g., requirement of Personally Identifiable Information [PII] or two-factor biometric authentication), and an administrative priority rank. Because policies are pre-segmented by discrete procedural functions, documents are indexed as discrete, self-contained semantic units, circumventing arbitrary fixed-token text chunking that can sever procedural dependencies.

#### FAISS Vector Retrieval Infrastructure
Semantic retrieval is executed using `sentence-transformers/all-MiniLM-L6-v2` [CITE: Reimers and Gurevych, 2019], which maps queries into a dense 384-dimensional vector space $\mathbb{R}^{384}$. The vector store employs a FAISS `IndexFlatIP` (Inner Product) index. Prior to addition and query execution, all document embeddings $\mathbf{d}_i$ and query vectors $\mathbf{v}_q$ are $L_2$-normalized:

$$\hat{\mathbf{v}}_q = \frac{\mathbf{v}_q}{\|\mathbf{v}_q\|_2}, \quad \hat{\mathbf{d}}_i = \frac{\mathbf{d}_i}{\|\mathbf{d}_i\|_2}$$

Under unit normalization, the inner product computation reduces strictly to cosine similarity:

$$\text{Sim}(\mathbf{v}_q, \mathbf{d}_i) = \langle \hat{\mathbf{v}}_q, \hat{\mathbf{d}}_i \rangle = \cos(\theta)$$

At query time, the top-$k = 3$ nearest neighbors are retrieved. The system applies an empirical similarity threshold $\tau_{\text{sim}} = 0.55$. Candidates exhibiting $\text{Sim}(\mathbf{v}_q, \mathbf{d}_i) < 0.55$ are discarded to prevent out-of-domain false positives. If the intent router provides a validated predicted intent, metadata filtering restricts candidate selection to entries matching that intent class.

#### Gemma-2B Parameter-Efficient Fine-Tuning (LoRA)
Generative synthesis in Pipeline A is powered by Google's Gemma-2B open-weights language model (`google/gemma-2b`), fine-tuned specifically on domain dialogue. Parameter-efficient fine-tuning was conducted using LoRA via the Hugging Face `peft` and `trl` libraries. Low-rank update matrices were injected into all seven linear projection layers of the Transformer architecture:

$$\mathcal{M}_{\text{target}} = \{\text{q\_proj}, \text{k\_proj}, \text{v\_proj}, \text{o\_proj}, \text{gate\_proj}, \text{up\_proj}, \text{down\_proj}\}$$

The LoRA configuration specifies an intrinsic rank $r = 8$, scaling factor $\alpha = 8$, and dropout probability $p_{\text{lora}} = 0.0$. Trainable parameters total 9,805,824 out of 1,525,073,920 total parameters (representing exactly 0.64% of base model weights). Supervised fine-tuning was performed in bfloat16 (`bf16=True`) using `SFTTrainer` with the 8-bit Paged AdamW optimizer (`optim="paged_adamw_8bit"`), a cosine learning rate scheduler, an initial learning rate $\eta = 5 \times 10^{-5}$, per-device batch size of 2, and gradient accumulation over 4 steps (yielding an effective batch size of 8). Gradient checkpointing was enabled (`use_reentrant=False`) to constrain peak VRAM consumption on target accelerators.

#### Zero-Hallucination Grounding Prompt
To eliminate ungrounded factual fabrication in regulated financial operations, retrieved policy text from FAISS ($c_{\text{rag}}$) and the preliminary draft from the Gemma-2B SLM ($y_{\text{slm}}$) are passed to the cloud verification layer under the following strict system prompt:

```
You are an authoritative banking AI synthesis and verification layer.
You are provided with a customer inquiry, an authoritative Verified 
Banking Policy (Ground Truth from RAG), and an initial SLM domain model draft.
Harmonize both into a single, cohesive, highly professional response.
CRITICAL CONSTRAINT (ZERO HALLUCINATION): Strictly adhere to the Verified 
Banking Policy for all factual steps, rules, timelines, and security 
instructions. Eliminate any ungrounded claims in the SLM draft. Maintain clear 
actionable steps, an empathetic tone, and keep the answer concise 
(under 250 words). Output only the refined response directly without 
meta-commentary.
```

---

### Algorithm 2: Pipeline A (Banking RAG & SLM Execution)
```
Input: Customer query q, Intent classification results R
Output: Grounded banking response y_bank

1:  // Step 1: Semantic Vector Search
2:  v_q <- MiniLM_Encode(q)
3:  v_hat_q <- Normalize_L2(v_q)
4:  candidates <- FAISS_IndexFlatIP_Search(v_hat_q, k=3)
5:  c_rag <- Empty
6:  for each (score, doc_idx) in candidates do:
7:      if score >= 0.55 then
8:          c_rag <- KnowledgeBase[doc_idx].answer
9:          break
10:     end if
11: end for
12: 
13: // Step 2: Domain SLM Inference
14: y_slm <- ZeroGPU_Predict(customer_query=q)       // Gemma-2B LoRA Adapter
15: if y_slm is Empty or Failed then
16:     if c_rag is not Empty then
17:         y_slm <- FormatFallback(c_rag)
18:     else
19:         y_slm <- FormatGeneralBankingProcedure(R)
20:     end if
21: end if
22: 
23: // Step 3: Cloud Verification and Grounding
24: if CloudRefinementAvailable() and c_rag is not Empty then
25:     y_bank, success <- RefineWithGroq(
26:         query=q, 
27:         raw_response=y_slm, 
28:         rag_context=c_rag, 
29:         domain="banking"
30:     )
31:     if not success then
32:         y_bank <- y_slm                            // Non-blocking fallback
33:     end if
34: else
35:     y_bank <- y_slm
36: end if
37: return y_bank
```

---

### 4.3.2 Pipeline B: Sales (Persuasive Generation)

#### Quantized GGUF Model and CPU Runtime
Pipeline B is dedicated to outbound commercial engagement, automated sales pitches, and lead nurturing. The core engine utilizes a 4-bit Medium quantized (`Q4_K_M`) Gemma-2B checkpoint packaged in the GGUF format (`gemma-2b-sales-agent-Q4_K_M.gguf` / `finance-chat-Q4_K_M.gguf`). Quantization reduces the model memory footprint to approximately 1.63–1.71 GB, allowing direct execution on commodity multi-core CPU instances without dedicated GPU hardware. CPU inference is managed via `llama-cpp-python` / Ollama runtimes configured with thread counts calibrated to system capacity ($n_{\text{threads}} \in [2, 4]$), context windows of $n_{\text{ctx}} = 1024$ to $4096$, batch size $n_{\text{batch}} = 512$, and repetition penalty $\rho_{\text{rep}} = 1.05 \text{--} 1.1$.

#### Parallel 4-Paragraph Generation Engine
Standard autoregressive language models generating long persuasive copy frequently suffer from structural drift, narrative repetition, and trailing conversational questions. To guarantee consistent pitch structure and minimize total generation latency, Pipeline B implements a parallel generation engine orchestrated via `concurrent.futures.ThreadPoolExecutor(max_workers=4)`.

The incoming prompt is inspected by a brand extraction parser that identifies the target product or defaults to the enterprise identifier (`"BizCall AI"`). The system constructs four distinct prompt seeds, each assigning a specific functional role to one paragraph:
1. **Paragraph 1 (Market Context):** Frames macro-industry transformation, positioning the product at the intersection of AI and modern enterprise infrastructure.
2. **Paragraph 2 (Operational Friction):** Highlights cross-vertical pain points, specifically infrastructure fragmentation, disconnected CRMs, and manual bottlenecks.
3. **Paragraph 3 (Technical Depth & Debt):** Details architectural debt and quantifies organizational loss, citing productivity drains of 20% to 30%.
4. **Paragraph 4 (Quantitative Solution & ROI):** Details concrete platform capabilities, highlights operational metrics (38% reduction in manual overhead, 47% acceleration in approval cycles, 2.4x revenue conversion velocity), and closes with a deterministic zero-risk 14-day enterprise pilot call-to-action.

Each seed is dispatched concurrently to worker threads calling the quantized SLM (`max_tokens=160`, $\text{temperature}=0.72$).

```
Paragraph 1 Seed:
[Topic: {query}]
Introduction: {target_brand} represents a defining chapter in the evolution of modern 
enterprise technology, addressing the very core of how businesses today communicate, 
automate, and scale their operations across every layer of the organization.

Paragraph 2 Seed:
[Topic: {query}]
The Problem: The fundamental challenge facing enterprises across every vertical today 
is the persistent fragmentation of business infrastructure — where disconnected CRMs, 
manual approval chains, siloed communication stacks, and legacy software create 
compounding inefficiencies that erode speed, accuracy, and revenue at an alarming rate.

Paragraph 3 Seed:
[Topic: {query}]
Deeper Analysis: What makes this operational crisis particularly acute is that 
traditional software vendors have failed to address the root cause — their tools manage 
individual tasks in isolation rather than orchestrating the entire workflow lifecycle, 
forcing teams into a cycle of manual re-entry, version conflicts, and cross-departmental 
communication breakdowns that cost enterprises an estimated 20 to 30 percent of their 
annual productivity output.

Paragraph 4 Seed:
[Topic: {query}]
The Solution — {target_brand}: This is precisely where {target_brand} delivers 
transformative value — a fully integrated, AI-powered platform that consolidates every 
business function into a single intelligent command layer, enabling organizations to 
eliminate operational drag, accelerate revenue cycles, and achieve measurable results 
from day one of deployment.
```

#### Post-Processing and Assertive Call-to-Action
Upon gathering the four parallel completions, Pipeline B applies deterministic post-processing. Paragraph 4 undergoes regex filtering to strip any model-generated trailing questions ending in `'?'`, preventing passive conversational loops. If the resulting continuation falls below 30 characters, a pre-compiled empirical performance block is substituted. The paragraph terminates with a mandatory, non-negotiable closing offer:

```
Schedule a 20-minute executive briefing today and launch a zero-risk 14-day pilot — 
your team gets full production access to {target_brand} with no contract required.
```

---

### Algorithm 3: Pipeline B (Sales 4-Paragraph Parallel Generation)
```
Input: Sales query q, Target brand name B
Output: Persuasive structured sales pitch y_sales

1:  // Step 1: Seed Formulation
2:  seed_1 <- ConstructSeed("Introduction", B, q)
3:  seed_2 <- ConstructSeed("The Problem", B, q)
4:  seed_3 <- ConstructSeed("Deeper Analysis", B, q)
5:  seed_4 <- ConstructSeed("The Solution", B, q)
6: 
7:  // Step 2: Concurrent Multi-Thread Execution
8:  ThreadPoolExecutor(max_workers=4) as executor:
9:      future_1 <- executor.submit(SLM_Generate, seed_1, max_tokens=160, temp=0.72)
10:     future_2 <- executor.submit(SLM_Generate, seed_2, max_tokens=160, temp=0.72)
11:     future_3 <- executor.submit(SLM_Generate, seed_3, max_tokens=160, temp=0.72)
12:     future_4 <- executor.submit(SLM_Generate, seed_4, max_tokens=160, temp=0.72)
13: 
14: // Step 3: Synthesis and Question Stripping
15: p_1 <- Combine(FixedPrefix_1, future_1.result())
16: p_2 <- Combine(FixedPrefix_2, future_2.result())
17: p_3 <- Combine(FixedPrefix_3, future_3.result())
18: p_4_raw <- future_4.result()
19: p_4_clean <- RegexReplace(p_4_raw, pattern=r'\s*[^.!?]*\?\s*$', replacement='')
20: if Length(p_4_clean) < 30 then
21:     p_4_clean <- DefaultROIProofPoints()
22: end if
23: p_4 <- Combine(FixedPrefix_4, p_4_clean, HardAssertiveCTA(B))
24: 
25: y_raw <- Join([p_1, p_2, p_3, p_4], delimiter="\n\n")
26: 
27: // Step 4: Stylistic Cloud Refinement
28: y_sales, refined <- RefineWithGroq(query=q, raw_response=y_raw, domain="sales")
29: return y_sales
```

---

### 4.3.3 Multi-Intent Response Aggregation
When an utterance contains compound intents (e.g., combining a lost card report with a transaction fee query), the system enforces ordered multi-intent aggregation. The intent router orders sub-queries by severity priority score $\rho$, ensuring critical security operations precede general transactional guidance. For complex banking queries, the cloud synthesis layer receives both RAG-verified policy paragraphs and SLM drafts, harmonizing them into an integrated multi-step response formatted with empathetic acknowledgement, distinct numbered issue sections, actionable guidance, and zero speculative claims. For sales workflows, output aggregation combines the four concurrent paragraph streams into an unbroken narrative sequence.

---

## 4.4 Cost Optimization: Hybrid Compute Strategy

### 4.4.1 Two-Tier Heterogeneous Architecture
High-throughput conversational AI requires balancing token-level operating costs, response latency, and generation quality. To avoid relying exclusively on high-cost commercial APIs (e.g., GPT-4o or Claude 3.5 Sonnet), this platform deploys a two-tier hybrid compute framework:
1. **Tier 1 (Local Edge Compute):** Lightweight semantic routing (DistilBERT) and vector search (FAISS) execute entirely on host CPU infrastructure. These components execute in single-digit milliseconds at negligible incremental cost.
2. **Tier 2 (Domain SLM & Cloud Refinement Layer):** Domain-specific generation runs on efficient Small Language Models (Gemma-2B LoRA on ZeroGPU hardware for banking; Gemma-2B Q4_K_M on multi-threaded CPU for sales). A selective cloud refinement call is routed to Groq's high-speed inference layer hosting `openai/gpt-oss-20b` via HTTP POST (`https://api.groq.com/openai/v1/chat/completions`) at low temperature ($T = 0.2$, $\text{max\_tokens} = 950$).

Groq acts as an editorial polisher and zero-hallucination grounder rather than an open-ended generator, reducing input prompt size and output token volume to a fraction of a full multi-turn conversational context.

### 4.4.2 Cost per Query (CPQ) Mathematical Formulation
The economic efficiency of the hybrid platform is formalized through a comparative cost model. For an enterprise workload of $N$ queries (benchmarked at $N = 10{,}000$ transactions), total operational cost $C_{\text{total}}$ is defined as:

$$C_{\text{total}} = C_{\text{infra}} + \sum_{k=1}^N \left( \frac{T_{\text{in}}^{(k)} \cdot P_{\text{in}}}{10^6} + \frac{T_{\text{out}}^{(k)} \cdot P_{\text{out}}}{10^6} \right)$$

where:
- $C_{\text{infra}}$ denotes the amortized fixed hosting and compute cost for local CPU containers and domain SLM runtimes (set to an empirical baseline of $\$2.00$ flat per $10{,}000$ queries in `calculate_hybrid_cpq.py`).
- $T_{\text{in}}^{(k)}$ and $T_{\text{out}}^{(k)}$ represent the precise input and output token counts for query $k$, metered using the `cl100k_base` byte-pair encoding scheme via `tiktoken`.
- $P_{\text{in}}$ and $P_{\text{out}}$ represent token pricing per million units. For the hybrid Groq cloud layer, these rates are $P_{\text{in}} = \$0.05/\text{M}$ and $P_{\text{out}} = \$0.08/\text{M}$, contrasted against standard commercial flagship API pricing of $P_{\text{in}}^{\text{base}} = \$2.50/\text{M}$ and $P_{\text{out}}^{\text{base}} = \$10.00/\text{M}$.

### 4.4.3 Fault Tolerance and Non-Blocking Fallback
Because external cloud API calls introduce points of operational vulnerability, the cloud refinement layer implements strict non-blocking fallback mechanisms. The HTTP request to Groq is bounded by a rigid timeout threshold:

$$\tau_{\text{timeout}} = 9.0 \text{ seconds}$$

If the cloud endpoint experiences rate limiting (HTTP 429), gateway timeouts (HTTP 504), network connection errors, or context truncation (`finish_reason == "length"` where sentence trimming is applied), the system catches the exception and immediately falls back to the raw output generated by the local SLM or deterministic RAG cache. The customer interaction completes without failure, trading stylistic refinement for system availability.

---

## 4.5 Implementation Details

The architecture was developed in Python 3.11 within a 64-bit Windows execution environment and deployed across containerized FastAPI microservices. Hardware configuration encompasses local multi-core host CPU resources for intent tokenization, vector search, and 4-thread quantized GGUF inference, supplemented by an Nvidia A100 ZeroGPU environment for bfloat16 Gemma-2B LoRA execution and Groq cloud infrastructure for model refinement.

**TABLE I**  
*Model Architecture and Hardware Configuration Summary*

| Architectural Tier | Model Identifier | Base Precision | Active Parameters / Rank | Execution Runtime & Host Target |
| :--- | :--- | :--- | :--- | :--- |
| **Intent Router** | `DistilBertForSequenceClassification` | FP32 | 66.4M params (6 layers, 12 heads) | PyTorch CPU (`torch.no_grad()`, LRU Cached) |
| **Semantic Embedding** | `sentence-transformers/all-MiniLM-L6-v2` | FP32 | 22.7M params (384 dimensions) | SentenceTransformers CPU / FAISS `IndexFlatIP` |
| **Pipeline A SLM** | `google/gemma-2b` + LoRA Adapter | bfloat16 / NF4 | 2.5B base; $r=8, \alpha=8$ (9.8M trainable) | Nvidia A100 ZeroGPU (`gradio_client`) |
| **Pipeline B SLM** | `andrijdavid/finance-chat-GGUF` | 4-bit (`Q4_K_M`) | ~2B base (~1.63 GB footprint) | Multi-core CPU / `ThreadPoolExecutor(max_workers=4)` |
| **Cloud Refinement** | `openai/gpt-oss-20b` | Cloud Host | 20B parameters | Groq Cloud API (`timeout=9.0s`, $T=0.2$) |

**TABLE II**  
*Software Frameworks and Dependency Specifications*

| Software Component | Framework / Library | Configured Version | Primary Functional Role |
| :--- | :--- | :--- | :--- |
| **Core API Runtime** | `fastapi` / `uvicorn` | Standard / 0.x | Asynchronous REST routing, middleware, CORS |
| **Deep Learning Engine** | `torch` | 2.x (CUDA/CPU) | Tensor compute, forward inference |
| **Transformer Library** | `transformers` | 4.57.1 | DistilBERT and Gemma model loading |
| **Parameter-Efficient Tuning** | `peft` | 0.18.1 | LoRA matrix adaptation and checkpoint serialization |
| **Supervised Tuning** | `trl` | 0.12+ | SFTTrainer supervised fine-tuning pipeline |
| **Vector Search Engine** | `faiss-cpu` | 1.8+ | Dense inner-product nearest-neighbor indexing |
| **Sentence Embeddings** | `sentence-transformers`| 3.x | 384-dimensional dense semantic text embeddings |
| **Token Telemetry** | `tiktoken` | `cl100k_base` | Exact token metering for CPQ benchmark calculations |
| **Data Serialisation** | `safetensors` | 0.4+ | Memory-mapped model weight storage |

---

## Appendix for Author Use (remove before submission)

### Traceability Table: Implementation-to-Codebase Mapping

| Paper Component | Real Implementation Detail Found | File Path : Line Range |
| :--- | :--- | :--- |
| **DistilBERT Router Architecture** | 6 layers, 12 heads, 768 dim, dropout 0.2, 512 pos embeddings, 30522 vocab | `intent_detection_model/config.json:1-183` |
| **DistilBERT Inference & Softmax** | Model loading, padding 128, `torch.no_grad()`, $T=1.0$, `min_confidence=0.05`, top-5 | `api/services/intent_detector.py:36-71` |
| **Multi-Intent Parser Regex** | Conjunction splitting on `r'\b(?:but\|however\|also\|and\|then\|additionally\|plus)\b'` | `api/services/intent_detector.py:126-149` |
| **Guardrails & Overrides Engine** | `CRITICAL_KEYWORD_OVERRIDES`, `SOFT_KEYWORD_HINTS`, `SUPPRESSION_RULES` | `api/services/intent_detector.py:72-107` |
| **Intent Class & Priority Mapping** | 77 Banking77 labels (`LABEL_0` to `LABEL_76`), severity priorities 1 to 10 | `intent_config.py:15-56, 322-401` |
| **Complexity Decision Logic** | 54 `SIMPLE_INTENTS`, 23 `COMPLEX_INTENTS`, cardinality and membership rules | `classification.py:1-100` |
| **FAISS Vector Search Engine** | `all-MiniLM-L6-v2`, `IndexFlatIP`, L2-normalization, `threshold=0.55`, $k=3$ | `faq_engine/faiss_search.py:9-64` |
| **FAISS Index Construction** | Loading 77 FAQ records, 384-dim encoding, `IndexFlatIP`, metadata pickle | `faq_engine/build_faiss.py:1-44` |
| **Knowledge Base Repository** | 77 banking policy documents, security flags (PII, authentication), priorities | `faq_engine/faq_data.json:1-77faqs` |
| **Gemma-2B LoRA Adapter** | Base `google/gemma-2b`, $r=8, \alpha=8, \text{dropout}=0.0$, 7 projection target modules | `llm_complex_path/gemma_banking_model/adapter_config.json:1-46` |
| **LoRA Training Parameters** | `SFTTrainer`, `bf16=True`, `paged_adamw_8bit`, `lr=5e-5`, epochs=1, 2615 steps | `notebook_FAQ/notebook0904af6e94 (2).ipynb:1201-1280` |
| **Pipeline A ZeroGPU Client** | Gradio client connecting to `abdullahsallehaqeel123/bizcall-banking-slm` | `api/routers/models_on_demand.py:217-235, 533-564` |
| **Pipeline A Zero-Hallucination Prompt** | Strict RAG policy synthesis prompt, under 250 words, zero ungrounded claims | `api/routers/models_on_demand.py:58-71` |
| **Pipeline B Quantized GGUF Model** | `finance-chat-Q4_K_M.gguf` / `gemma-2b-sales-agent-Q4_K_M.gguf`, 4-bit, 1.63 GB | `notebook_FAQ/notebook31b2bc613b.ipynb:1-7`, `ollama_marketing_models_latest/Modelfile:1-17` |
| **Pipeline B 4-Paragraph Parallel Engine** | `ThreadPoolExecutor(max_workers=4)`, seeded prompt injection, temp 0.72 | `api/routers/models_on_demand.py:362-468` |
| **Pipeline B Assertive CTA & Clean** | Question stripping (`?` elimination), 38% ROI metrics, zero-risk 14-day pilot CTA | `api/routers/models_on_demand.py:442-465` |
| **Hybrid Groq Cloud Refinement Layer** | `openai/gpt-oss-20b`, `timeout=9.0s`, non-blocking fallback to raw SLM response | `api/routers/models_on_demand.py:21-123` |
| **Mathematical Cost Model (CPQ)** | $N=10{,}000$ queries, Groq (\$0.05/\$0.08 per 1M), \$2.00 flat amortized compute | `calculate_hybrid_cpq.py:1-45, 180-216` |
| **Compound Query Telemetry Metrics** | Turn-to-Resolution (TTR), Intent Coverage (ICR), Overhead Penalty (TOE) | `evaluate_compound_metrics.py:1-37` |
| **Software Dependencies** | FastAPI, PyTorch, Transformers 4.57.1, PEFT 0.18.1, FAISS-CPU, Tiktoken | `api/requirements.txt:1-16`, `README.md:1-40` |

---

## Author Checklist

### Placeholders Requiring Author Attention
- `[NOT FOUND IN PROJECT: DistilBERT fine-tuning script hyperparameters (original learning rate, batch size, epochs, and optimizer for DistilBERT)]`: The repository preserves the pre-trained weights (`model.safetensors`), model card, and `config.json` inside `intent_detection_model/`, but the standalone Python script that executed the original DistilBERT fine-tuning run on Banking77 is not present in the workspace.
- `[NOT FOUND IN PROJECT: Specific hardware instance for DistilBERT training]`: The inference hardware is verified as host CPU; the physical hardware used for the initial pre-export DistilBERT training run is omitted from project documentation.

### Codebase vs. Prompt Architecture Discrepancies
- **Cloud Model Designation:** The prompt mentions generic cloud fallback endpoints; the code specifically implements `openai/gpt-oss-20b` via the Groq Cloud API with a 9.0-second timeout, rather than proprietary OpenAI GPT-4 API endpoints.
- **Complexity Cardinality:** Compound multi-intent queries are strictly routed to `complex` whenever $|U| \ge 2$, even if all constituent intents belong to the `SIMPLE_INTENTS` list (`classification.py:89-91`). This ensures multi-clause inquiries undergo comprehensive generative synthesis rather than single-FAQ truncation.
- **Pipeline B Multi-Threading:** Pipeline B does not invoke a single sequential prompt; it uses a 4-worker `ThreadPoolExecutor` to generate four topical paragraphs concurrently, stitching them together before sending them to the Groq layer.

### Foundational Citations to Verify
- `[CITE: Sanh et al., 2019]`: Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *arXiv preprint arXiv:1910.01108*.
- `[CITE: Casanueva et al., 2020]`: Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). Efficient intent detection with dual sentence encoders clothes and banking domains. *arXiv preprint arXiv:2003.04807*.
- `[CITE: Johnson et al., 2019]`: Johnson, J., Douze, M., & Jégou, H. (2019). Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data*, 7(3), 535-547.
- `[CITE: Hu et al., 2021]`: Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-rank adaptation of large language models. *arXiv preprint arXiv:2106.09685*.
- `[CITE: Gemma Team, Google, 2024]`: Gemma Team, Google. (2024). Gemma: Open models based on Gemini research and technology. *arXiv preprint arXiv:2403.08295*.
- `[CITE: Reimers and Gurevych, 2019]`: Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP 2019*, 3982-3992.
