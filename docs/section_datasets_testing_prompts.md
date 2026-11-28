# Section [N]: Datasets and Evaluation Test Prompts

A rigorous evaluation of a hybrid, multi-domain conversational artificial intelligence (AI) platform requires testing benchmarks that stress both lexical intent discrimination and structured generative synthesis. In this system, testing protocols evaluate two distinct architectural capabilities: (i) the Intent Router's ability to segment compound, multi-clause customer inquiries and trigger appropriate complexity routing, and (ii) Pipeline B's capacity to generate coherent, multi-paragraph persuasive sales copy aligned with enterprise value propositions. This section details the complete dataset inventory utilized across model fine-tuning, retrieval indexing, and empirical evaluation, with dedicated focus on the construction, taxonomy, and schemas of the testing prompt suites.

---

## [N].1 Dataset Overview

The development and evaluation of the platform encompass four distinct data strata: supervised intent classification corpora, an authoritative retrieval-augmented knowledge base, conversational sales fine-tuning dialogues, and curated empirical testing prompt sets. Table [N].1 provides an overview of all datasets embedded in the codebase.

**TABLE [N].1**  
*Comprehensive Inventory of Training Corpora, Knowledge Bases, and Evaluation Prompt Sets*

| Dataset Name | Domain & Purpose | Source / Reference | Volume / Sample Size | System Layer |
| :--- | :--- | :--- | :--- | :--- |
| **Banking77** | Multi-class banking intent classification benchmark | Casanueva et al. [CITE: 2020] | 13,083 queries (77 classes; 10,003 train / 3,080 test) | DistilBERT Intent Router Training |
| **Banking FAQ Knowledge Base** (`faq_data.json`) | Authoritative banking policies, security rules, and procedural ground truth | Curated financial operational repository | 77 policies (2,602 question variations, 77 answers) | Pipeline A: Semantic Retrieval (FAISS) |
| **Sales Conversations** (`goendalf666/sales-conversations`) | Multi-turn B2B/B2C consultative sales dialogues | Hugging Face Hub repository | 3,412 dialogues (20,927 instruction–response pairs) | Pipeline B: Gemma-2B LoRA Continued Fine-Tuning |
| **Compound Multi-Intent Query Set** (`evaluate_compound_metrics.py`) | Compound multi-clause queries for segmentation and complexity stress-testing | Expert-authored benchmark harness | 25 compound queries (15 Banking, 10 Outbound Sales) | Empirical Testing: Router, Segmentation, Complexity |
| **Cold Outreach Sales Prompt Set** (`benchmark_latency.py`) | Outbound B2B marketing prompts testing structured persuasive generation | Dedicated sales evaluation suite | 50 active prompts (100 defined across 5 thematic tiers) | Empirical Testing: Pipeline B 4-Paragraph Generation |
| **Banking Latency Benchmark Set** (`benchmark_latency.py`) | Single-intent domain inquiries evaluating end-to-end banking latency | Curated retail banking test suite | 100 queries across 7 functional sub-domains | Empirical Testing: Pipeline A End-to-End Latency |

To prevent evaluation bias and data leakage, all testing prompt sets were authored independently of training corpora. The 25 compound queries and 50 cold outreach prompts reside exclusively within benchmarking and evaluation scripts (`evaluate_compound_metrics.py`, `benchmark_latency.py`, and `calculate_hybrid_cpq.py`), ensuring that zero evaluation prompts appear in the training splits or the retrieval database.

---

## [N].2 Compound Multi-Intent Query Set

### [N].2.1 Construction and Objectives
In real-world deployment, customer utterances frequently depart from atomic, single-intent inquiries. Users routinely conjoin multiple distinct requests into a single conversational turn (e.g., reporting a stolen card while inquiring about junior account age restrictions). Monolithic conversational agents often suffer from primary-intent bias, resolving only the first identified clause and disregarding trailing requests. 

To evaluate the system's multi-intent resilience, a specialized benchmark of 25 compound queries was authored within `evaluate_compound_metrics.py`. These prompts were constructed to test three specific failure modes:
1. **Conjunction Boundary Segmentation:** Validating whether the regular expression splitter correctly segments compound text along discourse markers without dropping contextual tokens.
2. **Independent Intent Disambiguation:** Ensuring each extracted sub-clause $s_k$ is classified independently by the DistilBERT router with sufficient probability ($p \ge 0.05$).
3. **Cardinality-Driven Complexity Escalation:** Verifying that queries containing two or more distinct intents ($|U| \ge 2$) are universally classified as `complex`, bypassing single-intent FAQ caching and engaging generative multi-intent synthesis.

### [N].2.2 Taxonomy and Syntactic Connector Coverage
The compound query suite comprises two distinct domain categories:
- **Banking Compound Queries ($N = 15$):** Customer service scenarios combining two distinct banking operations (e.g., security actions paired with account eligibility, or payment failures combined with international travel settings).
- **Outbound Marketing Compound Queries ($N = 10$):** Multi-dimensional commercial prompts conjoining an industry vertical, an operational return-on-investment (ROI) metric, and an explicit call-to-action (CTA).

Table [N].2 presents the taxonomy, length metrics, and connector distributions computed directly from `evaluate_compound_metrics.py`.

**TABLE [N].2**  
*Compound Multi-Intent Query Set Taxonomy, Syntactic Connector Coverage, and Length Statistics*

| Metric / Dimension | Banking Compound Set | Marketing Compound Set | Combined Compound Suite |
| :--- | :--- | :--- | :--- |
| **Total Query Count ($N$)** | 15 | 10 | 25 |
| **Intents per Query (Mean $\pm$ SD)** | $2.00 \pm 0.00$ | $3.00 \pm 0.00$ | $2.40 \pm 0.49$ |
| **Intents per Query [Min, Max]** | $[2, 2]$ | $[3, 3]$ | $[2, 3]$ |
| **Total Sub-Intent Slots** | 30 | 30 | 60 |
| **Unique Sub-Intent Concepts** | 30 | 25 | 55 |
| **Word Count (Mean $\pm$ SD)** | $16.20 \pm 1.42$ | $20.90 \pm 1.79$ | $18.08 \pm 2.81$ |
| **Word Count [Min, Max]** | $[14, 18]$ | $[18, 24]$ | $[14, 24]$ |
| **Character Count (Mean $\pm$ SD)** | $84.33 \pm 10.74$ | $146.20 \pm 11.23$ | $109.08 \pm 32.18$ |
| **Character Count [Min, Max]** | $[69, 106]$ | $[125, 158]$ | $[69, 158]$ |
| **Syntactic Connectors Present** | `and` (15), `also` (2), `but` (1) | `and` (11) | `and` (26), `also` (2), `but` (1) |
| **Conjunction Coverage vs. $\mathcal{B}$** | 100.0% (15/15) | 100.0% (10/10) | 100.0% (25/25) |

The connector analysis demonstrates that 100.0% of the compound queries contain at least one explicit coordinating conjunction from the router's defined delimiter set:

$$\mathcal{B} = \{\text{'but'}, \text{'however'}, \text{'also'}, \text{'and'}, \text{'then'}, \text{'additionally'}, \text{'plus'}\}$$

The conjunction `'and'` serves as the primary syntactic connector, appearing 26 times across the 25 prompts, supported by subordinate connectors `'also'` and `'but'` in asymmetric compound constructions.

### [N].2.3 Ground-Truth Annotation Schema
Each compound record in `evaluate_compound_metrics.py` is structured with three explicit programmatic fields:
1. `query` (string): The natural-language user utterance.
2. `expected_sub_intents` (list of strings): The ordered ground-truth intent labels embedded within the prompt. In the banking set, these correspond to specific Banking77 intent classes (e.g., `activate_my_card`, `change_pin`, `declined_card_payment`). In the marketing set, these represent structured sales dimensions (e.g., `industry:dental`, `metric:38%_overhead`, `cta:14_day_pilot`).
3. `keywords` (list of lists): Pre-compiled validation lexemes for each intent slot, utilized by automated evaluation harnesses to verify whether generated completions successfully address every sub-intent.

Across the 15 banking compound queries, exactly 30 sub-intent slots are populated. These map across 30 unique intent concepts, 27 of which correspond directly to canonical classes in the 77-label Banking77 schema, while 3 represent domain-extended procedural operations (`lost_or_stolen_card_freeze`, `open_fixed_deposit`, `personal_loan_eligibility`).

---

## [N].3 Cold Outreach Sales Prompt Set

### [N].3.1 Construction and Purpose
Evaluating persuasive language generation in commercial applications requires testing prompts that reflect real-world B2B outbound campaign configurations. Generic conversational prompts (e.g., *"Write a sales pitch"*) fail to stress factual constraint adherence, domain grounding, or tone calibration. To evaluate Pipeline B, a dedicated suite of 100 outbound sales test queries was authored in `benchmark_latency.py`, with the primary 50 active queries benchmarked in `benchmark_results_sales_gemma_2b.csv`.

These prompts were designed to supply the specific operational inputs required by Pipeline B's 4-paragraph parallel generation engine: an identified prospect vertical, an enterprise operational friction point, quantitative proof metrics, and a conversion-oriented call to action.

### [N].3.2 Prompt Schema and Seed Mapping
Each sales test prompt adheres to an operational schema that maps directly into the four seeded generation stages executed by `concurrent.futures.ThreadPoolExecutor(max_workers=4)` in `api/routers/models_on_demand.py`. Table [N].3 outlines this functional mapping.

**TABLE [N].3**  
*Cold Outreach Prompt Schema, Semantic Fields, and Functional Mapping to Pipeline B Generation Seeds*

| Schema Field | Semantic Definition | Example Manifestation in Prompt | Target Seed in Pipeline B | Functional Role in Final Output |
| :--- | :--- | :--- | :--- | :--- |
| **Target Brand** | Enterprise platform or product identity | `"BizCall AI"`, `"FlowDesk"`, or default | Paragraph 1: `p1_seed` | Establishes brand context and market positioning |
| **Target Industry** | B2B vertical or professional sector | `"private dental practices"`, `"law firms"` | Paragraph 1: `p1_seed` | Tailors narrative to specific commercial sector |
| **Operational Friction** | Core technical or business pain point | `"legacy IVR fragmentation"`, `"after-hours leads"` | Paragraph 2: `p2_seed` | Frames systemic infrastructure fragmentation |
| **Technical Depth** | Organizational loss / architectural debt | `"intake delays"`, `"20 to 30 percent loss"` | Paragraph 3: `p3_seed` | Quantifies compounded enterprise inefficiency |
| **Quantitative Metric** | Empirical performance / ROI claim | `"38% manual overhead"`, `"2.4x conversion"` | Paragraph 4: `p4_seed` | Supplies empirical justification for adoption |
| **Call to Action (CTA)** | Low-friction commercial next step | `"14-day zero-risk pilot"`, `"executive briefing"` | Paragraph 4: `p4_seed` | Appends mandatory assertive conversion offer |

### [N].3.3 Thematic Coverage and Summary Statistics
The active 50-prompt sales evaluation suite in `benchmark_latency.py` is partitioned into three functional tiers:
- **Tier 1: Industry-Specific Outbound Pitches (Prompts 1–20; 40%):** Prompts targeting 20 distinct industry verticals, spanning healthcare, legal, real estate, logistics, automotive, financial services, construction, higher education, hospitality, and renewable energy.
- **Tier 2: Cold Email Hooks and Opening Lines (Prompts 21–40; 40%):** Short, attention-grabbing hooks targeting executive personas (e.g., Chief Revenue Officers, VPs of Customer Experience, Sales Directors) focusing on pipeline velocity and infrastructure consolidation.
- **Tier 3: Follow-Up and Re-Engagement Sequences (Prompts 41–50; 20%):** Contextual messages designed to re-activate stalled enterprise opportunities (e.g., pricing objections, missed demonstration follow-ups, and budget renewal cycles).

*(Note: An additional 50 queries covering objection handling [Prompts 51–80] and technical architecture spotlights [Prompts 81–100] are maintained within `benchmark_latency.py` for comprehensive suite expansion.)*

Table [N].4 details the length and compositional statistics across the active sales prompt tiers.

**TABLE [N].4**  
*Statistical Summary of the Active Cold Outreach Sales Prompt Evaluation Suite*

| Prompt Subcategory | Count ($N$) | Proportion (%) | Word Count (Mean $\pm$ SD) | Word Count [Min, Max] | Char Count (Mean $\pm$ SD) | Char Count [Min, Max] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Industry-Specific Pitches** | 20 | 40.0% | $14.20 \pm 1.06$ | $[12, 17]$ | $96.00 \pm 4.34$ | $[88, 103]$ |
| **Cold Email Hooks & Openers** | 20 | 40.0% | $14.45 \pm 1.36$ | $[12, 17]$ | $98.25 \pm 5.12$ | $[87, 106]$ |
| **Follow-Up & Re-Engagement** | 10 | 20.0% | $15.90 \pm 1.66$ | $[13, 18]$ | $102.90 \pm 4.41$ | $[96, 109]$ |
| **Full Active Sales Suite** | **50** | **100.0%** | **$14.64 \pm 1.44$** | **$[12, 18]$** | **$98.28 \pm 5.09$** | **$[87, 109]$** |

### [N].3.4 Safety and Quality Considerations
Unlike public consumer datasets that often contain scraped personal information, all 50 cold outreach test prompts were synthetically authored around generic business roles and hypothetical organizational scenarios. An automated regex audit confirmed that zero real personal email addresses (`0/50`) or individual telephone numbers (`0/50`) exist within the evaluation files. Furthermore, prompts enforce truthfulness by constraining value propositions to verified platform metrics (e.g., 38% overhead reduction, 47% cycle acceleration, 2.4x conversion improvement), preventing the generative model from inventing fictitious discount pricing or unsubstantiated guarantees.

---

## [N].4 Representative Testing Prompts

Table [N].5 presents representative prompts extracted verbatim from the evaluation datasets, illustrating the diversity of syntactic structures, intent combinations, and schema configurations across the banking and sales domains.

**TABLE [N].5**  
*Representative Testing Prompts Extracted Verbatim from Project Evaluation Datasets*

| Suite ID & Category | Exact Verbatim Query / Prompt Text | Ground-Truth Sub-Intents / Extracted Schema | Domain & Complexity |
| :--- | :--- | :--- | :--- |
| **Compound-Bank-01** | *"Block my lost debit card immediately and tell me the minimum age for a junior account."* | Sub-Intents: `lost_or_stolen_card_freeze`, `age_limit`  
Keywords: `["freeze", "block", "stolen"]`, `["age", "junior", "18"]` | Domain: Banking  
Complexity: `complex` |
| **Compound-Bank-02** | *"How do I activate my new debit card and what is the procedure to change the PIN?"* | Sub-Intents: `activate_my_card`, `change_pin`  
Keywords: `["activate", "new card"]`, `["pin", "change", "security"]` | Domain: Banking  
Complexity: `complex` |
| **Compound-Bank-05** | *"My contactless payment isn't working and how do I order a replacement physical card?"* | Sub-Intents: `contactless_not_working`, `get_physical_card`  
Keywords: `["contactless", "tap", "chip"]`, `["physical card", "order"]` | Domain: Banking  
Complexity: `complex` |
| **Compound-Mktg-01** | *"Pitch BizCall AI to private dental practices emphasizing 38% manual overhead reduction and offering a 14-day zero-risk pilot."* | Sub-Intents: `industry:dental`, `metric:38%_overhead`, `cta:14_day_pilot`  
Keywords: `["dental", "clinic"]`, `["38%", "overhead"]`, `["14-day", "pilot"]` | Domain: Outbound Sales  
Complexity: `complex` |
| **Compound-Mktg-03** | *"Pitch our platform to automotive dealerships losing after-hours leads, highlight 2.4x conversion improvement, and invite them to a live demo."* | Sub-Intents: `industry:automotive`, `metric:2.4x_conversion`, `cta:live_demo`  
Keywords: `["automotive", "dealership"]`, `["2.4x", "conversion"]`, `["demo", "pilot"]` | Domain: Outbound Sales  
Complexity: `complex` |
| **Sales-Outreach-04** | *"Draft a cold email pitch offering 24/7 client intake automation for corporate law firms."* | Target Industry: Corporate Law  
Pain Point: Client Intake Bottlenecks  
Offer: 24/7 Automated Intake | Domain: Outbound Sales  
Pipeline: Pipeline B |
| **Sales-Outreach-22** | *"Draft a punchy cold outreach opening that highlights our 38% reduction in manual call overhead."* | Prospect Role: Operations Executive  
Value Proposition: 38% Overhead Reduction  
Format: Punchy Opening Hook | Domain: Outbound Sales  
Pipeline: Pipeline B |
| **Sales-Outreach-42** | *"Draft a persistent yet polite follow-up message for a prospect who missed our scheduled demo call."* | Target Scenario: Missed Demo Re-Engagement  
Tone: Persistent yet Polite  
Format: Short B2B Follow-up | Domain: Outbound Sales  
Pipeline: Pipeline B |

---

## [N].5 Data Preprocessing and Train/Test Separation

### [N].5.1 Lexical Normalization and Preprocessing Pipeline
Prior to tokenization and embedding computation, all input utterances—both in runtime serving and evaluation harnesses—pass through a deterministic text normalization routine defined in `api/services/intent_detector.py` (`preprocess_text`):
1. **Case Normalization:** The input text is cast to lowercase.
2. **Immediate Reduplication Removal:** Consecutive duplicated tokens resulting from speech-to-text stuttering or disfluencies (e.g., *"the the card"*) are collapsed using regular expressions (`r'\b(\w+)( \1\b)+'` $\rightarrow$ `\1`).
3. **Conversational Disfluency Filtering:** High-frequency conversational filler phrases that consume transformer attention without adding semantic intent are removed:

$$\mathcal{F}_{\text{filler}} = \{\text{'um'}, \text{'uh'}, \text{'actually'}, \text{'basically'}, \text{'like'}, \text{'you know'}, \text{'i mean'}\}$$

Crucially, standard stop-word stripping is deliberately avoided; grammatical negations (e.g., *"not"*, *"never"*, *"cannot"*) and coordinating conjunctions are strictly preserved to maintain intent meaning and clause boundaries.

### [N].5.2 Strict Train/Test Separation and Leakage Verification
To ensure the integrity of experimental findings, strict train/test isolation was verified across all system components:
- **Retrieval Independence:** An exhaustive string-matching audit comparing the 15 compound banking queries against all 2,602 questions across the 77 entries in `faq_engine/faq_data.json` yielded **zero exact string matches (0.0% overlap)**.
- **Architectural Isolation:** Test prompts are stored in standalone evaluation scripts (`evaluate_compound_metrics.py`, `benchmark_latency.py`, `calculate_hybrid_cpq.py`) and are never referenced in training pipelines (`notebook0904af6e94 (2).ipynb`).
- **Domain Split Independence:** Outbound sales prompts evaluate general commercial engagement and never query banking policies, preventing cross-domain parameter leakage.

---

## [N].6 Limitations of the Test Data

While the evaluation test suites provide consistent benchmarks for latency, intent recall, and structural compliance, several limitations should be noted:
1. **Curated Benchmark Size:** The compound evaluation suite contains 25 queries, and the active sales benchmark comprises 50 queries. While sufficient for isolated execution benchmarking, token telemetry, and multi-intent verification, these sets do not constitute large-scale statistical corpora.
2. **Syntactic Conjunction Bias:** Within the compound query set, the coordinating conjunction `'and'` accounts for 89.7% of all observed connectors (26 of 29 instances). More complex discursive structures—such as concessive clauses (*"although"*) or parenthetical statements—are underrepresented.
3. **Absence of Multi-Annotator Inter-Rater Reliability:** The ground-truth intent assignments and keyword sets were author-curated based on the Banking77 taxonomy rather than multi-annotator crowdsourcing; consequently, inter-annotator agreement metrics such as Cohen's Kappa or Fleiss' Kappa are not available [NOT FOUND IN PROJECT: Multi-annotator agreement kappa scores].
4. **Synthetic Formulation:** Cold outreach sales prompts represent structured scenario templates rather than real-world harvested customer dialogues, which may limit the observation of extreme colloquialisms or ungrammatical inputs.

---

## Appendix for Author Use (remove before submission)

### Traceability Table: Dataset and Testing Prompt Mapping

| Paper Item / Metric | Implementation Detail Found | File Path : Line Range |
| :--- | :--- | :--- |
| **Compound Banking Dataset** | 15 compound queries, 30 sub-intents, validation keywords | `evaluate_compound_metrics.py:43-164` |
| **Compound Marketing Dataset** | 10 multi-dimensional compound sales queries, 30 sub-intent slots | `evaluate_compound_metrics.py:167-258` |
| **Compound Query Telemetry Results** | Empirical CSV log with single-pass and multi-hop execution tokens | `benchmark_compound_metrics.csv:1-27` |
| **Outbound Sales Benchmark Prompts** | 50 active sales prompts across 3 categories (100 total defined) | `benchmark_latency.py:143-251` |
| **Executed Sales Benchmark Results** | 50 evaluated prompts with client/server latencies and status | `benchmark_results_sales_gemma_2b.csv:1-52` |
| **Single-Domain Banking Benchmark** | 100 retail banking test queries across 7 sub-domains | `benchmark_latency.py:26-140` |
| **CPQ Hybrid Evaluation Prompts** | 5 banking + 5 marketing sample prompts for token metering | `calculate_hybrid_cpq.py:56-70` |
| **Conjunction Delimiter Set $\mathcal{B}$** | Regex splitting pattern on `but, however, also, and, then, additionally, plus` | `api/services/intent_detector.py:129-130` |
| **Lexical Preprocessing & Fillers** | `preprocess_text`: lowercasing, word reduplication regex, 7 filler phrases | `api/services/intent_detector.py:27-34` |
| **Banking Knowledge Base Repository** | 77 policies, 2,602 questions, security metadata (PII, authentication) | `faq_engine/faq_data.json:1-3000` |
| **Sales Training Dataset & Pairs** | `goendalf666/sales-conversations`: 3,412 dialogues, 20,927 training pairs | `notebook_FAQ/notebook0904af6e94 (2).ipynb:317-367` |
| **Banking77 Intent Label Mapping** | 77 classes (`LABEL_0` to `LABEL_76`), severity priorities 1 to 10 | `intent_config.py:322-401` |
| **Pipeline B 4-Paragraph Prompt Seeds** | `p1_seed` through `p4_seed` consuming target brand and query | `api/routers/models_on_demand.py:368-406` |
| **PII & Personal Data Audit** | 0 emails, 0 phone numbers across all 175 test prompts | Verified via automated terminal audit script |

---

## Author Checklist

### Placeholders Requiring Author Attention
- `[NOT FOUND IN PROJECT: Multi-annotator agreement kappa scores]`: The compound queries and sales test prompts were author-curated; no formal multi-annotator agreement study (e.g., Cohen's $\kappa$ or Fleiss' $\kappa$) was recorded in project artifacts.
- `[NOT FOUND IN PROJECT: Standalone human annotation guidelines document]`: Ground-truth labels were programmatically assigned directly in the evaluation script (`evaluate_compound_metrics.py`) without a separate written annotator codebook.

### Codebase vs. Prompt Architecture Discrepancies
- **Compound Domain Mixing:** Compound queries in `evaluate_compound_metrics.py` test Banking+Banking compound requests ($N=15$) and multi-dimensional Marketing+Marketing commercial pitches ($N=10$). Cross-domain queries combining Banking and Sales in a single user turn do not exist in the codebase evaluation files because the application routes to distinct endpoints based on `model_id` (`banking-gemma-2b` vs `sales-gemma-2b`).
- **Conjunction Frequency Distribution:** While the segmentation code supports 7 distinct conjunctions (`but`, `however`, `also`, `and`, `then`, `additionally`, `plus`), the actual compound query test set is heavily dominated by `'and'` (26 of 29 occurrences), with minimal occurrences of `'also'` (2) and `'but'` (1).

### Verified Citations
- `[CITE: Casanueva et al., 2020]`: Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). Efficient intent detection with dual sentence encoders clothes and banking domains. *arXiv preprint arXiv:2003.04807*.
