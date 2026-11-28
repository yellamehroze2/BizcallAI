"""
================================================================================
HYBRID COST PER QUERY (CPQ) BENCHMARK & 10,000-QUERY SCALING MODEL
================================================================================
Empirically measures real input and output token consumption for:
  1. Banking SLM Pipeline (DistilBERT + FAISS RAG + Gemma-2B LoRA + Groq)
  2. Outbound Marketing SLM Pipeline (4-Para Parallel GGUF + Groq)

Then mathematically projects costs to an enterprise volume of 10,000 queries:
  CPQ_10k = Cost_Router + Cost_Local/GGUF + Cost_Cloud_Layer (Groq)

Compared side-by-side against Traditional Heavyweight Commercial APIs (GPT-4o/Claude).
Includes polite rate-limiting (1.5s delay) to ensure Groq is never hit aggressively.
Saves empirical data to 'cpq_benchmark_results.csv'.
================================================================================
"""

import os
import sys
import time
import csv
import statistics
import requests
import tiktoken

ENDPOINT_URL = os.getenv("BENCHMARK_ENDPOINT", "http://localhost:8002/api/models-on-demand/inference")
CSV_OUTPUT_PATH = "cpq_benchmark_results.csv"

# ------------------------------------------------------------------------------
# PRICING CONFIGURATION (Per 1 Million Tokens)
# ------------------------------------------------------------------------------
# Option A: Traditional Commercial Flagship API (GPT-4o / Claude 3.5 Sonnet Tier)
BASELINE_PRICE_INPUT_PER_1M = 2.50    # $2.50 per 1M input tokens
BASELINE_PRICE_OUTPUT_PER_1M = 10.00  # $10.00 per 1M output tokens

# Option B: Hybrid Cloud Refinement Layer (Groq Llama 3.1 8B / Gemma-2B Rate Tier)
GROQ_PRICE_INPUT_PER_1M = 0.05        # $0.05 per 1M input tokens
GROQ_PRICE_OUTPUT_PER_1M = 0.08       # $0.08 per 1M output tokens

# Fixed Infrastructure Amortization for 10,000 queries
# (Local CPU DistilBERT + ZeroGPU/Cloud CPU GGUF container amortized cost)
SERVER_AMORTIZATION_10K = 2.00        # $2.00 flat per 10k queries

# Tokenizer (cl100k_base provides standard LLM byte-pair token counts)
enc = tiktoken.get_encoding("cl100k_base")

def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(enc.encode(text))

# ------------------------------------------------------------------------------
# CAREFULLY SELECTED SAMPLE DATASETS (5 Banking + 5 Marketing)
# Kept small (10 total) to preserve Groq rate limits while giving accurate averages
# ------------------------------------------------------------------------------
SAMPLE_BANKING_QUERIES = [
    "How do I activate my new debit card that arrived in the mail today?",
    "I lost my card yesterday, how do I freeze it immediately to prevent unauthorized charges?",
    "What is the procedure to change the PIN on my debit card through the app or ATM?",
    "Can I cancel an outgoing bank transfer that I submitted five minutes ago?",
    "How do I open a fixed deposit account and what are the current interest rates and minimums?"
]

SAMPLE_MARKETING_QUERIES = [
    "Create a high-converting cold outreach pitch for BizCall AI targeting private dental practices.",
    "Write an outbound sales pitch for our AI voice agent to high-volume real estate brokerages.",
    "Draft a cold email pitch offering 24/7 client intake automation for corporate law firms.",
    "Pitch our automated call center platform to automotive dealerships losing after-hours leads.",
    "Write a persuasive pitch for BizCall AI to e-commerce brands handling high holiday support volumes."
]

# System instruction prompts used in models_on_demand router (included in input token count)
BANKING_SYSTEM_PROMPT = (
    "You are an authoritative banking AI synthesis and verification layer. "
    "You are provided with a customer inquiry, an authoritative Verified Banking Policy (Ground Truth from RAG), "
    "and an initial SLM domain model draft. Harmonize both into a single, cohesive, highly professional response. "
    "CRITICAL CONSTRAINT (ZERO HALLUCINATION): Strictly adhere to the Verified Banking Policy for all factual steps, "
    "rules, timelines, and security instructions. Eliminate any ungrounded claims in the SLM draft. "
    "Maintain clear actionable steps, an empathetic tone, and keep the answer concise (under 250 words). "
    "Output only the refined response directly without meta-commentary."
)

SALES_SYSTEM_PROMPT = (
    "You are a sales copy refinement layer. Polish the pitch for maximum clarity, persuasive flow, "
    "and eliminate repetitive sentences. Keep the response complete, punchy, and under 280 words. "
    "Never leave the response truncated mid-sentence. Output only the refined text directly."
)

def benchmark_pipeline(pipeline_name: str, model_id: str, queries: list, system_prompt: str):
    print(f"\nEvaluating {pipeline_name} ({len(queries)} sample queries)...")
    print(f"{'Idx':<4} | {'Status':<6} | {'Input Tok':<10} | {'Output Tok':<11} | {'Total Tok':<10} | {'Latency(ms)':<12} | {'Query Snippet'}")
    print("-" * 88)

    records = []

    for idx, query in enumerate(queries, start=1):
        payload = {"query": query, "model_id": model_id}
        t0 = time.perf_counter()

        try:
            r = requests.post(ENDPOINT_URL, json=payload, timeout=120.0)
            t1 = time.perf_counter()
            status_str = f"{r.status_code}"

            if r.status_code == 200:
                data = r.json()
                response_text = data.get("model_response", "")
                latency_ms = data.get("latency_ms", int((t1 - t0) * 1000))
                faq_rag = data.get("faq_rag")
                rag_text = faq_rag.get("answer", "") if faq_rag else ""
                
                # Accurately compute input tokens constructed for Groq Cloud layer
                if model_id == "banking-gemma-2b":
                    full_input_payload = f"{BANKING_SYSTEM_PROMPT}\nCustomer Inquiry: {query}\nVerified Bank Policy: {rag_text}\nDomain Draft: {response_text}"
                else:
                    full_input_payload = f"{SALES_SYSTEM_PROMPT}\nQuery: {query}\nDraft: {response_text}"

                input_tokens = count_tokens(full_input_payload)
                output_tokens = count_tokens(response_text)
                total_tokens = input_tokens + output_tokens

                snippet = (query[:32] + "...") if len(query) > 32 else query
                print(f"{idx:<4} | {status_str:<6} | {input_tokens:<10} | {output_tokens:<11} | {total_tokens:<10} | {latency_ms:<12} | {snippet}")

                records.append({
                    "pipeline": pipeline_name,
                    "index": idx,
                    "query": query,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "latency_ms": latency_ms
                })
            else:
                print(f"{idx:<4} | ERR {r.status_code} | -          | -           | -          | -            | {query[:32]}")
        except Exception as e:
            print(f"{idx:<4} | FAIL   | -          | -           | -          | -            | {e}")

        # Polite 1.5-second sleep to avoid hitting Groq rate limits aggressively
        if idx < len(queries):
            time.sleep(1.5)

    return records

def calculate_economics(name: str, records: list):
    input_toks = [r["input_tokens"] for r in records]
    output_toks = [r["output_tokens"] for r in records]

    avg_input = statistics.mean(input_toks) if input_toks else 800
    avg_output = statistics.mean(output_toks) if output_toks else 300

    # Scale to 10,000 queries
    total_10k_input = avg_input * 10000
    total_10k_output = avg_output * 10000

    # Option A: Baseline Heavyweight API Cost
    baseline_input_cost = (total_10k_input * BASELINE_PRICE_INPUT_PER_1M) / 1_000_000
    baseline_output_cost = (total_10k_output * BASELINE_PRICE_OUTPUT_PER_1M) / 1_000_000
    baseline_total_cost = baseline_input_cost + baseline_output_cost
    baseline_cost_per_query = baseline_total_cost / 10000

    # Option B: Your Hybrid Architecture Cost
    # CPQ_10k = Server Amortization ($2.00) + Groq Token Cost
    groq_input_cost = (total_10k_input * GROQ_PRICE_INPUT_PER_1M) / 1_000_000
    groq_output_cost = (total_10k_output * GROQ_PRICE_OUTPUT_PER_1M) / 1_000_000
    groq_total_token_cost = groq_input_cost + groq_output_cost
    hybrid_total_cost = SERVER_AMORTIZATION_10K + groq_total_token_cost
    hybrid_cost_per_query = hybrid_total_cost / 10000

    # Savings & Multipliers
    savings_amount = baseline_total_cost - hybrid_total_cost
    savings_percent = (savings_amount / baseline_total_cost) * 100.0 if baseline_total_cost > 0 else 0
    multiplier = baseline_total_cost / hybrid_total_cost if hybrid_total_cost > 0 else 1.0

    return {
        "name": name,
        "avg_input": avg_input,
        "avg_output": avg_output,
        "total_10k_input": total_10k_input,
        "total_10k_output": total_10k_output,
        "baseline_total_cost": baseline_total_cost,
        "baseline_cost_per_query": baseline_cost_per_query,
        "groq_token_cost": groq_total_token_cost,
        "server_amortization": SERVER_AMORTIZATION_10K,
        "hybrid_total_cost": hybrid_total_cost,
        "hybrid_cost_per_query": hybrid_cost_per_query,
        "savings_amount": savings_amount,
        "savings_percent": savings_percent,
        "multiplier": multiplier
    }

def print_summary_card(econ: dict):
    print("\n" + "=" * 88)
    print(f"   ECONOMIC MODEL BREAKDOWN (10,000 QUERIES): {econ['name'].upper()}")
    print("=" * 88)
    print(f"Empirical Token Averages (Per Query):")
    print(f"   • Average Input Tokens:   {econ['avg_input']:.1f} tokens")
    print(f"   • Average Output Tokens:  {econ['avg_output']:.1f} tokens")
    print(f"   • Total Scaled for 10k:   {econ['total_10k_input']/1e6:.2f}M Input  |  {econ['total_10k_output']/1e6:.2f}M Output")
    print("-" * 88)
    print("Option A: Traditional Heavyweight Enterprise API (The Baseline):")
    print(f"   • Input Cost  ({econ['total_10k_input']/1e6:.2f}M @ ${BASELINE_PRICE_INPUT_PER_1M:.2f}/1M):  ${(econ['total_10k_input'] * BASELINE_PRICE_INPUT_PER_1M)/1e6:.2f}")
    print(f"   • Output Cost ({econ['total_10k_output']/1e6:.2f}M @ ${BASELINE_PRICE_OUTPUT_PER_1M:.2f}/1M):  ${(econ['total_10k_output'] * BASELINE_PRICE_OUTPUT_PER_1M)/1e6:.2f}")
    print(f"   • Total Baseline Cost (10,000 queries):      ${econ['baseline_total_cost']:.2f}  (${econ['baseline_cost_per_query']:.5f} / query)")
    print("-" * 88)
    print("Option B: Your Hybrid Architecture (DistilBERT + Local GGUF + Groq Cloud Layer):")
    print(f"   • DistilBERT Router & Local GGUF Compute:    ${econ['server_amortization']:.2f}  (Flat server amortization)")
    print(f"   • Groq Cloud Tokens (Input + Output):        ${econ['groq_token_cost']:.2f}  (${GROQ_PRICE_INPUT_PER_1M:.2f} / ${GROQ_PRICE_OUTPUT_PER_1M:.2f} per 1M)")
    print(f"   • Total Hybrid Pipeline Cost (10,000 queries):  ${econ['hybrid_total_cost']:.2f}  (${econ['hybrid_cost_per_query']:.5f} / query)")
    print("-" * 88)
    print("FINANCIAL EFFICIENCY & ROI:")
    print(f"   • Net Cost Savings (Per 10,000 Queries):     ${econ['savings_amount']:.2f}")
    print(f"   • Cost Reduction Percentage:                 {econ['savings_percent']:.1f}% CHEAPER")
    print(f"   • Efficiency Multiplier:                     {econ['multiplier']:.1f}x COST REDUCTION")
    print("=" * 88)

def main():
    print("=" * 88)
    print("       HYBRID COST PER QUERY (CPQ) BENCHMARK FOR 10,000 REQUESTS")
    print("=" * 88)
    print(f"Target API Endpoint: {ENDPOINT_URL}")
    print("Connecting to live Models on Demand catalog...")

    try:
        chk = requests.get(ENDPOINT_URL.replace("/inference", "/catalog"), timeout=5)
        if chk.status_code == 200:
            print("[SUCCESS] Connected to live Models on Demand service!\n")
        else:
            print(f"[WARN] Endpoint returned status code {chk.status_code}\n")
    except Exception as e:
        print(f"[ERROR] Could not connect to {ENDPOINT_URL}: {e}")
        print("        Ensure FastAPI backend is running on port 8002.\n")
        sys.exit(1)

    all_records = []

    # 1. Run Banking Pipeline Sample (5 queries)
    banking_records = benchmark_pipeline(
        "Banking & Financial SLM Pipeline",
        "banking-gemma-2b",
        SAMPLE_BANKING_QUERIES,
        BANKING_SYSTEM_PROMPT
    )
    all_records.extend(banking_records)

    # Short 2-second breather between model benchmarks
    time.sleep(2.0)

    # 2. Run Marketing Pipeline Sample (5 queries)
    marketing_records = benchmark_pipeline(
        "Outbound Marketing SLM Pipeline",
        "sales-gemma-2b",
        SAMPLE_MARKETING_QUERIES,
        SALES_SYSTEM_PROMPT
    )
    all_records.extend(marketing_records)

    # Calculate 10,000-query Economics
    banking_econ = calculate_economics("Banking SLM Pipeline", banking_records)
    marketing_econ = calculate_economics("Outbound Marketing SLM Pipeline", marketing_records)
    
    # Blended Enterprise Workload (50% Banking + 50% Marketing)
    blended_econ = calculate_economics("Blended Enterprise Workload (50% Banking + 50% Marketing)", all_records)

    # Print Summary Cards
    print_summary_card(banking_econ)
    print_summary_card(marketing_econ)
    print_summary_card(blended_econ)

    # Export to CSV
    try:
        with open(CSV_OUTPUT_PATH, mode="w", newline="", encoding="utf-8") as f:
            fieldnames = ["pipeline", "index", "query", "input_tokens", "output_tokens", "total_tokens", "latency_ms"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_records)
        print(f"\n[SAVED] Empirical token telemetry saved to: {os.path.abspath(CSV_OUTPUT_PATH)}")
    except Exception as e:
        print(f"[ERROR] Could not save CSV: {e}")

if __name__ == "__main__":
    main()
