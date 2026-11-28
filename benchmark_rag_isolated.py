"""
================================================================================
ISOLATED PRE-LLM BENCHMARK: Intent Detection & Semantic FAISS Vector RAG
================================================================================
Measures isolated latencies BEFORE any Large/Small Language Model is called:
1. Intent Latency (ms):   DistilBERT Multi-Intent Tokenization & Classification
2. RAG Latency (ms):      SentenceTransformer Embedding + FAISS L2 Vector Search
3. Total Pre-LLM (ms):    Combined preprocessing & ground-truth retrieval time

Dataset: 50 realistic customer queries perfectly aligned with the 77 Banking FAQs.
Output:  Live terminal metrics + saves to 'benchmark_results_rag_isolated.csv'
================================================================================
"""

import sys
import os
import time
import statistics
import csv

# ---------------------------------------------------------------------------
# Setup Environment & Paths (Ensures local models load seamlessly)
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
API_DIR = os.path.join(ROOT_DIR, "api")
INTENT_MODEL_DIR = os.path.join(ROOT_DIR, "intent_detection_model")

# Inject paths
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, API_DIR)
os.environ["INTENT_MODEL_PATH"] = INTENT_MODEL_DIR

# Import local Intent Detector and FAISS Engine
from faq_engine.faiss_search import search_faq, reload_index
from api.services.intent_detector import load_intent_model, predict_multiple_intents

CSV_OUTPUT_PATH = "benchmark_results_rag_isolated.csv"

# ---------------------------------------------------------------------------
# 50 Curated Queries Aligned with the 77 Banking & Fintech Knowledge Base
# ---------------------------------------------------------------------------
TEST_QUERIES_RAG = [
    # Card Operations (1-10)
    "How do I activate my new debit card that arrived in the mail?",
    "I lost my debit card yesterday, how do I freeze it immediately?",
    "What is the procedure to change the PIN on my card?",
    "My card PIN is blocked after three incorrect attempts, how do I unblock it?",
    "Why was my card payment declined at the supermarket register?",
    "My contactless tap-to-pay feature is not working on my card.",
    "My debit card is about to expire at the end of this month, what should I do?",
    "When will my replacement physical card arrive by post?",
    "How can I generate a disposable virtual card for secure online shopping?",
    "Do you issue Visa or Mastercard for primary accounts?",

    # Transfers & Payments (11-20)
    "Can I cancel a bank transfer that I submitted just a few minutes ago?",
    "How long do standard bank transfers take to clear and reflect in the account?",
    "Why was I charged an extra transfer fee on my recent transaction?",
    "How can someone transfer money into my account using my IBAN or routing number?",
    "My incoming bank transfer has not updated or shown up in my balance yet.",
    "Why is my outgoing transfer still marked as pending after two days?",
    "Do you support Apple Pay and Google Pay digital wallet integrations?",
    "How do I dispute an extra unauthorized charge appearing on my monthly statement?",
    "Why is my recent card payment still showing as a pending authorization?",
    "What are the daily spending limits on my disposable virtual cards?",

    # Account Balances & Top-Ups (21-30)
    "How do I set up automatic top-up when my balance drops below twenty dollars?",
    "I deposited a check yesterday but my account balance has not updated yet.",
    "Can I deposit cash or physical checks directly at an in-network ATM?",
    "Why did my recent card top-up transaction fail to process?",
    "What are the maximum daily and monthly top-up limits for my tier?",
    "Why was my top-up transaction reversed or reverted back to my funding bank?",
    "How do I add money to my account using another debit card?",
    "Do you charge any processing fees for topping up via bank transfer?",
    "What is the fee percentage for topping up funds using an external card?",
    "How do I update my registered personal information, phone number, and address?",

    # ATM, Currencies & Exchange (31-40)
    "Which ATMs can I use without paying an out-of-network surcharge fee?",
    "Why did the ATM decline my cash withdrawal attempt today?",
    "Why is my ATM cash withdrawal still listed as a pending transaction?",
    "What foreign fiat currencies and card types do you currently support?",
    "What is your current foreign exchange rate for converting USD to EUR?",
    "What fees do you charge for currency exchange transactions?",
    "How do I convert currency directly inside the mobile banking app?",
    "In which countries can I use my card for purchases while traveling?",
    "Where and which merchant terminals accept my card internationally?",
    "Can I order a spare backup physical card to keep at home?",

    # Security, ID Verification & Loans (41-50)
    "I forgot my mobile banking passcode and need to regain access to my account.",
    "How do I complete and submit my identity verification documents?",
    "Why do I need to verify my identity with a photo ID and proof of address?",
    "What is the minimum age requirement to open an independent checking account?",
    "What are the eligibility criteria and documents required for a personal loan?",
    "How do I open a fixed deposit account and what are the current interest rates?",
    "How can someone outside the country send money directly to my account?",
    "My virtual card is being declined on subscription websites, how do I fix this?",
    "How do I link an external debit card to my primary checking account?",
    "What should I do if I suspect an unauthorized transaction on my bank statement?"
]

def run_isolated_benchmark():
    print("=" * 85)
    print("      ISOLATED PRE-LLM BENCHMARK: INTENT DETECTOR & FAISS RAG (50 QUERIES)")
    print("=" * 85)
    print(f"Total Queries:     {len(TEST_QUERIES_RAG)}")
    print(f"Target Intent Model: DistilBERT ({INTENT_MODEL_DIR})")
    print(f"Target RAG Model:    SentenceTransformer (all-MiniLM-L6-v2) + FAISS (77 FAQs)")
    print(f"CSV Report:          {CSV_OUTPUT_PATH}")
    print("=" * 85)

    # Pre-warm models so disk loading doesn't skew benchmark latency
    print("\n[WARMUP] Loading DistilBERT & FAISS into memory...")
    try:
        # Ensure working dir is api for relative imports inside intent detector
        orig_cwd = os.getcwd()
        os.chdir(API_DIR)
        load_intent_model(INTENT_MODEL_DIR)
        predict_multiple_intents("warmup test query")
        search_faq("warmup test query")
        os.chdir(orig_cwd)
        print("[SUCCESS] Models warmed up in RAM. Ready for high-resolution timing!\n")
    except Exception as e:
        print(f"[ERROR during warmup]: {e}")
        return

    results = []
    intent_latencies = []
    rag_latencies = []
    total_latencies = []
    rag_hits = 0

    print(f"{'Idx':<4} | {'Total(ms)':<10} | {'Intent(ms)':<11} | {'RAG(ms)':<9} | {'Match?':<7} | {'Conf':<6} | {'Query Snippet'}")
    print("-" * 85)

    for idx, query in enumerate(TEST_QUERIES_RAG, start=1):
        orig_cwd = os.getcwd()
        os.chdir(API_DIR)

        # 1. Measure Isolated Intent Detection
        t0_intent = time.perf_counter()
        try:
            intent_res, complexity = predict_multiple_intents(query)
            t1_intent = time.perf_counter()
            intent_ms = round((t1_intent - t0_intent) * 1000, 2)
            
            # Extract primary detected intent
            detected_intent = "N/A"
            if intent_res and isinstance(intent_res, list):
                first_seg = intent_res[0]
                intents_list = first_seg.get("intents", [])
                if intents_list:
                    detected_intent = intents_list[0].get("intent", "N/A")
        except Exception as e:
            t1_intent = time.perf_counter()
            intent_ms = round((t1_intent - t0_intent) * 1000, 2)
            detected_intent = "ERROR"
            complexity = "N/A"

        # 2. Measure Isolated FAISS Semantic RAG Search
        t0_rag = time.perf_counter()
        try:
            faq_res = search_faq(query)
            t1_rag = time.perf_counter()
            rag_ms = round((t1_rag - t0_rag) * 1000, 2)
        except Exception as e:
            t1_rag = time.perf_counter()
            rag_ms = round((t1_rag - t0_rag) * 1000, 2)
            faq_res = None

        os.chdir(orig_cwd)

        # 3. Calculate Combined Latency
        total_ms = round(intent_ms + rag_ms, 2)

        # Process RAG Match Info
        if faq_res and faq_res.get("answer"):
            is_hit = "HIT"
            rag_hits += 1
            rag_intent = faq_res.get("intent", "")
            rag_conf = round(float(faq_res.get("confidence", 0)), 3)
            priority = faq_res.get("priority", "N/A")
        else:
            is_hit = "MISS"
            rag_intent = "None"
            rag_conf = 0.0
            priority = "N/A"

        intent_latencies.append(intent_ms)
        rag_latencies.append(rag_ms)
        total_latencies.append(total_ms)

        # Print live row
        snippet = (query[:32] + "...") if len(query) > 32 else query
        print(f"{idx:<4} | {total_ms:<10.1f} | {intent_ms:<11.1f} | {rag_ms:<9.1f} | {is_hit:<7} | {rag_conf:<6.3f} | {snippet}")

        # Record data
        results.append({
            "index": idx,
            "query": query,
            "total_pre_llm_ms": total_ms,
            "intent_latency_ms": intent_ms,
            "rag_latency_ms": rag_ms,
            "rag_status": is_hit,
            "rag_matched_intent": rag_intent,
            "rag_confidence": rag_conf,
            "detected_intent": detected_intent,
            "complexity": complexity,
            "priority": priority
        })

    # Save to CSV
    try:
        with open(CSV_OUTPUT_PATH, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "index", "query", "total_pre_llm_ms", "intent_latency_ms",
                "rag_latency_ms", "rag_status", "rag_matched_intent",
                "rag_confidence", "detected_intent", "complexity", "priority"
            ])
            writer.writeheader()
            writer.writerows(results)
        print(f"\n[SAVED] Benchmark raw data saved to: {os.path.abspath(CSV_OUTPUT_PATH)}")
    except Exception as e:
        print(f"[ERROR] Could not save CSV: {e}")

    # Summary Statistics
    print("\n" + "=" * 85)
    print("                    ISOLATED PRE-LLM BENCHMARK SUMMARY (50 QUERIES)")
    print("=" * 85)
    print(f"RAG Retrieval Hit Rate:      {rag_hits} / {len(TEST_QUERIES_RAG)} ({(rag_hits / len(TEST_QUERIES_RAG)) * 100:.1f}%)")
    print("-" * 85)

    def print_metric_stats(name, data):
        mean_val = statistics.mean(data)
        med_val = statistics.median(data)
        min_val = min(data)
        max_val = max(data)
        s_data = sorted(data)
        p90 = s_data[int(0.90 * len(data))]
        p95 = s_data[int(0.95 * len(data))]
        p99 = s_data[int(0.99 * len(data))]
        print(f"{name}:")
        print(f"   • Average (Mean):        {mean_val:.2f} ms")
        print(f"   • Median (P50):          {med_val:.2f} ms")
        print(f"   • Minimum:               {min_val:.2f} ms")
        print(f"   • Maximum:               {max_val:.2f} ms")
        print(f"   • 90th Percentile (P90): {p90:.2f} ms")
        print(f"   • 95th Percentile (P95): {p95:.2f} ms")
        print(f"   • 99th Percentile (P99): {p99:.2f} ms")
        print("-" * 85)

    print_metric_stats("1. ISOLATED RAG RETRIEVAL (FAISS Search + all-MiniLM-L6-v2)", rag_latencies)
    print_metric_stats("2. ISOLATED INTENT CLASSIFICATION (DistilBERT Forward Pass)", intent_latencies)
    print_metric_stats("3. COMBINED PRE-LLM PIPELINE (Intent + FAISS RAG Combined)", total_latencies)
    print("=" * 85)

if __name__ == "__main__":
    run_isolated_benchmark()
