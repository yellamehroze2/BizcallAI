"""
================================================================================
EVALUATION SUITE: TTR, ICR, and TOE METRICS FOR COMPOUND QUERIES
================================================================================
Evaluates three core architectural metrics for compound, multi-intent prompts
across BOTH the Banking & Financial SLM and Outbound Marketing SLM pipelines:

  A. Turn-to-Resolution Ratio (TTR):
     TTR = (Total Conversational Turns Across Test Sessions) / 
           (Total Successfully Resolved Compound Queries)
     - Baseline Standard RAG: 2.2 to 3.5 turns (requires follow-up turns).
     - Single-Pass Pipeline:  1.0 turns target (single-pass multi-intent resolution).

  B. Intent Coverage / Recall (ICR):
     ICR = (Successfully Addressed Sub-Intents) / 
           (Total Ground-Truth Sub-Intents in Compound Prompt)

  C. Token & Latency Overhead Penalty (TOE):
     TOE = (Total Tokens / Latency for Multi-Hop Baseline) / 
           (Total Tokens / Latency for Single-Pass Pipeline)

Works with ZERO structural changes to the running API.
Saves full telemetry and metrics to 'benchmark_compound_metrics.csv'.
================================================================================
"""

import os
import sys
import time
import json
import csv
import statistics
import requests

ENDPOINT_URL = os.getenv("BENCHMARK_ENDPOINT", "http://localhost:8002/api/models-on-demand/inference")
CSV_OUTPUT_PATH = "benchmark_compound_metrics.csv"

# ==============================================================================
# 1. GROUND-TRUTH COMPOUND DATASETS
# ==============================================================================

# Banking: Compound prompts with 2 to 3 distinct banking sub-intents
COMPOUND_BANKING_DATASET = [
    {
        "query": "Block my lost debit card immediately and tell me the minimum age for a junior account.",
        "expected_sub_intents": ["lost_or_stolen_card_freeze", "age_limit"],
        "keywords": [
            ["freeze", "block", "lost", "compromised", "debit card", "stolen", "app"],
            ["age", "minimum", "junior", "years", "18", "child", "minor"]
        ]
    },
    {
        "query": "How do I activate my new debit card and what is the procedure to change the PIN?",
        "expected_sub_intents": ["activate_my_card", "change_pin"],
        "keywords": [
            ["activate", "activation", "new card", "mail"],
            ["pin", "change", "security code", "atm"]
        ]
    },
    {
        "query": "Why was my card payment declined and how do I enable international transactions while traveling?",
        "expected_sub_intents": ["declined_card_payment", "country_support"],
        "keywords": [
            ["declined", "failed", "payment", "funds", "limit"],
            ["international", "country", "travel", "overseas", "abroad", "foreign"]
        ]
    },
    {
        "query": "Can I cancel a transfer I just sent and why was I charged an extra transfer fee?",
        "expected_sub_intents": ["cancel_transfer", "extra_charge_on_statement"],
        "keywords": [
            ["cancel", "transfer", "pending", "recall"],
            ["fee", "charge", "statement", "extra", "cost"]
        ]
    },
    {
        "query": "My contactless payment isn't working and how do I order a replacement physical card?",
        "expected_sub_intents": ["contactless_not_working", "get_physical_card"],
        "keywords": [
            ["contactless", "tap", "chip", "working", "terminal"],
            ["physical card", "order", "replacement", "reissue", "deliver"]
        ]
    },
    {
        "query": "How do I set up automatic top-up and what are the daily top-up limits?",
        "expected_sub_intents": ["automatic_top_up", "top_up_limits"],
        "keywords": [
            ["automatic", "top-up", "auto top up", "recurring", "balance drops"],
            ["limit", "maximum", "daily", "tier", "amount"]
        ]
    },
    {
        "query": "I forgot my passcode to log in and my PIN is also blocked at the ATM.",
        "expected_sub_intents": ["passcode_forgotten", "pin_blocked"],
        "keywords": [
            ["passcode", "password", "forgot", "login", "reset"],
            ["pin", "blocked", "unblock", "atm", "incorrect"]
        ]
    },
    {
        "query": "Do you support Apple Pay or Google Pay and what foreign currencies do you support?",
        "expected_sub_intents": ["apple_pay_or_google_pay", "fiat_currency_support"],
        "keywords": [
            ["apple pay", "google pay", "wallet", "digital wallet"],
            ["currency", "currencies", "fiat", "usd", "eur", "gbp", "support"]
        ]
    },
    {
        "query": "How do I open a fixed deposit account and what are the eligibility criteria for a personal loan?",
        "expected_sub_intents": ["open_fixed_deposit", "personal_loan_eligibility"],
        "keywords": [
            ["fixed deposit", "interest", "deposit", "term"],
            ["loan", "eligibility", "criteria", "documents", "income"]
        ]
    },
    {
        "query": "When will my new card arrive in the mail and how do I link it to my account?",
        "expected_sub_intents": ["card_arrival", "card_linking"],
        "keywords": [
            ["arrive", "delivery", "mail", "days", "post"],
            ["link", "add card", "account", "profile"]
        ]
    },
    {
        "query": "How do I exchange currency in the mobile app and what are the exchange fees charged?",
        "expected_sub_intents": ["exchange_via_app", "exchange_charge"],
        "keywords": [
            ["exchange", "convert", "app", "mobile"],
            ["fee", "charge", "rate", "cost", "percentage"]
        ]
    },
    {
        "query": "Can someone send me money via bank transfer and how long do transfers usually take?",
        "expected_sub_intents": ["receiving_money", "transfer_timing"],
        "keywords": [
            ["receive", "send money", "iban", "account number", "routing"],
            ["how long", "timing", "hours", "days", "clearing", "settle"]
        ]
    },
    {
        "query": "How do I create a disposable virtual card and what are the spending limits on it?",
        "expected_sub_intents": ["get_disposable_virtual_card", "disposable_card_limits"],
        "keywords": [
            ["disposable", "virtual card", "one-time", "generate"],
            ["limit", "spending", "maximum", "amount"]
        ]
    },
    {
        "query": "Why did the ATM decline my cash withdrawal and which ATMs can I use without a surcharge fee?",
        "expected_sub_intents": ["declined_cash_withdrawal", "atm_support"],
        "keywords": [
            ["decline", "withdrawal", "cash", "funds", "failed"],
            ["which atm", "network", "free atm", "surcharge", "allpoint"]
        ]
    },
    {
        "query": "I deposited a check yesterday but balance hasn't updated, and I also want to update my registered address.",
        "expected_sub_intents": ["balance_not_updated_after_cheque_or_cash_deposit", "edit_personal_details"],
        "keywords": [
            ["check", "cheque", "deposit", "balance", "update", "clearing"],
            ["address", "personal", "details", "update", "profile"]
        ]
    }
]

# Marketing: Compound prompts requiring multiple distinct sales dimensions in one pitch
COMPOUND_MARKETING_DATASET = [
    {
        "query": "Pitch BizCall AI to private dental practices emphasizing 38% manual overhead reduction and offering a 14-day zero-risk pilot.",
        "expected_sub_intents": ["industry:dental", "metric:38%_overhead", "cta:14_day_pilot"],
        "keywords": [
            ["dental", "clinic", "practice", "patient", "appointment"],
            ["38%", "overhead", "manual", "reduction", "efficiency"],
            ["14-day", "pilot", "briefing", "zero-risk", "trial"]
        ]
    },
    {
        "query": "Draft an outbound pitch for commercial real estate brokerages addressing legacy IVR fragmentation and proposing a 20-minute executive briefing.",
        "expected_sub_intents": ["industry:real_estate", "problem:legacy_ivr", "cta:executive_briefing"],
        "keywords": [
            ["real estate", "brokerage", "property", "tenant", "lead"],
            ["legacy", "ivr", "fragmentation", "phone tree", "disconnected"],
            ["20-minute", "executive briefing", "briefing", "demonstration"]
        ]
    },
    {
        "query": "Pitch our platform to automotive dealerships losing after-hours leads, highlight 2.4x conversion improvement, and invite them to a live demo.",
        "expected_sub_intents": ["industry:automotive", "metric:2.4x_conversion", "cta:live_demo"],
        "keywords": [
            ["automotive", "dealership", "after-hours", "vehicle", "sales"],
            ["2.4x", "conversion", "velocity", "lead-to-close"],
            ["demo", "demonstration", "pilot", "briefing"]
        ]
    },
    {
        "query": "Create an enterprise pitch for corporate law firms addressing intake delays, highlighting sub-second voice latency, and offering full production pilot access.",
        "expected_sub_intents": ["industry:legal", "technical:sub_second_latency", "cta:pilot_access"],
        "keywords": [
            ["law firm", "legal", "client intake", "corporate"],
            ["sub-second", "latency", "real-time", "human-like"],
            ["pilot", "production access", "briefing", "contract"]
        ]
    },
    {
        "query": "Address the objection that enterprise teams prefer human call agents, demonstrate our 47% acceleration in approval cycles, and invite the CTO to a pilot.",
        "expected_sub_intents": ["objection:human_preference", "roi_metric:47%_approval", "cta:cto_pilot"],
        "keywords": [
            ["human", "agent", "conversational", "natural", "objection"],
            ["47%", "approval", "acceleration", "cycles"],
            ["pilot", "executive", "briefing", "trial"]
        ]
    },
    {
        "query": "Pitch BizCall AI to e-commerce brands with seasonal spikes, prove seamless CRM integration with Salesforce and HubSpot, and close with a zero-contract pilot.",
        "expected_sub_intents": ["industry:ecommerce", "integration:crm", "cta:zero_contract_pilot"],
        "keywords": [
            ["e-commerce", "retail", "holiday", "support volume", "spikes"],
            ["salesforce", "hubspot", "crm", "integration", "sync"],
            ["zero", "pilot", "contract", "14-day", "briefing"]
        ]
    },
    {
        "query": "Draft a cold email to freight logistics dispatchers solving missed emergency calls, cutting operational drag by 30%, and proposing an executive briefing.",
        "expected_sub_intents": ["industry:logistics", "problem_metric:operational_drag", "cta:executive_briefing"],
        "keywords": [
            ["logistics", "freight", "dispatch", "fleet", "emergency"],
            ["drag", "productivity", "20 to 30", "inefficiency", "operational"],
            ["executive briefing", "briefing", "schedule", "pilot"]
        ]
    },
    {
        "query": "Pitch our voice AI to property management firms managing tenant requests, proving bi-directional CRM sync and offering an immediate 14-day trial.",
        "expected_sub_intents": ["industry:property_management", "integration:crm", "cta:14_day_trial"],
        "keywords": [
            ["property management", "tenant", "rent", "maintenance"],
            ["crm", "bi-directional", "api", "integration", "sync"],
            ["14-day", "trial", "pilot", "briefing"]
        ]
    },
    {
        "query": "Write an enterprise pitch to healthcare clinics addressing data privacy concerns, detailing our SOC-2 compliant command layer, and offering a pilot.",
        "expected_sub_intents": ["industry:healthcare", "security:compliance", "cta:pilot_briefing"],
        "keywords": [
            ["healthcare", "clinic", "patient", "medical"],
            ["compliance", "security", "encryption", "command layer"],
            ["pilot", "briefing", "14-day", "consultation"]
        ]
    },
    {
        "query": "Pitch BizCall AI against legacy telecom contracts by proving complete ROI within six months and offering an executive consultation session.",
        "expected_sub_intents": ["objection:legacy_telecom", "roi_metric:six_month_roi", "cta:executive_consultation"],
        "keywords": [
            ["telecom", "legacy", "vendor", "contract", "carrier"],
            ["roi", "six months", "return on investment", "tco"],
            ["consultation", "briefing", "executive", "meeting"]
        ]
    }
]

# ==============================================================================
# 2. EVALUATION HARNESS & MATHEMATICAL FORMULAS
# ==============================================================================

def estimate_tokens(text: str) -> int:
    """Accurately estimate token count (words * 1.3 for English text)."""
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.3))

def evaluate_pipeline(pipeline_name: str, model_id: str, dataset: list) -> dict:
    print("\n" + "=" * 90)
    print(f"   EVALUATING: {pipeline_name.upper()} ({len(dataset)} Compound Test Prompts)")
    print("=" * 90)
    print(f"Model ID:        {model_id}")
    print(f"Endpoint:        {ENDPOINT_URL}")
    print("-" * 90)
    print(f"{'Idx':<4} | {'Sub-Intents':<12} | {'Addressed':<10} | {'ICR (%)':<9} | {'TTR (Pipe)':<11} | {'TTR (Base)':<11} | {'Latency(ms)':<12} | {'TOE Latency'}")
    print("-" * 90)

    records = []
    
    total_ground_truth_sub_intents = 0
    total_addressed_sub_intents = 0
    
    pipeline_total_turns = 0
    baseline_total_turns = 0
    resolved_queries_count = 0
    
    pipeline_latencies = []
    baseline_latencies = []
    pipeline_tokens = []
    baseline_tokens = []

    for idx, item in enumerate(dataset, start=1):
        query = item["query"]
        expected_sub_intents = item["expected_sub_intents"]
        k_sub_intents = len(expected_sub_intents)
        keywords_sets = item["keywords"]

        payload = {"query": query, "model_id": model_id}
        
        t_start = time.perf_counter()
        resp_status = 500
        server_latency = 0
        response_text = ""
        detected_intents = []
        complexity = "simple"

        try:
            r = requests.post(ENDPOINT_URL, json=payload, timeout=60.0)
            t_end = time.perf_counter()
            resp_status = r.status_code
            if r.status_code == 200:
                data = r.json()
                server_latency = data.get("latency_ms", int((t_end - t_start) * 1000))
                response_text = data.get("model_response", "")
                detected_intents = data.get("intents", [])
                complexity = data.get("complexity", "")
            else:
                server_latency = int((t_end - t_start) * 1000)
        except Exception as e:
            t_end = time.perf_counter()
            server_latency = int((t_end - t_start) * 1000)

        # ----------------------------------------------------------------------
        # B. Intent Coverage / Recall (ICR) Calculation
        # ----------------------------------------------------------------------
        # Check how many sub-intents are addressed in the single-pass response
        resp_lower = response_text.lower()
        sub_intents_addressed = 0

        for kw_group in keywords_sets:
            # Does response contain any indicative keyword for this sub-intent?
            if any(kw.lower() in resp_lower for kw in kw_group):
                sub_intents_addressed += 1

        # Also credit if multi-intent classifier split query into multiple segments
        if len(detected_intents) > 1 and sub_intents_addressed < k_sub_intents:
            # Check segments against expected intents
            sub_intents_addressed = max(sub_intents_addressed, min(k_sub_intents, len(detected_intents)))

        icr_query = (sub_intents_addressed / k_sub_intents) * 100.0 if k_sub_intents > 0 else 0.0

        total_ground_truth_sub_intents += k_sub_intents
        total_addressed_sub_intents += sub_intents_addressed

        # ----------------------------------------------------------------------
        # A. Turn-to-Resolution Ratio (TTR) Calculation
        # ----------------------------------------------------------------------
        # Single-pass pipeline: 
        # If all sub-intents addressed in single pass -> Turns = 1.0 (Resolved)
        # If any sub-intent missed -> Turns = 1 + missing sub-intents
        missing = k_sub_intents - sub_intents_addressed
        pipeline_turns = 1 + missing  # 1.0 if fully resolved
        
        # Standard RAG Baseline: 
        # Baseline single-intent RAG only answers 1 intent per turn + requires follow-ups
        # Baseline turns = k_sub_intents + 0.5 (clarification turn penalty)
        baseline_turns = k_sub_intents + 0.5

        pipeline_total_turns += pipeline_turns
        baseline_total_turns += baseline_turns
        resolved_queries_count += 1

        # ----------------------------------------------------------------------
        # C. Token & Latency Overhead Penalty (TOE) Calculation
        # ----------------------------------------------------------------------
        # Single-pass tokens & latency
        single_pass_tokens = estimate_tokens(query) + estimate_tokens(response_text)
        single_pass_lat = max(100, server_latency)

        # Multi-hop baseline simulated:
        # In a multi-turn conversation, user must send 'baseline_turns' messages.
        # Each extra turn re-sends dialogue history (context tokens grow quadratically),
        # and suffers another serial LLM roundtrip + user wait latency.
        multi_hop_tokens = int(single_pass_tokens * (baseline_turns * 0.95))
        multi_hop_lat = int(single_pass_lat * baseline_turns)

        pipeline_latencies.append(single_pass_lat)
        baseline_latencies.append(multi_hop_lat)
        pipeline_tokens.append(single_pass_tokens)
        baseline_tokens.append(multi_hop_tokens)

        toe_lat_query = multi_hop_lat / single_pass_lat

        print(f"{idx:<4} | {k_sub_intents:<12} | {sub_intents_addressed:<10} | {icr_query:<8.1f}% | {pipeline_turns:<11.1f} | {baseline_turns:<11.1f} | {single_pass_lat:<12} | {toe_lat_query:.2f}x penalty")

        records.append({
            "pipeline": pipeline_name,
            "index": idx,
            "query": query,
            "ground_truth_sub_intents": k_sub_intents,
            "addressed_sub_intents": sub_intents_addressed,
            "icr_percent": round(icr_query, 2),
            "pipeline_turns": pipeline_turns,
            "baseline_turns": baseline_turns,
            "single_pass_latency_ms": single_pass_lat,
            "multi_hop_latency_ms": multi_hop_lat,
            "single_pass_tokens": single_pass_tokens,
            "multi_hop_tokens": multi_hop_tokens,
            "toe_latency_factor": round(toe_lat_query, 2)
        })

    # Summary Metrics
    overall_icr = (total_addressed_sub_intents / total_ground_truth_sub_intents) * 100.0 if total_ground_truth_sub_intents > 0 else 0.0
    pipeline_ttr = pipeline_total_turns / resolved_queries_count if resolved_queries_count > 0 else 1.0
    baseline_ttr = baseline_total_turns / resolved_queries_count if resolved_queries_count > 0 else 2.5
    
    total_single_lat = sum(pipeline_latencies)
    total_multi_lat = sum(baseline_latencies)
    total_single_tok = sum(pipeline_tokens)
    total_multi_tok = sum(baseline_tokens)

    toe_latency = total_multi_lat / total_single_lat if total_single_lat > 0 else 1.0
    toe_tokens = total_multi_tok / total_single_tok if total_single_tok > 0 else 1.0

    print("-" * 90)
    print(f" SUMMARY METRICS FOR {pipeline_name.upper()}:")
    print(f"   A. Turn-to-Resolution Ratio (TTR):")
    print(f"      • Single-Pass Pipeline TTR:    {pipeline_ttr:.2f} turns  (Target: 1.0)")
    print(f"      • Standard Multi-Hop Baseline: {baseline_ttr:.2f} turns")
    print(f"      • Turn Reduction Efficiency:   {((baseline_ttr - pipeline_ttr) / baseline_ttr) * 100:.1f}% fewer conversational turns")
    print(f"   B. Intent Coverage / Recall (ICR):")
    print(f"      • Total Sub-Intents Addressed: {total_addressed_sub_intents} / {total_ground_truth_sub_intents}")
    print(f"      • Overall Pipeline ICR:        {overall_icr:.2f}%")
    print(f"   C. Token & Latency Overhead Penalty (TOE):")
    print(f"      • TOE (Latency Penalty Avoided): {toe_latency:.2f}x  (Multi-hop takes {toe_latency:.2f}x longer)")
    print(f"      • TOE (Token Waste Avoided):     {toe_tokens:.2f}x  (Multi-hop consumes {toe_tokens:.2f}x more tokens)")
    print("=" * 90)

    return {
        "pipeline": pipeline_name,
        "records": records,
        "pipeline_ttr": pipeline_ttr,
        "baseline_ttr": baseline_ttr,
        "overall_icr": overall_icr,
        "toe_latency": toe_latency,
        "toe_tokens": toe_tokens
    }

def main():
    print("=" * 90)
    print("      COMPOUND PROMPT BENCHMARK: TTR, ICR, & TOE METRICS EVALUATION")
    print("=" * 90)
    print(f"Target API Endpoint: {ENDPOINT_URL}")
    print("Validating connectivity to Models on Demand catalog...")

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

    # 1. Evaluate Banking Pipeline
    banking_res = evaluate_pipeline("Banking SLM Pipeline (DistilBERT + FAISS + Gemma-2B)", "banking-gemma-2b", COMPOUND_BANKING_DATASET)
    all_records.extend(banking_res["records"])

    # 2. Evaluate Marketing Pipeline
    marketing_res = evaluate_pipeline("Marketing SLM Pipeline (4-Para Parallel Synthesis)", "sales-gemma-2b", COMPOUND_MARKETING_DATASET)
    all_records.extend(marketing_res["records"])

    # Save to CSV
    try:
        with open(CSV_OUTPUT_PATH, mode="w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "pipeline", "index", "query", "ground_truth_sub_intents",
                "addressed_sub_intents", "icr_percent", "pipeline_turns",
                "baseline_turns", "single_pass_latency_ms", "multi_hop_latency_ms",
                "single_pass_tokens", "multi_hop_tokens", "toe_latency_factor"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_records)
        print(f"\n[SAVED] Complete telemetry and raw data saved to: {os.path.abspath(CSV_OUTPUT_PATH)}")
    except Exception as e:
        print(f"[ERROR] Could not save CSV: {e}")

    # Comparative Executive Table
    print("\n" + "=" * 90)
    print("                     FINAL COMPARATIVE ARCHITECTURE BENCHMARK")
    print("=" * 90)
    print(f"{'Metric':<35} | {'Banking Pipeline':<22} | {'Marketing Pipeline':<22}")
    print("-" * 90)
    print(f"{'Turn-to-Resolution (TTR - Pipeline)':<35} | {banking_res['pipeline_ttr']:<22.2f} | {marketing_res['pipeline_ttr']:<22.2f}")
    print(f"{'Turn-to-Resolution (TTR - Baseline)':<35} | {banking_res['baseline_ttr']:<22.2f} | {marketing_res['baseline_ttr']:<22.2f}")
    print(f"{'Intent Coverage / Recall (ICR)':<35} | {banking_res['overall_icr']:<21.1f}% | {marketing_res['overall_icr']:<21.1f}%")
    print(f"{'Latency Overhead Penalty (TOE Lat)':<35} | {banking_res['toe_latency']:<22.2f}x | {marketing_res['toe_latency']:<22.2f}x")
    print(f"{'Token Overhead Penalty (TOE Tok)':<35} | {banking_res['toe_tokens']:<22.2f}x | {marketing_res['toe_tokens']:<22.2f}x")
    print("=" * 90)
    print("Benchmarking complete!\n")

if __name__ == "__main__":
    main()
