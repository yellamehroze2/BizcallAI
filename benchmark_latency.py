"""
================================================================================
TEMPORARY BENCHMARK SCRIPT: End-to-End Latency Measurement (SLM On Demand)
================================================================================
Measures both:
1. Client-Side Latency (ms): Total roundtrip time using Python's time.perf_counter()
2. Server-Side Telemetry (ms): Exact internal pipeline latency reported in "latency_ms"

Outputs live console logs + saves detailed results to 'benchmark_results.csv'
================================================================================
"""

import time
import requests
import statistics
import csv
import sys
import os

# Configuration
ENDPOINT_URL = os.getenv("BENCHMARK_ENDPOINT", "http://localhost:8002/api/models-on-demand/inference")
MODEL_ID = os.getenv("BENCHMARK_MODEL", "sales-gemma-2b")  # or "sales-gemma-2b"
CSV_OUTPUT_PATH = "benchmark_results.csv"

# 100 Diverse, Realistic Test Queries
TEST_QUERIES = [
    # Card Management & Security (1-15)
    "How do I freeze my debit card immediately after suspicious activity?",
    "I lost my credit card while traveling abroad, how can I request an emergency replacement?",
    "What is the procedure to change the PIN on my debit card?",
    "Can I temporarily increase my daily ATM withdrawal limit?",
    "Why was my card declined when making an online purchase?",
    "How do I activate my newly issued contactless chip card?",
    "Can I enable international transactions on my credit card through the app?",
    "What should I do if the ATM swallowed my debit card?",
    "How do I report a stolen credit card over the weekend?",
    "Can I set custom spending limits on supplementary cards for my children?",
    "How long does it take for a replacement debit card to arrive by mail?",
    "Is there a fee for requesting an expedited replacement card?",
    "How can I generate a virtual card number for one-time online shopping?",
    "Can I lock my card for online payments while keeping in-store purchases enabled?",
    "How do I dispute a double charge that appeared on my monthly card statement?",

    # Accounts & Balances (16-30)
    "What is my current available balance and ledger balance?",
    "How do I open a high-yield savings account online?",
    "What are the minimum daily balance requirements to waive the monthly maintenance fee?",
    "How do I set up recurring automatic deposits from my checking account to savings?",
    "What documents are needed to open a joint bank account?",
    "How can I download my bank statements for the last six months as a PDF?",
    "Can I close an unused checking account online without visiting a branch?",
    "What is the difference between an available balance and a pending transaction?",
    "How do I update my registered residential address and phone number?",
    "Why did I get charged an overdraft fee if I had overdraft protection enabled?",
    "Can I open a custodial savings account for a minor?",
    "How do I link an external bank account to transfer funds?",
    "What is the daily cutoff time for deposits to reflect on the same business day?",
    "How do I set up balance alerts via SMS or push notifications?",
    "Can I switch my checking account to a student checking account?",

    # Transfers, Payments & Wires (31-45)
    "What is the maximum limit for domestic wire transfers per day?",
    "How do I initiate an international wire transfer using a SWIFT code?",
    "How long does an ACH transfer take to settle between two different banks?",
    "Can I schedule a future-dated bill payment through online banking?",
    "What information do I need to receive funds via direct deposit?",
    "Can I cancel a scheduled recurring transfer that hasn't processed yet?",
    "Are there any fees for sending money via peer-to-peer instant transfers?",
    "How do I verify micro-deposits sent to an external linked account?",
    "Why is my incoming wire transfer still pending after 48 hours?",
    "What is the daily limit for mobile check deposits?",
    "How do I endorse the back of a check for mobile deposit?",
    "Can I send an international wire in foreign currency or only in USD?",
    "How do I request a formal proof of transfer or wire confirmation receipt?",
    "Can I set up automatic utility bill payments using my routing and account number?",
    "How do I dispute an unauthorized peer-to-peer payment transfer?",

    # Loans, Mortgages & Credit (46-60)
    "What are the eligibility requirements and minimum credit score for a personal loan?",
    "What is the current interest rate and APR for a 30-year fixed mortgage?",
    "How do I apply for a home equity line of credit (HELOC)?",
    "Can I make extra principal payments on my auto loan without paying a prepayment penalty?",
    "How do I request a credit limit increase on my primary credit card?",
    "What documents are needed for self-employed individuals applying for a mortgage?",
    "How does pre-approval for an auto loan work and how long is it valid?",
    "Can I consolidate my existing credit card balances into a lower-interest personal loan?",
    "What happens if I miss a loan payment due date by three days?",
    "How can I calculate my monthly mortgage payment including property tax and escrow?",
    "Can I refinance my auto loan to get a lower interest rate?",
    "How do I get a lien release letter once my car loan is paid off?",
    "What is the debt-to-income ratio requirement for an FHA loan?",
    "How can I set up autopay for my mortgage to receive an interest rate discount?",
    "Can I defer a personal loan payment in case of unexpected financial hardship?",

    # Fixed Deposits & Investments (61-75)
    "What are the current interest rates and terms for a 12-month certificate of deposit (CD)?",
    "What is the penalty for withdrawing funds from a fixed deposit before the maturity date?",
    "Can I set my CD to automatically renew upon reaching maturity?",
    "Is my certificate of deposit insured by the FDIC up to $250,000?",
    "How do I open an individual retirement account (IRA) through my online banking?",
    "What is the difference between a traditional IRA and a Roth IRA?",
    "Can I transfer an existing 401k from a previous employer into an IRA here?",
    "How is interest compounded on a money market deposit account?",
    "What is the minimum deposit required to open a 5-year fixed deposit?",
    "Can I add funds to an existing certificate of deposit during its term?",
    "How do I assign a primary and secondary beneficiary to my deposit accounts?",
    "Are interest earnings on fixed deposits subject to annual tax reporting?",
    "Can I pledge my fixed deposit as collateral for a secured personal loan?",
    "How do I receive interest payouts: monthly, quarterly, or at maturity?",
    "What happens to my certificate of deposit if the maturity date falls on a bank holiday?",

    # Digital Banking, Security & Authentication (76-90)
    "How do I reset my online banking password if I forgot my username?",
    "How do I enable two-factor biometric authentication on the mobile banking app?",
    "Why am I not receiving the one-time verification passcode (OTP) on my phone?",
    "Can I access my mobile banking account while traveling in another country?",
    "How do I register a new device to access my online banking profile?",
    "What should I do if I suspect someone has logged into my online banking account?",
    "How can I view which devices currently have active sessions on my account?",
    "Why was my online banking account locked after three incorrect password attempts?",
    "How do I update my two-factor authentication mobile phone number?",
    "Is my financial data encrypted when accessing the app over public Wi-Fi?",
    "Can I use Face ID or Touch ID to approve outgoing transactions?",
    "How do I sign up for e-statements to stop receiving paper statements in the mail?",
    "What browser versions are supported for secure online banking access?",
    "How do I report a suspicious phishing email claiming to be from the bank?",
    "Can I link multiple user profiles to a single mobile banking application?",

    # Business Banking & General Support (91-100)
    "What documentation is required to open a commercial business checking account?",
    "How do I add an authorized signer or manager to my corporate business account?",
    "What are the fees associated with merchant credit card processing services?",
    "Can a business checking account have sub-accounts for tax and payroll reserves?",
    "What are the daily ACH origination limits for business payroll processing?",
    "How do I order a new box of personalized business checks?",
    "Where is the nearest branch location that offers notary and safe deposit box services?",
    "What are the bank's customer service operating hours during public holidays?",
    "How do I schedule an in-person appointment with a personal banker at my local branch?",
    "What is the procedure for closing a business account and transferring remaining funds?"
]

# 100 Dedicated B2B Outbound Sales & Marketing Test Queries
TEST_QUERIES_MARKETING = [
    # Industry-Specific Outbound Pitches (1-20)
    "Create a high-converting cold outreach pitch for BizCall AI targeting private dental practices.",
    "Write an outbound sales pitch for our AI voice agent to high-volume real estate brokerages.",
    "Pitch our automated call center platform to automotive dealerships losing after-hours leads.",
    "Draft a cold email pitch offering 24/7 client intake automation for corporate law firms.",
    "Write a persuasive pitch for BizCall AI to e-commerce brands handling high holiday support volumes.",
    "Pitch our AI voice receptionist to boutique medical clinics looking to eliminate hold times.",
    "Write a cold email pitch to commercial insurance agencies looking to qualify inbound leads faster.",
    "Create an outbound sales pitch targeting B2B SaaS startups that need outbound lead qualification.",
    "Pitch our automated appointment scheduling solution to luxury wellness spas and aesthetic clinics.",
    "Draft a sales pitch for logistics and freight dispatch companies needing instant phone response.",
    "Pitch BizCall AI to HVAC and plumbing contractors missing emergency service calls at night.",
    "Write an outreach message to mortgage brokers looking to pre-qualify borrower calls in real time.",
    "Create a B2B sales pitch for staffing and recruitment agencies to automate initial candidate screening.",
    "Pitch our voice AI solution to property management firms managing thousands of tenant requests.",
    "Draft a high-impact sales pitch for veterinary hospitals needing 24/7 urgent call triage.",
    "Write a cold outreach pitch to accounting and CPA firms preparing for peak tax season call spikes.",
    "Pitch BizCall AI to franchise fitness clubs looking to convert phone inquiries into gym memberships.",
    "Create a cold pitch for higher education enrollment departments following up with prospective students.",
    "Draft an enterprise pitch to hospitality and boutique hotel chains for automated guest reservations.",
    "Pitch our conversational voice AI platform to solar energy sales teams booking home consultations.",

    # Cold Email Hooks & Opening Lines (21-40)
    "Write a 3-sentence high-converting cold email hook offering a 14-day free pilot of BizCall AI.",
    "Draft a punchy cold outreach opening that highlights our 38% reduction in manual call overhead.",
    "Write a pattern-interrupt cold email opening for enterprise VPs of Customer Experience.",
    "Create a compelling cold email hook contrasting legacy IVR phone trees with conversational AI.",
    "Draft a short, curiosity-driven cold email hook for Chief Revenue Officers focused on pipeline velocity.",
    "Write an assertive cold email opening for sales directors struggling with slow lead response times.",
    "Draft an executive cold email hook offering a live 20-minute architecture demonstration of BizCall AI.",
    "Write a cold outreach message highlighting how our sub-second latency delivers human-like phone calls.",
    "Create an attention-grabbing cold email hook comparing traditional offshore call centers with voice AI.",
    "Draft a cold outreach hook for founders offering full production access with zero contractual commitment.",
    "Write a cold email opening emphasizing 2.4x improvement in lead-to-close conversion velocity.",
    "Draft a 2-sentence hook addressing the cost of unanswered customer calls during peak business hours.",
    "Write a cold outreach hook focused on eliminating hold times and boosting customer NPS by 31 points.",
    "Create a cold email opening about consolidating fragmented communication tools into a single platform.",
    "Draft an outbound message highlighting our turnkey 30-day onboarding sprint and dedicated squad.",
    "Write a cold email hook offering an ROI analysis for mid-market customer support teams.",
    "Draft a high-impact cold message for marketing directors spending ad spend on leads that never get called.",
    "Write a cold outreach hook showcasing seamless bi-directional integration with Salesforce and HubSpot.",
    "Create an executive hook addressing operational drag and technical debt in legacy contact centers.",
    "Draft a short cold email opening offering a personalized live call demo for the prospect's team.",

    # Follow-Up & Re-Engagement Messages (41-60)
    "Write a high-converting follow-up email for a B2B prospect who requested pricing but went silent.",
    "Draft a persistent yet polite follow-up message for a prospect who missed our scheduled demo call.",
    "Write a re-engagement email to a warm lead that went cold after receiving an enterprise proposal.",
    "Draft a 3rd follow-up email sharing a case study on cutting call resolution times by 47 percent.",
    "Write a follow-up email sharing new product benchmark data showing sub-second conversational latency.",
    "Draft a re-engagement email offering an extended zero-risk 30-day pilot to re-activate stalled negotiations.",
    "Write a follow-up message to an executive asking if timing has improved to revisit their call center roadmap.",
    "Draft a breakup email that politely closes the loop while creating urgency to schedule an executive briefing.",
    "Write a follow-up message referencing an upcoming product release that solves their specific CRM bottleneck.",
    "Draft a follow-up email to a VP of Sales after leaving a voicemail about missed after-hours inbound leads.",

    # --- Queries 51-100 commented out to limit benchmark run to 50 items ---
    # "Write a re-engagement email highlighting seasonal peak call volumes and how BizCall AI scales instantly.",
    # "Draft a follow-up message addressing budget renewal cycles for upcoming quarterly planning.",
    # "Write a compelling follow-up email recapping the top three pain points discussed on an initial discovery call.",
    # "Draft a short follow-up asking if an executive briefing would be helpful before finalizing vendor shortlists.",
    # "Write a re-engagement message inviting a dormant prospect to test our live interactive voice demo phone line.",
    # "Draft a follow-up email sharing how a competitor in their industry streamlined customer intake using voice AI.",
    # "Write a follow-up to a procurement team offering flexible licensing terms with zero long-term lock-in.",
    # "Draft a value-add follow-up email sharing enterprise contact center ROI benchmarks.",
    # "Write a re-engagement message to a client whose pilot expired without contract execution.",
    # "Draft a final follow-up email confirming whether automating customer voice workflows remains a strategic priority.",
    # "Write a persuasive pitch addressing the objection that 'our customers prefer speaking with real humans.'",
    # "Pitch BizCall AI to a skeptical CFO who believes an in-house or offshore team is cheaper than AI software.",
    # "Draft an objection handling pitch for a prospect worried that AI voice models sound robotic and unnatural.",
    # "Write a response to an enterprise CTO concerned about API security, data privacy, and HIPAA compliance.",
    # "Pitch our platform to a prospect who claims their existing legacy IVR system is 'good enough for now.'",
    # "Write a compelling response to a prospect saying 'we don't have the technical bandwidth to integrate this.'",
    # "Address the objection: 'We are currently locked into an annual contract with our existing telecom provider.'",
    # "Write an objection response for a prospect who insists on waiting until next year's budget cycle.",
    # "Pitch BizCall AI against general-purpose chatbots by emphasizing voice-first sub-second responsiveness.",
    # "Draft a pitch countering the fear that implementing voice AI requires replacing their existing CRM.",
    # "Write a response to an operations director who had a bad experience with early-generation voice bots.",
    # "Address the objection that high call volume might overwhelm the platform or degrade response quality.",
    # "Pitch the business value when a prospect says 'we only receive a moderate volume of inbound calls daily.'",
    # "Write an objection handler proving how our dedicated onboarding squad guarantees zero operational downtime.",
    # "Draft a rebuttal to a prospect who feels their industry workflows are too complex for automated phone agents.",
    # "Write a pitch addressing concerns about accent recognition, noisy background environments, and dialect handling.",
    # "Address the executive objection: 'How does BizCall AI handle angry or escalatable customer complaints?'",
    # "Pitch our flexible pilot model to overcome executive hesitation regarding upfront implementation costs.",
    # "Write a response explaining why delaying call center modernization costs more in lost pipeline than software fees.",
    # "Draft a compelling answer to a prospect who asks: 'What makes BizCall AI different from Retell or Bland AI?'",
    # "What are the technical capabilities, CRM integrations, and sub-second latency benchmarks of BizCall AI?",
    # "Pitch our bi-directional live synchronization with Salesforce, HubSpot, SAP, and Microsoft Dynamics.",
    # "Draft a product spotlight highlighting our sub-second conversational latency and human-interruption handling.",
    # "Pitch our multi-channel conversational intelligence platform covering both voice calls and instant messaging.",
    # "Write an enterprise pitch detailing our SOC-2 compliant infrastructure, encryption standards, and data isolation.",
    # "Explain the business advantage of deploying specialized Small Language Models over generic large cloud models.",
    # "Pitch our real-time sentiment analysis and supervisor live-monitoring dashboard for contact center managers.",
    # "Draft an architectural pitch explaining how BizCall AI scales from 10 to 10,000 concurrent calls without degradation.",
    # "Highlight our intelligent dynamic call routing and multi-intent decomposition capabilities in an enterprise pitch.",
    # "Pitch our automated post-call CRM logging, transcription, and action-item extraction features.",
    # "Write a technical pitch explaining our zero-code workflow builder for non-technical customer service operations.",
    # "Pitch our automated outbound campaign manager with predictive dialing and lead qualification intelligence.",
    # "Highlight our custom voice cloning and brand-tailored conversational persona capabilities.",
    # "Pitch our real-time call transfer capabilities that connect pre-qualified leads directly to executive sales reps.",
    # "Write a product spotlight on our automated after-hours call handling and emergency dispatching features.",
    # "Pitch our multi-lingual voice support enabling global enterprises to serve customers across 25+ languages.",
    # "Draft an overview of our real-time analytics suite tracking conversion velocity, handle time, and CSAT.",
    # "Pitch our on-premise and private cloud VPC deployment options for heavily regulated financial institutions.",
    # "Highlight our sub-300ms time-to-first-token (TTFT) performance and how it eliminates conversational lag.",
    # "Write a final enterprise executive summary of BizCall AI emphasizing immediate ROI, scale, and 14-day pilot access."
]

def run_benchmark():
    active_queries = TEST_QUERIES_MARKETING if MODEL_ID == "sales-gemma-2b" else TEST_QUERIES
    csv_file = f"benchmark_results_{MODEL_ID.replace('-', '_')}.csv"

    print("=" * 80)
    print("   SLM ON DEMAND: END-TO-END LATENCY BENCHMARK (100 QUERIES)")
    print("=" * 80)
    print(f"Target Endpoint:  {ENDPOINT_URL}")
    print(f"Model ID:         {MODEL_ID}")
    print(f"Dataset Mode:     {'MARKETING / SALES (50 Queries)' if MODEL_ID == 'sales-gemma-2b' else 'BANKING & FINTECH (100 Queries)'}")
    print(f"Queries to Test:  {len(active_queries)}")
    print(f"CSV Report:       {csv_file}")
    print("=" * 80)

    # Check connection first
    print("\n[INFO] Validating endpoint connectivity...")
    try:
        health_check = requests.get(ENDPOINT_URL.replace("/inference", "/catalog"), timeout=5)
        if health_check.status_code == 200:
            print("[SUCCESS] Connected to Models on Demand catalog!")
        else:
            print(f"[WARN] Catalog returned status {health_check.status_code}")
    except Exception as e:
        print(f"[WARNING] Could not reach catalog at {ENDPOINT_URL}: {e}")
        print("          Ensure FastAPI backend is running on port 8002.\n")

    input("Press ENTER to begin testing all 100 queries...")
    print("\nStarting benchmark runs...\n")

    results = []
    client_latencies = []
    server_latencies = []

    print(f"{'Idx':<4} | {'Status':<6} | {'Client (ms)':<11} | {'Server (ms)':<11} | {'Diff (ms)':<9} | {'Query Snippet'}")
    print("-" * 80)

    for idx, query in enumerate(active_queries, start=1):
        payload = {
            "query": query,
            "model_id": MODEL_ID
        }

        # Measure Client-Side Time (time.perf_counter for high resolution)
        t_start = time.perf_counter()
        status_str = "ERR"
        server_ms = 0
        client_ms = 0
        diff_ms = 0
        hardware = "N/A"
        complexity = "N/A"
        intents_str = ""

        try:
            resp = requests.post(ENDPOINT_URL, json=payload, timeout=180.0)
            t_end = time.perf_counter()
            client_ms = round((t_end - t_start) * 1000, 2)

            if resp.status_code == 200:
                data = resp.json()
                status_str = "200 OK"
                server_ms = data.get("latency_ms", 0)
                hardware = data.get("hardware", "")
                complexity = data.get("complexity", "")
                intents = data.get("intents", [])
                
                # Extract first intent label if available
                if intents and isinstance(intents, list):
                    first_seg = intents[0]
                    sub_intents = first_seg.get("intents", [])
                    if sub_intents:
                        intents_str = sub_intents[0].get("intent", "")

                diff_ms = round(client_ms - server_ms, 2)
                client_latencies.append(client_ms)
                server_latencies.append(server_ms)
            else:
                status_str = f"{resp.status_code}"
                diff_ms = client_ms

        except Exception as e:
            t_end = time.perf_counter()
            client_ms = round((t_end - t_start) * 1000, 2)
            status_str = "FAIL"
            print(f"\n[Error on Q{idx}]: {e}")

        # Print live row
        snippet = (query[:38] + "...") if len(query) > 38 else query
        print(f"{idx:<4} | {status_str:<6} | {client_ms:<11.1f} | {server_ms:<11.1f} | {diff_ms:<9.1f} | {snippet}")

        # Record data
        results.append({
            "index": idx,
            "query": query,
            "status": status_str,
            "client_latency_ms": client_ms,
            "server_latency_ms": server_ms,
            "network_diff_ms": diff_ms,
            "hardware": hardware,
            "complexity": complexity,
            "primary_intent": intents_str
        })

    # Save CSV
    try:
        with open(csv_file, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "index", "query", "status", "client_latency_ms", 
                "server_latency_ms", "network_diff_ms", "hardware", 
                "complexity", "primary_intent"
            ])
            writer.writeheader()
            writer.writerows(results)
        print(f"\n[SAVED] Benchmark raw data saved to: {os.path.abspath(csv_file)}")
    except Exception as e:
        print(f"[ERROR] Could not save CSV: {e}")

    # Summary Statistics
    if client_latencies and server_latencies:
        print("\n" + "=" * 80)
        print("                        LATENCY BENCHMARK SUMMARY")
        print("=" * 80)
        total_success = len(client_latencies)
        print(f"Total Queries Processed:     {total_success} / {len(active_queries)} ({(total_success / len(active_queries)) * 100:.1f}%)")
        print("-" * 80)
        
        # Client Stats
        c_mean = statistics.mean(client_latencies)
        c_median = statistics.median(client_latencies)
        c_min = min(client_latencies)
        c_max = max(client_latencies)
        c_p90 = sorted(client_latencies)[int(0.90 * len(client_latencies))]
        c_p95 = sorted(client_latencies)[int(0.95 * len(client_latencies))]
        c_p99 = sorted(client_latencies)[int(0.99 * len(client_latencies))]

        print("1. CLIENT-SIDE ROUNDTRIP LATENCY (Total User Wait Time):")
        print(f"   • Average (Mean):        {c_mean:.2f} ms")
        print(f"   • Median (P50):          {c_median:.2f} ms")
        print(f"   • Minimum:               {c_min:.2f} ms")
        print(f"   • Maximum:               {c_max:.2f} ms")
        print(f"   • 90th Percentile (P90): {c_p90:.2f} ms")
        print(f"   • 95th Percentile (P95): {c_p95:.2f} ms")
        print(f"   • 99th Percentile (P99): {c_p99:.2f} ms")
        print("-" * 80)

        # Server Stats
        s_mean = statistics.mean(server_latencies)
        s_median = statistics.median(server_latencies)
        s_min = min(server_latencies)
        s_max = max(server_latencies)
        s_p90 = sorted(server_latencies)[int(0.90 * len(server_latencies))]
        s_p95 = sorted(server_latencies)[int(0.95 * len(server_latencies))]
        s_p99 = sorted(server_latencies)[int(0.99 * len(server_latencies))]

        print("2. SERVER-SIDE TELEMETRY LATENCY ('latency_ms' Pure Pipeline Time):")
        print(f"   • Average (Mean):        {s_mean:.2f} ms")
        print(f"   • Median (P50):          {s_median:.2f} ms")
        print(f"   • Minimum:               {s_min:.2f} ms")
        print(f"   • Maximum:               {s_max:.2f} ms")
        print(f"   • 90th Percentile (P90): {s_p90:.2f} ms")
        print(f"   • 95th Percentile (P95): {s_p95:.2f} ms")
        print(f"   • 99th Percentile (P99): {s_p99:.2f} ms")
        print("-" * 80)

        net_overhead = c_mean - s_mean
        print(f"3. AVERAGE NETWORK / SERIALIZATION OVERHEAD: {net_overhead:.2f} ms")
        print("=" * 80)
    else:
        print("[!] No successful responses were recorded to calculate statistics.")

if __name__ == "__main__":
    run_benchmark()
