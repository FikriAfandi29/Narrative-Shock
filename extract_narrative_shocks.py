import json
import os
import random
import re
import time
import pandas as pd
from tqdm.auto import tqdm

# --- 1. CONFIGURATION (ambil dari env / Colab Secrets, jangan di-hardcode) ---
PROJECT_ID = os.environ.get("GCP_PROJECT_ID", "")
LOCATION = os.environ.get("GCP_LOCATION", "us-central1")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-pro")

INPUT_FILE = "bi_rate_pressrelease.json"
STAGE1_CHECKPOINT = "bi_hfi_stage1_extracted.json"
STAGE2_CHECKPOINT = "bi_hfi_stage2_classified.json"
OUTPUT_CSV = "bi_rdg_hfi_llm_indices_2016_2026.csv"

STAGE1_PAUSE = 12.0
STAGE2_PAUSE = 8.0

_MODEL_CACHE = None


def get_model():
    """Auth & init Vertex AI cuma dipanggil kalo beneran ada rilis baru."""
    global _MODEL_CACHE, PROJECT_ID
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    try:
        from google.colab import auth, userdata
        auth.authenticate_user()
        if not PROJECT_ID:
            try:
                PROJECT_ID = userdata.get("GCP_PROJECT_ID") or ""
            except Exception:
                pass
        print("Google Colab authenticated successfully.")
    except ImportError:
        print("Running outside Colab. Pastiin kredensial GCP udah aktif.")

    if not PROJECT_ID:
        raise ValueError(
            "GCP_PROJECT_ID belum di-set. Isi via env var "
            "('%env GCP_PROJECT_ID=...') atau Colab Secrets."
        )

    import vertexai
    from vertexai.generative_models import GenerativeModel

    vertexai.init(project=PROJECT_ID, location=LOCATION)
    _MODEL_CACHE = GenerativeModel(MODEL_NAME)
    return _MODEL_CACHE


# --- 2. STRICT DECODING SCHEMAS ---
from vertexai.generative_models import GenerationConfig

STAGE1_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "quotes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "quote_id": {"type": "INTEGER"},
                    "verbatim_text": {"type": "STRING"},
                    "initial_signal_type": {"type": "STRING"},
                },
                "required": ["quote_id", "verbatim_text", "initial_signal_type"],
            },
        }
    },
    "required": ["quotes"],
}

STAGE2_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "classified_quotes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "quote_id": {"type": "INTEGER"},
                    "reasoning": {"type": "STRING"},
                    "label": {"type": "STRING"},
                    "info_outlook_dir": {"type": "INTEGER"},
                    "policy_hawkish_dir": {"type": "INTEGER"},
                    "fx_pressure_dir": {"type": "INTEGER"},
                    "contains_revision_or_news": {"type": "BOOLEAN"},
                },
                "required": [
                    "quote_id",
                    "reasoning",
                    "label",
                    "info_outlook_dir",
                    "policy_hawkish_dir",
                    "fx_pressure_dir",
                    "contains_revision_or_news",
                ],
            },
        }
    },
    "required": ["classified_quotes"],
}

GEN_CONFIG_STAGE1 = GenerationConfig(
    temperature=0.0,
    top_p=1.0,
    response_mime_type="application/json",
    response_schema=STAGE1_SCHEMA,
)

GEN_CONFIG_STAGE2 = GenerationConfig(
    temperature=0.0,
    top_p=1.0,
    response_mime_type="application/json",
    response_schema=STAGE2_SCHEMA,
)


# --- 3. TEXT PRE-PROCESSING & RATE-SAFE API CALLER ---
def clean_bi_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    noise_patterns = [
        r"Turn on more accessible mode.*?\n",
        r"Skip Ribbon Commands.*?\n",
        r"Skip to main content.*?\n",
        r"Turn off Animations.*?\n",
    ]
    cleaned = raw_text
    for pat in noise_patterns:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def call_gemini_with_retry(model, prompt: str, gen_config: GenerationConfig, max_retries: int = 5):
    for attempt in range(max_retries):
        try:
            response = model.generate_content(prompt, generation_config=gen_config)
            return json.loads(response.text)
        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg or "Resource exhausted" in err_msg:
                wait_time = 35.0 + (attempt * 30.0) + random.uniform(1.0, 5.0)
            else:
                wait_time = (2 ** (attempt + 1)) + random.uniform(0.5, 2.0)

            print(
                f"  [Pause/Retry {attempt + 1}/{max_retries}] Rate limit / error."
                f" Waiting {wait_time:.1f}s..."
            )
            time.sleep(wait_time)
    return None


def extract_items(payload, expected_key: str) -> list:
    if isinstance(payload, dict):
        items = payload.get(expected_key, [])
        return items if isinstance(items, list) else []
    if isinstance(payload, list):
        return payload
    return []


# --- 4. PROMPT
STAGE1_PROMPT_TEMPLATE = """You are a monetary economics research assistant extracting substantive statements from Bank Indonesia's Board of Governors Meeting (RDG) Press Releases.
Use ONLY the provided press release text below. Do NOT rely on external knowledge or make assumptions beyond the text.

GOAL (STAGE 1 - VERBATIM EXTRACTION FOR HIGH-FREQUENCY IDENTIFICATION):
Extract every explicit sentence or self-contained clause (exact verbatim quote from the Indonesian text) that communicates:
1. Policy rate decisions (BI-Rate / BI 7-Day Reverse Repo Rate), monetary/liquidity operations (e.g., SRBI, reserve requirements/GWM), and forward guidance on the future policy path.
2. The central bank's diagnostic assessment or forecast revision of real economic activity, GDP growth outlook, domestic aggregate demand (household consumption, investment, credit growth, PMI), and global economic growth prospects.
3. Exchange rate (Rupiah) dynamics, foreign capital flows (portfolio inflows/outflows), balance of payments, and global financial spillovers.
4. Explicit inflation trajectory assessments or forecast updates (headline, core, volatile food, administered prices).

EXCLUSION RULES:
- Exclude ceremonial openings, attendance lists, press release reference numbers, and generic definitions of policy instruments that contain no diagnostic assessment or policy signal.
- Preserve complete semantic context for each extracted quote (do not truncate mid-clause).

Meeting Metadata:
- Date: {tanggal}
- BI-Rate: {bi_rate}%
- Title: {judul}

Press Release Text:
\"\"\"
{teks}
\"\"\"

Return strict JSON ONLY with this exact schema:
{{
  "quotes": [
    {{
      "quote_id": 1,
      "verbatim_text": "exact verbatim quote from the press release",
      "initial_signal_type": "policy_action | macro_outlook | fx_external | inflation"
    }}
  ]
}}
"""

STAGE2_PROMPT_TEMPLATE = """You are a monetary economist classifying statements from Bank Indonesia's Board of Governors Meeting (RDG) Press Releases to separate Pure Monetary Policy Signals from Central Bank Information Signals under the High-Frequency Identification (HFI) framework of Jarociński & Karadi (2020), adapted for a small open emerging economy.
Use ONLY the provided quotes and meeting metadata. Do NOT use outside information.

THEORETICAL OBJECTIVE:
In Jarociński & Karadi (2020), central bank announcements convey two distinct contemporaneous signals to financial markets:
(A) Pure Monetary Policy Stance: changes or forward guidance in the policy rate/liquidity stance that tighten or ease financial conditions (generating negative co-movement between interest rates and equity prices).
(B) Central Bank Information Signal: the central bank's private diagnostic assessment or forecast revision regarding macroeconomic growth and aggregate demand prospects that updates private-sector expectations (generating positive co-movement between interest rates and equity prices).
(C) External / Exchange Rate Stabilization (Small Open Economy Channel): defensive policy or diagnostic signals driven by Rupiah volatility, foreign capital flows, and external financial conditions.

TASK:
For each quote below, write a concise theoretical reasoning step first (intermediary Chain-of-Thought), then assign EXACTLY ONE primary label from the following 5 categories:

1. "CB_INFO_OUTLOOK" (Central Bank Information Signal — Macroeconomic & Demand Outlook):
  - Statements revealing Bank Indonesia's diagnostic assessment, momentum update, or forecast revision regarding GDP growth, domestic demand, household consumption, private/government investment, credit expansion, manufacturing PMI, or global growth spillovers.
  - Theoretical HFI mechanism: Positive growth/demand news shifts private sector cash-flow expectations upward alongside tighter policy rates.
  - Example: "Pertumbuhan ekonomi Indonesia diprakirakan meningkat didukung kuatnya konsumsi rumah tangga dan investasi" -> upgrades real activity outlook (+1).

2. "PURE_POLICY_STANCE" (Pure Monetary Policy Action, Liquidity & Forward Guidance):
- Statements announcing the BI-Rate decision (hike, cut, or hold), monetary/liquidity operations (SRBI issuance, reserve requirement/GWM adjustments, open market operations), or explicit forward guidance on the future path of monetary policy.
  - Theoretical HFI mechanism: Pure policy tightening raises the discount rate and tightens financial conditions.
  - Example: "Rapat Dewan Gubernur Bank Indonesia memutuskan untuk menaikkan BI-Rate sebesar 25 bps menjadi 6,00%" -> hawkish policy stance (+1).

3. "EXTERNAL_FX_STABILITY" (Open-Economy Exchange Rate & Capital Flow Channel):
- Statements assessing Rupiah (USD/IDR) movements, foreign portfolio capital flows, global financial market uncertainty (e.g., Fed Funds Rate path, US Treasury yields), or foreign exchange reserves/balance of payments resilience.
  - Crucial for emerging-market HFI: Distinguishes defensive FX stabilization from domestic growth optimism.

4. "INFLATION_ASSESSMENT" (Inflation Trajectory & Price Stability Monitoring):
- Statements diagnosing current or projected CPI inflation (core, volatile food, or administered prices) without announcing a rate decision or revising real GDP/demand growth prospects.
  - Keeping this distinct ensures "CB_INFO_OUTLOOK" strictly captures real economic growth information shocks as in Jarociński & Karadi (2020).

5. "BOILERPLATE_OTHER" (Tautological / Static / Non-Informational):
- Routine, backward-looking, or purely tautological statements that contain no new forecast revision, directional momentum, or policy signal (e.g., "Bank Indonesia terus memperkuat koordinasi dengan Pemerintah" or static restatements of target bands without diagnostic news).

CLAUSE-LEVEL EDGE-CASE OVERRIDES (MANDATORY CHECKS):
- Override 1 (Policy Action with Macro Rationale): If a single sentence announces a rate decision AND states its rationale (e.g., "BI-Rate dinaikkan 25 bps untuk menjaga stabilitas Rupiah" or "BI-Rate diturunkan untuk mendorong pertumbuhan ekonomi"), classify based on the PRIMARY operational announcement in the main clause ("PURE_POLICY_STANCE"), while capturing the directional stance in "policy_hawkish_dir".
- Override 2 (FX Defense vs. Growth Outlook): Statements focusing on Rupiah depreciation pressure, capital outflows, or external risk-off sentiment MUST be labeled "EXTERNAL_FX_STABILITY", NOT "CB_INFO_OUTLOOK".
- Override 3 (Static vs. News Signal): Only set "contains_revision_or_news" to true if the clause explicitly indicates a directional shift, momentum change, or forecast revision (e.g., "meningkat", "melambat", "lebih tinggi dari prakiraan", "terakselerasi", "menurunkan"). Static descriptions ("tetap terjaga", "berlanjut") must be marked false.

ASSIGN NUMERIC DIRECTIONAL SCORES FOR EACH QUOTE:
- "info_outlook_dir": 1 (stronger/upgraded economic growth or demand outlook), -1 (weaker/downgraded growth or demand outlook), 0 (neutral or not applicable)
- "policy_hawkish_dir": 1 (hawkish / tightening / rate hike / liquidity absorption), -1 (dovish / easing / rate cut / liquidity injection), 0 (neutral / hold without directional bias)
- "fx_pressure_dir": 1 (Rupiah depreciation pressure / capital outflow risk / external tightening), -1 (Rupiah appreciation / capital inflows / external easing), 0 (neutral or not applicable)
- "contains_revision_or_news": true | false

Meeting Metadata: Date {tanggal} | BI-Rate: {bi_rate}%
Extracted Quotes from Stage 1:
{quotes_json}

Return strict JSON ONLY with this exact schema:
{{
  "classified_quotes": [
    {{
      "quote_id": 1,
      "reasoning": "concise theoretical HFI reasoning and edge-case override check",
      "label": "CB_INFO_OUTLOOK | PURE_POLICY_STANCE | EXTERNAL_FX_STABILITY | INFLATION_ASSESSMENT | BOILERPLATE_OTHER",
      "info_outlook_dir": 0,
      "policy_hawkish_dir": 0,
      "fx_pressure_dir": 0,
      "contains_revision_or_news": true
    }}
  ]
}}
"""


# --- 5. STAGE 1 & STAGE 2 (INCREMENTAL) ---
def run_stage1(records: list) -> dict:
    if os.path.exists(STAGE1_CHECKPOINT):
        with open(STAGE1_CHECKPOINT, "r", encoding="utf-8") as f:
            raw_ckpt = json.load(f)
        stage1_data = {
            k: v
            for k, v in raw_ckpt.items()
            if isinstance(v, dict) and isinstance(v.get("quotes"), list) and len(v["quotes"]) > 0
        }
    else:
        stage1_data = {}

    pending = [
        rec for rec in records
        if rec["tanggal"] not in stage1_data
        and len(clean_bi_text(rec.get("teks", ""))) >= 50
    ]
    print(f"Stage 1: {len(stage1_data)} udah selesai | {len(pending)} baru perlu diproses.")
    if not pending:
        return stage1_data

    model = get_model()
    for i, rec in enumerate(tqdm(pending, desc="Stage 1 - Verbatim Extraction"), 1):
        tgl = rec["tanggal"]
        cleaned_text = clean_bi_text(rec.get("teks", ""))
        prompt = STAGE1_PROMPT_TEMPLATE.format(
            tanggal=tgl,
            bi_rate=rec.get("bi_rate"),
            judul=rec.get("judul_halaman", ""),
            teks=cleaned_text,
        )
        res = call_gemini_with_retry(model, prompt, GEN_CONFIG_STAGE1)
        quotes_list = extract_items(res, "quotes")

        if not quotes_list:
            print(f"  [Skip] {tgl} gagal / kosong, nggak disimpan ke checkpoint.")
            continue

        stage1_data[tgl] = {
            "no": rec.get("no"),
            "tanggal": tgl,
            "bi_rate": rec.get("bi_rate"),
            "judul_halaman": rec.get("judul_halaman"),
            "quotes": quotes_list,
        }

        with open(STAGE1_CHECKPOINT, "w", encoding="utf-8") as f:
            json.dump(stage1_data, f, ensure_ascii=False, indent=2)

        if i < len(pending):
            time.sleep(STAGE1_PAUSE)

    return stage1_data


def run_stage2(stage1_data: dict) -> dict:
    if os.path.exists(STAGE2_CHECKPOINT):
        with open(STAGE2_CHECKPOINT, "r", encoding="utf-8") as f:
            raw_ckpt = json.load(f)
        stage2_data = {
            k: v
            for k, v in raw_ckpt.items()
            if isinstance(v, dict)
            and isinstance(v.get("classified_quotes"), list)
            and len(v["classified_quotes"]) > 0
        }
    else:
        stage2_data = {}

    pending_dates = [
        tgl for tgl in sorted(stage1_data.keys())
        if tgl not in stage2_data and stage1_data[tgl].get("quotes")
    ]
    print(f"Stage 2: {len(stage2_data)} udah selesai | {len(pending_dates)} baru perlu diproses.")
    if not pending_dates:
        return stage2_data

    model = get_model()
    for i, tgl in enumerate(tqdm(pending_dates, desc="Stage 2 - Signal Classification"), 1):
        item = stage1_data[tgl]
        quotes = item.get("quotes", [])

        prompt = STAGE2_PROMPT_TEMPLATE.format(
            tanggal=tgl,
            bi_rate=item.get("bi_rate"),
            quotes_json=json.dumps(quotes, ensure_ascii=False, indent=2),
        )
        res = call_gemini_with_retry(model, prompt, GEN_CONFIG_STAGE2)
        classified = extract_items(res, "classified_quotes")

        if not classified:
            print(f"  [Skip] {tgl} gagal klasifikasi, nggak disimpan ke checkpoint.")
            continue

        quote_map = {q["quote_id"]: q["verbatim_text"] for q in quotes if isinstance(q, dict)}
        merged_quotes = [
            {**cq, "verbatim_text": quote_map.get(cq.get("quote_id"), "")}
            for cq in classified
            if isinstance(cq, dict)
        ]

        stage2_data[tgl] = {
            "no": item.get("no"),
            "tanggal": tgl,
            "bi_rate": item.get("bi_rate"),
            "judul_halaman": item.get("judul_halaman"),
            "classified_quotes": merged_quotes,
        }

        with open(STAGE2_CHECKPOINT, "w", encoding="utf-8") as f:
            json.dump(stage2_data, f, ensure_ascii=False, indent=2)

        if i < len(pending_dates):
            time.sleep(STAGE2_PAUSE)

    return stage2_data


# --- 6. MEETING-LEVEL INDICES ---
def build_hfi_meeting_indices(stage2_data: dict, no_map: dict) -> pd.DataFrame:
    rows = []
    for tgl, item in stage2_data.items():
        cquotes = item.get("classified_quotes", [])
        substantive = [q for q in cquotes if q.get("label") != "BOILERPLATE_OTHER"]
        n_total = len(substantive)

        info_q = [q for q in substantive if q.get("label") == "CB_INFO_OUTLOOK"]
        pol_q = [q for q in substantive if q.get("label") == "PURE_POLICY_STANCE"]
        fx_q = [q for q in substantive if q.get("label") == "EXTERNAL_FX_STABILITY"]
        inf_q = [q for q in substantive if q.get("label") == "INFLATION_ASSESSMENT"]

        cb_info_net = sum(q.get("info_outlook_dir", 0) for q in info_q)
        cb_info_idx = cb_info_net / n_total if n_total > 0 else 0.0

        cb_info_news_net = sum(
            q.get("info_outlook_dir", 0)
            for q in info_q
            if q.get("contains_revision_or_news")
        )
        cb_info_news_idx = cb_info_news_net / n_total if n_total > 0 else 0.0

        pure_policy_net = sum(q.get("policy_hawkish_dir", 0) for q in pol_q)
        pure_policy_idx = pure_policy_net / n_total if n_total > 0 else 0.0

        fx_pressure_net = sum(q.get("fx_pressure_dir", 0) for q in fx_q)
        fx_pressure_idx = fx_pressure_net / n_total if n_total > 0 else 0.0

        info_intensity_share = len(info_q) / n_total if n_total > 0 else 0.0

        rows.append({
            "no": no_map.get(tgl, item.get("no")),
            "tanggal": tgl,
            "bi_rate": item.get("bi_rate"),
            "n_quotes_total": len(cquotes),
            "n_substantive": n_total,
            "n_cb_info": len(info_q),
            "n_pure_policy": len(pol_q),
            "n_fx_external": len(fx_q),
            "n_inflation": len(inf_q),
            "hfi_cb_info_idx": round(cb_info_idx, 4),
            "hfi_cb_info_news_idx": round(cb_info_news_idx, 4),
            "hfi_pure_policy_idx": round(pure_policy_idx, 4),
            "hfi_fx_pressure_idx": round(fx_pressure_idx, 4),
            "hfi_info_intensity_share": round(info_intensity_share, 4),
        })

    df = pd.DataFrame(rows).sort_values("tanggal").reset_index(drop=True)
    df.to_csv(OUTPUT_CSV, index=False)
    return df


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        raw_records = json.load(f)

    no_map = {r["tanggal"]: r.get("no") for r in raw_records if r.get("tanggal")}
    print(f"Total RDG press releases loaded: {len(raw_records)}")

    stage1_results = run_stage1(raw_records)
    stage2_results = run_stage2(stage1_results)
    df_indices = build_hfi_meeting_indices(stage2_results, no_map)

    print(f"\nSelesai! Saved to: {OUTPUT_CSV} ({len(df_indices)} baris)")
    print(df_indices.tail(5))


if __name__ == "__main__":
    main()
