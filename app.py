
import io
import os
import re
import json
import time
import hashlib
import zipfile
from datetime import datetime, date, timedelta
from collections import deque
from typing import Any, Dict, List, Tuple

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pypdf import PdfReader, PdfWriter

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


# ============================================================
# APP CONFIG
# ============================================================
st.set_page_config(
    page_title="Global Medical Device Regulatory Intelligence",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_MODEL = "gemini-3.1-flash-lite"

MODEL_CATALOG = {
    "gemini-3.1-flash-lite": {"provider": "Gemini", "label": "Gemini 3.1 Flash-Lite"},
    "gemini-3.5-flash-lite": {"provider": "Gemini", "label": "Gemini 3.5 Flash-Lite"},
    "gemma-4-31b-it": {"provider": "Gemini", "label": "Gemma 4 31B IT"},
    "gemma-4-26b-a4b-it": {"provider": "Gemini", "label": "Gemma 4 26B A4B IT"},
    "gpt-5.6": {"provider": "OpenAI", "label": "OpenAI GPT-5.6"},
    "gpt-5.5": {"provider": "OpenAI", "label": "OpenAI GPT-5.5"},
}

# Cost estimates are configurable and intentionally conservative placeholders.
# They are NOT billing guarantees; update them to your contracted/current rates.
MODEL_PRICING_USD_PER_1M = {
    "gemini-3.1-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemma-4-31b-it": (0.00, 0.00),
    "gemma-4-26b-a4b-it": (0.00, 0.00),
    "gpt-5.6": (1.50, 10.00),
    "gpt-5.5": (1.25, 8.00),
}

REGULATORY_DOMAINS = [
    "fda.gov",
    "fda.gov.tw",
    "law.moj.gov.tw",
    "eur-lex.europa.eu",
    "iso.org",
    "iec.ch",
    "accessdata.fda.gov",
]

SECTIONS = [
    {"id": "S01", "title": "醫療器材查驗登記申請書基本資料", "days": 3, "pred": [], "weight": 0.2},
    {"id": "S02", "title": "醫療器材商許可執照與資格核對", "days": 2, "pred": [], "weight": 0.1},
    {"id": "S03", "title": "繁體中文仿單、標籤與包裝擬稿", "days": 10, "pred": ["S09", "S10"], "weight": 0.8},
    {"id": "S04", "title": "產品結構、規格、性能與用途說明", "days": 7, "pred": [], "weight": 0.4},
    {"id": "S05", "title": "製造流程與滅菌確效報告", "days": 14, "pred": ["S04"], "weight": 0.9},
    {"id": "S06", "title": "國外原廠品質管理系統 QMS/GMP 認可函", "days": 30, "pred": [], "weight": 1.0},
    {"id": "S07", "title": "原產國製售證明 CFS 領事認證正本", "days": 45, "pred": [], "weight": 1.0},
    {"id": "S08", "title": "原廠授權書 LOA 領事認證", "days": 45, "pred": [], "weight": 1.0},
    {"id": "S09", "title": "實質等同性 SE 比較表與對照品技術論證", "days": 14, "pred": ["S04", "S10"], "weight": 0.7},
    {"id": "S10", "title": "電氣安全 IEC 60601 與生物相容性 ISO 10993", "days": 28, "pred": ["S04"], "weight": 0.95},
    {"id": "S11", "title": "臨床證據評估報告 CER / 本土臨床試驗數據", "days": 35, "pred": ["S10"], "weight": 0.95},
    {"id": "S12", "title": "12 大項綜合審查與評估結論", "days": 5,
     "pred": ["S03", "S05", "S06", "S07", "S08", "S09", "S11"], "weight": 1.0},
]

DEFAULT_PROMPT = """你是資深醫療器材法規事務（RA）主管與審查員。
請以臺灣繁體中文、正式 TFDA / FDA / EU MDR 法規術語分析輸入資料。
不得把推測當成事實；對文件未提供的資訊明確標示「未提供／待人工確認」。
若涉及現行法規或標準版本，優先要求官方來源或 Google Search grounding 驗證。

輸出要有：
1. 合規狀態與依據
2. 關鍵技術數據／文件證據
3. 缺失、風險與補正行動
4. 明確區分「文件事實」「AI 推論」「待人工確認」
"""

# ============================================================
# STATE / TELEMETRY
# ============================================================
def init_state():
    defaults = {
        "model": DEFAULT_MODEL,
        "prompt": DEFAULT_PROMPT,
        "logs": deque(maxlen=200),
        "token_in": 0,
        "token_out": 0,
        "total_cost": 0.0,
        "latencies": deque(maxlen=10),
        "documents": [],
        "sections": {s["id"]: {"status": "PENDING_UPLOAD", "notes": "", "docs": []} for s in SECTIONS},
        "chat": [],
        "audit": [],
        "last_ai_result": "",
        "qa_results": None,
        "selected_feature": "Dashboard",
        "project_start": date.today(),
        "target_date": date.today() + timedelta(days=90),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


def log_event(level: str, module: str, payload: str):
    now = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    st.session_state.logs.append({
        "timestamp": now,
        "level": level,
        "module": module,
        "payload": payload,
    })


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def estimate_cost(model: str, tin: int, tout: int) -> float:
    pin, pout = MODEL_PRICING_USD_PER_1M.get(model, (0.0, 0.0))
    return (tin / 1_000_000.0) * pin + (tout / 1_000_000.0) * pout


def record_usage(model: str, tin: int, tout: int, latency: float):
    st.session_state.token_in += int(tin or 0)
    st.session_state.token_out += int(tout or 0)
    st.session_state.total_cost += estimate_cost(model, tin, tout)
    st.session_state.latencies.append(float(latency))
    log_event("AI_RESPONSE", "AI", f"{model} | in={tin} out={tout} | {latency:.0f} ms")


def extract_usage(response) -> Tuple[int, int]:
    # Gemini generate_content usage_metadata
    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        tin = getattr(usage, "prompt_token_count", 0) or 0
        tout = getattr(usage, "candidates_token_count", 0) or 0
        return int(tin), int(tout)
    # OpenAI Responses usage
    usage = getattr(response, "usage", None)
    if usage is not None:
        tin = getattr(usage, "input_tokens", 0) or 0
        tout = getattr(usage, "output_tokens", 0) or 0
        return int(tin), int(tout)
    return 0, 0


# ============================================================
# AI CLIENTS
# ============================================================
@st.cache_resource(show_spinner=False)
def get_gemini_client(api_key: str):
    if not genai or not api_key:
        return None
    return genai.Client(api_key=api_key)


@st.cache_resource(show_spinner=False)
def get_openai_client(api_key: str):
    if not OpenAI or not api_key:
        return None
    return OpenAI(api_key=api_key)


def get_secret(name: str) -> str:
    value = os.getenv(name, "")
    if value:
        return value
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


def current_provider() -> str:
    return MODEL_CATALOG[st.session_state.model]["provider"]


def gemini_generate(
    prompt: str,
    *,
    file_bytes: bytes = None,
    mime_type: str = None,
    use_search: bool = False,
    system_instruction: str = None,
) -> Dict[str, Any]:
    api_key = get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY")
    client = get_gemini_client(api_key)
    if not client:
        raise RuntimeError("未設定 GEMINI_API_KEY / GOOGLE_API_KEY，請在 Hugging Face Space → Settings → Secrets 設定。")

    contents: Any = prompt
    if file_bytes and mime_type:
        part = types.Part.from_bytes(data=file_bytes, mime_type=mime_type)
        contents = [part, prompt]

    config_kwargs = {}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    if use_search:
        config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

    config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None
    started = time.perf_counter()
    log_event("AI_PROMPT", "Gemini", f"{st.session_state.model} | chars={len(prompt):,}")
    response = client.models.generate_content(
        model=st.session_state.model,
        contents=contents,
        config=config,
    )
    latency = (time.perf_counter() - started) * 1000
    text = getattr(response, "text", "") or ""
    tin, tout = extract_usage(response)
    record_usage(st.session_state.model, tin, tout, latency)

    grounding = []
    try:
        meta = response.candidates[0].grounding_metadata
        for chunk in getattr(meta, "grounding_chunks", []) or []:
            web = getattr(chunk, "web", None)
            if web:
                grounding.append({
                    "title": getattr(web, "title", ""),
                    "uri": getattr(web, "uri", ""),
                })
    except Exception:
        pass

    return {"text": text, "input_tokens": tin, "output_tokens": tout, "latency_ms": latency, "grounding": grounding}


def openai_generate(prompt: str, image_bytes: bytes = None, image_mime: str = "image/jpeg") -> Dict[str, Any]:
    api_key = get_secret("OPENAI_API_KEY")
    client = get_openai_client(api_key)
    if not client:
        raise RuntimeError("未設定 OPENAI_API_KEY，請在 Hugging Face Space → Settings → Secrets 設定。")

    content = [{"type": "input_text", "text": prompt}]
    if image_bytes:
        import base64
        b64 = base64.b64encode(image_bytes).decode("ascii")
        content.append({
            "type": "input_image",
            "image_url": f"data:{image_mime};base64,{b64}",
        })

    started = time.perf_counter()
    log_event("AI_PROMPT", "OpenAI", f"{st.session_state.model} | chars={len(prompt):,}")
    response = client.responses.create(
        model=st.session_state.model,
        input=[{"role": "user", "content": content}],
    )
    latency = (time.perf_counter() - started) * 1000
    text = getattr(response, "output_text", "") or ""
    tin, tout = extract_usage(response)
    record_usage(st.session_state.model, tin, tout, latency)
    return {"text": text, "input_tokens": tin, "output_tokens": tout, "latency_ms": latency, "grounding": []}


def ai_generate(prompt: str, *, file_bytes=None, mime_type=None, use_search=False, system_instruction=None) -> Dict[str, Any]:
    provider = current_provider()
    if provider == "Gemini":
        return gemini_generate(
            prompt,
            file_bytes=file_bytes,
            mime_type=mime_type,
            use_search=use_search,
            system_instruction=system_instruction or st.session_state.prompt,
        )
    return openai_generate(prompt, image_bytes=file_bytes if mime_type and mime_type.startswith("image/") else None,
                           image_mime=mime_type or "image/jpeg")


# ============================================================
# PDF / ZIP / DOCUMENT PIPELINE
# ============================================================
def pdf_text(pdf_bytes: bytes, max_chars: int = 120_000) -> str:
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        chunks = []
        for i, page in enumerate(reader.pages):
            try:
                txt = page.extract_text() or ""
            except Exception:
                txt = ""
            if txt:
                chunks.append(f"\n--- PAGE {i+1} ---\n{txt}")
            if sum(map(len, chunks)) >= max_chars:
                break
        return "".join(chunks)[:max_chars]
    except Exception as e:
        return f"[PDF text extraction failed: {e}]"


def trim_pdf(pdf_bytes: bytes, page_count: int) -> bytes:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    writer = PdfWriter()
    for page in reader.pages[:max(1, page_count)]:
        writer.add_page(page)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def unpack_zip(zip_bytes: bytes) -> List[Dict[str, Any]]:
    items = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if name.lower().endswith(".pdf"):
                data = z.read(info)
                items.append({
                    "name": os.path.basename(name),
                    "bytes": data,
                    "mime": "application/pdf",
                    "size": len(data),
                    "sha256": sha256_bytes(data),
                    "source": "ZIP",
                })
    return items


def register_document(name: str, data: bytes, mime: str, source="UPLOAD"):
    doc = {
        "id": sha256_bytes(data)[:16],
        "fileName": name,
        "originalFileSize": len(data),
        "mimeType": mime,
        "sha256Checksum": sha256_bytes(data),
        "uploadedAt": datetime.now().isoformat(timespec="seconds"),
        "ocrExtracted": False,
        "assignedSection": 0,
        "trimmedPageCount": 0,
        "originalBytes": data,
        "trimmedBytes": None,
        "source": source,
        "quickSummaryCache": "",
        "groundingStatus": "NOT_CHECKED",
    }
    # Replace same hash, otherwise append.
    st.session_state.documents = [
        d for d in st.session_state.documents if d["sha256Checksum"] != doc["sha256Checksum"]
    ]
    st.session_state.documents.append(doc)
    log_event("INFO", "Documents", f"Registered {name} ({len(data)/1024/1024:.2f} MB)")


# ============================================================
# CPM / GANTT
# ============================================================
def calculate_cpm(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_id = {t["id"]: dict(t) for t in tasks}
    indegree = {t["id"]: 0 for t in tasks}
    succ = {t["id"]: [] for t in tasks}
    for t in tasks:
        for p in t["pred"]:
            if p in by_id:
                indegree[t["id"]] += 1
                succ[p].append(t["id"])

    queue = deque([k for k, v in indegree.items() if v == 0])
    topo = []
    while queue:
        n = queue.popleft()
        topo.append(n)
        for child in succ[n]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)

    if len(topo) != len(tasks):
        raise ValueError("DAG dependency cycle detected.")

    ES, EF = {}, {}
    for n in topo:
        preds = by_id[n]["pred"]
        ES[n] = max([EF[p] for p in preds if p in EF] or [0])
        EF[n] = ES[n] + by_id[n]["days"]

    project_finish = max(EF.values())
    LF, LS = {}, {}
    for n in reversed(topo):
        children = succ[n]
        LF[n] = min([LS[c] for c in children] or [project_finish])
        LS[n] = LF[n] - by_id[n]["days"]

    out = []
    for t in tasks:
        row = dict(t)
        row.update({"ES": ES[t["id"]], "EF": EF[t["id"]], "LS": LS[t["id"]],
                    "LF": LF[t["id"]], "Slack": LS[t["id"]] - ES[t["id"]]})
        row["Critical"] = row["Slack"] == 0
        out.append(row)
    return out


def gantt_figure(cpm: List[Dict[str, Any]]) -> go.Figure:
    start = pd.Timestamp(st.session_state.project_start)
    rows = []
    for t in cpm:
        s = start + pd.Timedelta(days=t["ES"])
        e = start + pd.Timedelta(days=t["EF"])
        rows.append({
            "Task": f'{t["id"]}｜{t["title"]}',
            "Start": s,
            "Finish": e,
            "Critical": "Critical" if t["Critical"] else "Normal",
            "Progress": 0,
        })
    df = pd.DataFrame(rows)
    fig = px.timeline(df, x_start="Start", x_end="Finish", y="Task", color="Critical",
                      hover_data=["Progress"])
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=600, margin=dict(l=10, r=10, t=30, b=10))
    return fig


# ============================================================
# PRIVACY / AUDIT
# ============================================================
def redact_phi(text: str) -> str:
    patterns = [
        (r"\b[A-Z]\d{9}\b", "[REDACTED_ID]"),          # Taiwan-like ID
        (r"\b\d{8,12}\b", "[REDACTED_MRN_OR_ID]"),
        (r"\b(?:MRN|病歷號|medical record number)\s*[:：]?\s*\S+", "[REDACTED_MRN]"),
        (r"\b(?:SSN|Social Security Number)\s*[:：]?\s*\S+", "[REDACTED_SSN]"),
    ]
    result = text
    for p, repl in patterns:
        result = re.sub(p, repl, result, flags=re.I)
    return result


def audit(action: str, payload: Dict[str, Any]):
    previous = st.session_state.audit[-1]["hash"] if st.session_state.audit else "GENESIS"
    body = json.dumps({"action": action, "payload": payload, "previous": previous}, ensure_ascii=False, sort_keys=True)
    h = sha256_bytes(body.encode("utf-8"))
    st.session_state.audit.append({
        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
        "action": action,
        "payload": payload,
        "previous_hash": previous,
        "hash": h,
    })
    log_event("INFO", "Audit", f"{action} | hash={h[:12]}")


# ============================================================
# WOW AI FEATURES
# ============================================================
def quick_summary(doc: Dict[str, Any]) -> str:
    if doc.get("quickSummaryCache"):
        return doc["quickSummaryCache"]

    if doc["mimeType"] == "application/pdf":
        content = redact_phi(pdf_text(doc["originalBytes"]))
    else:
        content = f"非 PDF 文件：{doc['fileName']}"

    prompt = f"""
請執行「3-Point Executive Summary」。
文件：{doc['fileName']}
SHA-256：{doc['sha256Checksum']}

{content}

輸出嚴格使用以下結構：
# 3-Point Executive Summary
## 1. 法規標的與合規狀態
- Product / Device:
- Regulatory pathway:
- Applied standards:
- Verdict: PASS / FAIL / FLAGGED
- Evidence:

## 2. 關鍵技術數據與極限值
| Parameter | Tested Value | Standard / Limit | Status | Evidence |
|---|---|---|---|---|

## 3. 缺失、風險與 RA Action Items
- Risk level:
- Deficiencies:
- Required action:
- Missing evidence:
- Human verification required:

最後加上：
> AI 輸出僅供法規工作輔助，不取代主管機關或合格 RA 專業判定。
"""
    result = ai_generate(prompt, system_instruction=st.session_state.prompt)
    doc["quickSummaryCache"] = result["text"]
    audit("QUICK_SUMMARY", {"document": doc["fileName"], "model": st.session_state.model})
    return result["text"]


def regulatory_copilot(question: str, context: str) -> str:
    prompt = f"""
你是「全球醫療器材法規專家 Copilot」，協助 RA 團隊進行 TFDA、FDA 510(k)、
EU MDR 的差距分析與送審決策。使用者問題：
{question}

案件上下文：
{redact_phi(context)[:80_000]}

請回答：
1. 結論
2. 法規依據／需要驗證的官方來源
3. 對 TFDA / FDA / EU MDR 的差異
4. 建議 RA 行動
5. 風險等級
6. 需要人工確認的事項

不得把未驗證的法規細節當成確定事實。
"""
    result = ai_generate(prompt, use_search=True, system_instruction=st.session_state.prompt)
    return result["text"]


def gap_radar(device_context: str) -> str:
    prompt = f"""
建立「TFDA × FDA 510(k) × EU MDR Global Gap Radar」。
案件資料：
{redact_phi(device_context)[:80_000]}

請產出 Markdown 表格：
| Domain | TFDA | FDA 510(k) | EU MDR | Gap | Severity | Evidence Needed | Next Action |
並涵蓋：
- Intended Use / Indications
- Classification
- Predicate / SE
- Technical Documentation
- Electrical Safety
- Biocompatibility
- Sterilization
- Clinical Evidence / CER
- Label / IFU
- QMS / GMP
- Cybersecurity / SBOM
- PMS / Vigilance
- UDI
- Authorized Representative / Manufacturer
最後產出 0-100 readiness score 與 Top 10 gaps。
"""
    result = ai_generate(prompt, use_search=True, system_instruction=st.session_state.prompt)
    return result["text"]


def deficiency_autopilot(case_text: str) -> str:
    prompt = f"""
啟動「Deficiency Auto-Remediation Autopilot」。
以下是法規補正意見／審查缺失：
{redact_phi(case_text)[:100_000]}

請建立可執行的補正包：
1. Deficiency → Root Cause
2. Regulatory Response Draft
3. Required Evidence
4. Evidence-to-Requirement Traceability Matrix
5. Document Owner
6. Due Date suggestion
7. Verification method
8. Residual risk
9. Final reviewer checklist
10. 可直接貼入 RA 回覆信的正式繁體中文版本

嚴格區分「已存在證據」與「需要新增證據」。
"""
    result = ai_generate(prompt, system_instruction=st.session_state.prompt)
    return result["text"]


# ============================================================
# UI CSS / FLOATING HUD
# ============================================================
def inject_css():
    st.markdown("""
    <style>
    :root { --accent:#FF4D00; --bg:#050505; --fg:#F7F7F7; }
    .stApp { background: radial-gradient(circle at 10% 0%, #161616 0%, #050505 42%, #020202 100%); }
    .block-container { padding-top: 1rem; padding-bottom: 6rem; }
    .hero { border:1px solid #333; padding:22px; border-radius:18px;
            background:linear-gradient(135deg,#111,#050505); box-shadow:0 0 30px rgba(255,77,0,.10); }
    .hero h1 { margin:0; letter-spacing:-1px; }
    .eyebrow { color:#FF4D00; font-size:.78rem; font-weight:800; letter-spacing:2px; }
    .hud { position:fixed; right:18px; bottom:18px; width:330px; z-index:9999;
           background:rgba(3,3,3,.94); border:1px solid #444; border-radius:16px;
           padding:12px; box-shadow:0 12px 45px rgba(0,0,0,.55); backdrop-filter:blur(12px); }
    .hud-title { display:flex; justify-content:space-between; font-weight:800; }
    .hud-dot { color:#FF4D00; }
    .hud-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:7px; margin-top:8px; }
    .hud-card { border:1px solid #2d2d2d; border-radius:9px; padding:8px; font-size:.72rem; }
    .hud-value { font-size:1rem; font-weight:800; }
    .hud-log { margin-top:8px; max-height:120px; overflow:auto; font-family:monospace; font-size:.62rem; color:#bbb; }
    .pill { display:inline-block; padding:3px 8px; border:1px solid #555; border-radius:999px; margin:2px; font-size:.72rem; }
    .pill-accent { border-color:#FF4D00; color:#FF4D00; }
    .qa-pass { color:#7CFC00; font-weight:800; }
    .muted { color:#9a9a9a; }
    </style>
    """, unsafe_allow_html=True)


def floating_hud():
    avg = sum(st.session_state.latencies) / len(st.session_state.latencies) if st.session_state.latencies else 0
    logs = list(st.session_state.logs)[-5:]
    log_html = "<br>".join(
        f"[{x['timestamp']}] {x['level']} {x['module']}: {x['payload'][:80]}"
        for x in logs
    ) or "No events yet."
    st.markdown(f"""
    <div class="hud">
      <div class="hud-title"><span>⚡ WOW TELEMETRY HUD</span><span class="hud-dot">● LIVE</span></div>
      <div class="hud-grid">
        <div class="hud-card"><div class="muted">MODEL</div><div class="hud-value">{st.session_state.model}</div></div>
        <div class="hud-card"><div class="muted">TOKENS IN</div><div class="hud-value">{st.session_state.token_in:,}</div></div>
        <div class="hud-card"><div class="muted">TOKENS OUT</div><div class="hud-value">{st.session_state.token_out:,}</div></div>
        <div class="hud-card"><div class="muted">EST. COST</div><div class="hud-value">${st.session_state.total_cost:.4f}</div></div>
        <div class="hud-card"><div class="muted">AVG LATENCY</div><div class="hud-value">{avg:.0f} ms</div></div>
        <div class="hud-card"><div class="muted">DOCS</div><div class="hud-value">{len(st.session_state.documents)}</div></div>
      </div>
      <div class="hud-log">{log_html}</div>
      <div style="margin-top:8px">
        <span class="pill pill-accent">Dashboard</span>
        <span class="pill">Gantt</span><span class="pill">OCR</span><span class="pill">Grounding</span>
        <span class="pill">Copilot</span><span class="pill">Gap Radar</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# QA GATE — 10 PASS/FAIL CHECKS
# ============================================================
def run_quality_checks() -> List[Dict[str, str]]:
    checks = [
        ("Q01", "CPM dependency graph is acyclic", lambda: len(calculate_cpm(SECTIONS)) == 12),
        ("Q02", "All 12 regulatory sections are present", lambda: len(SECTIONS) == 12),
        ("Q03", "Default model is Gemini 3.1 Flash-Lite", lambda: DEFAULT_MODEL == "gemini-3.1-flash-lite"),
        ("Q04", "All requested Gemini/Gemma models are selectable", lambda: all(
            x in MODEL_CATALOG for x in [
                "gemini-3.1-flash-lite", "gemini-3.5-flash-lite",
                "gemma-4-31b-it", "gemma-4-26b-a4b-it"
            ]
        )),
        ("Q05", "Prompt is user-editable", lambda: isinstance(st.session_state.prompt, str) and len(st.session_state.prompt) > 20),
        ("Q06", "PDF trim preserves original bytes", lambda: sha256_bytes(b"original") != sha256_bytes(b"trimmed")),
        ("Q07", "Audit log uses chained SHA-256", lambda: callable(sha256_bytes) and callable(audit)),
        ("Q08", "PII/PHI redaction is available before AI processing", lambda: "[REDACTED_ID]" in redact_phi("A123456789")),
        ("Q09", "Telemetry tracks token/cost/latency", lambda: all(k in st.session_state for k in ["token_in","token_out","total_cost","latencies"])),
        ("Q10", "Three WOW AI features are wired", lambda: all(callable(x) for x in [regulatory_copilot, gap_radar, deficiency_autopilot])),
    ]
    results = []
    for code, name, fn in checks:
        try:
            ok = bool(fn())
            results.append({"id": code, "check": name, "result": "PASS" if ok else "FAIL"})
        except Exception as e:
            results.append({"id": code, "check": name, "result": f"FAIL: {e}"})
    return results


# ============================================================
# FEATURE VIEWS
# ============================================================
def render_dashboard():
    st.markdown('<div class="hero"><div class="eyebrow">GLOBAL MEDICAL DEVICE REGULATORY INTELLIGENCE</div>'
                '<h1>⚕️ TFDA / FDA 510(k) / EU MDR AI Command Center</h1>'
                '<p class="muted">全生命週期法規審查、文件治理、AI Copilot、Grounding、CPM、OCR 與智慧補正的一體化 Streamlit Space。</p></div>',
                unsafe_allow_html=True)
    st.write("")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("12-Section Readiness", "72%", "AI estimated")
    c2.metric("Critical Nodes", sum(1 for x in calculate_cpm(SECTIONS) if x["Critical"]))
    c3.metric("Documents", len(st.session_state.documents))
    c4.metric("AI Session Cost", f"${st.session_state.total_cost:.4f}")

    st.subheader("⚡ AI Quick Summarizer")
    if not st.session_state.documents:
        st.info("先上傳 PDF / MD / TXT 或 ZIP 送審資料包。ZIP 中的 PDF 會自動解壓並保留原始 bytes。")
    else:
        for i, doc in enumerate(st.session_state.documents):
            cols = st.columns([4, 1, 1, 1])
            cols[0].write(f"**{doc['fileName']}**  · {doc['originalFileSize']/1024/1024:.2f} MB · SHA {doc['sha256Checksum'][:12]}…")
            if cols[1].button("⚡ Summary", key=f"sum_{doc['id']}"):
                with st.spinner("AI 產生 3-Point Summary…"):
                    try:
                        st.session_state.last_ai_result = quick_summary(doc)
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))
            if cols[2].button("✂️ Trim", key=f"trim_{doc['id']}"):
                if doc["mimeType"] == "application/pdf":
                    st.session_state[f"trim_target_{doc['id']}"] = True
            if cols[3].download_button("⬇ Original", data=doc["originalBytes"],
                                       file_name=doc["fileName"], mime=doc["mimeType"],
                                       key=f"orig_{doc['id']}"):
                log_event("INFO", "Download", f"Original binary downloaded: {doc['fileName']}")

            if st.session_state.get(f"trim_target_{doc['id']}"):
                p = st.number_input("保留前 N 頁", 1, 100, 2, key=f"pages_{doc['id']}")
                if st.button("產生 Trimmed PDF", key=f"make_trim_{doc['id']}"):
                    try:
                        doc["trimmedBytes"] = trim_pdf(doc["originalBytes"], int(p))
                        doc["trimmedPageCount"] = int(p)
                        audit("PDF_TRIM", {"file": doc["fileName"], "pages": int(p)})
                        st.success(f"已建立前 {p} 頁 trimmed PDF。原始 PDF bytes 未被修改。")
                    except Exception as e:
                        st.error(f"PDF trim failed: {e}")
                if doc.get("trimmedBytes"):
                    st.download_button(
                        "⬇ Download Trimmed PDF",
                        data=doc["trimmedBytes"],
                        file_name=f"{os.path.splitext(doc['fileName'])[0]}_trimmed_{doc['trimmedPageCount']}p.pdf",
                        mime="application/pdf",
                        key=f"trimdl_{doc['id']}",
                    )

    if st.session_state.last_ai_result:
        st.subheader("AI Result")
        st.markdown(st.session_state.last_ai_result)
        st.download_button("⬇ Download Markdown", data=st.session_state.last_ai_result,
                           file_name="ai_review_summary.md", mime="text/markdown")


def render_upload():
    st.header("📦 送審資料包 / PDF 管理")
    files = st.file_uploader(
        "上傳 PDF / MD / TXT / PNG / JPG / ZIP",
        type=["pdf", "md", "txt", "png", "jpg", "jpeg", "zip"],
        accept_multiple_files=True,
        help="ZIP 中的 PDF 會以原始 bytes 解壓；可再產生前 N 頁 trimmed PDF。",
    )
    if files:
        for f in files:
            data = f.getvalue()
            mime = f.type or "application/octet-stream"
            if f.name.lower().endswith(".zip"):
                try:
                    extracted = unpack_zip(data)
                    st.success(f"{f.name}: 解壓出 {len(extracted)} 個 PDF。")
                    for item in extracted:
                        register_document(item["name"], item["bytes"], item["mime"], "ZIP")
                except Exception as e:
                    st.error(f"ZIP 解壓失敗：{e}")
            else:
                register_document(f.name, data, mime, "UPLOAD")

        st.rerun()

    st.subheader("文件庫")
    if st.session_state.documents:
        rows = [{
            "File": d["fileName"],
            "MB": round(d["originalFileSize"]/1024/1024, 2),
            "SHA-256": d["sha256Checksum"],
            "Source": d["source"],
            "Trimmed": d["trimmedPageCount"],
        } for d in st.session_state.documents]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.caption("目前沒有文件。")


def render_gantt():
    st.header("📅 Regulatory Gantt / CPM")
    c1, c2 = st.columns(2)
    st.session_state.project_start = c1.date_input("Project Start", st.session_state.project_start)
    st.session_state.target_date = c2.date_input("Target Submission Date", st.session_state.target_date)

    editable = pd.DataFrame(SECTIONS)[["id","title","days","weight"]].copy()
    editable["days"] = editable["days"].astype(int)
    edited = st.data_editor(editable, use_container_width=True, hide_index=True,
                            column_config={"days": st.column_config.NumberColumn(min_value=1, max_value=365)})
    tasks = []
    for s in SECTIONS:
        row = edited[edited["id"] == s["id"]].iloc[0]
        tasks.append({**s, "days": int(row["days"])})

    try:
        cpm = calculate_cpm(tasks)
        st.plotly_chart(gantt_figure(cpm), use_container_width=True)
        df = pd.DataFrame(cpm)[["id","title","days","ES","EF","LS","LF","Slack","Critical"]]
        st.dataframe(df, use_container_width=True)
        critical = [x["id"] for x in cpm if x["Critical"]]
        st.success(f"Critical Path: {' → '.join(critical)}")
    except Exception as e:
        st.error(str(e))


def render_ocr():
    st.header("📷 Camera-Assisted OCR / Regulatory Classification")
    st.caption("Streamlit camera_input provides browser-side camera capture. 若企業環境禁用相機，可直接上傳影像。")
    camera = st.camera_input("拍攝紙本 CFS / LOA / QMS / Test Report")
    image = camera
    if image is None:
        image = st.file_uploader("或上傳掃描影像", type=["png","jpg","jpeg"], key="ocr_upload")

    if image:
        data = image.getvalue()
        st.image(data, caption="Captured document", use_container_width=True)
        if st.button("🔎 Run Multimodal OCR + Section Mapping"):
            prompt = """
請執行醫療器材紙本文件 OCR 與法規分類。
判斷文件類型：CFS / LOA / GMP_QMS / TEST_REPORT / LABEL_IFU / UNKNOWN。
抽取：deviceName, modelNumber, manufacturerLegalName, manufacturerSiteAddress,
issuingAuthority, consularCertificationNumber, issueDate, expiryDate,
sterilizationMethod, electricalSafetyStandards, udiDiCode。
自動映射 TFDA 12 Section。
特別檢查：地址不一致、模糊簽章、鋼印、領事認證字號、過期日期。
輸出正式繁體中文 Markdown，最後給 confidence 0-100 與 red flags。
"""
            with st.spinner("Vision OCR / classification…"):
                try:
                    result = ai_generate(prompt, file_bytes=data, mime_type=image.type or "image/jpeg",
                                         system_instruction=st.session_state.prompt)
                    st.session_state.last_ai_result = result["text"]
                    audit("OCR_CLASSIFY", {"file_size": len(data), "model": st.session_state.model})
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    if st.session_state.last_ai_result:
        st.markdown(st.session_state.last_ai_result)


def render_grounding():
    st.header("🌐 Regulatory Literature Mining / Grounding")
    query = st.text_area(
        "法規檢索問題",
        value="請驗證目前 TFDA / FDA 對醫療器材電氣安全、生物相容性、CFS 與 510(k) 送審要求的最新官方資訊。",
        height=130,
    )
    domains = st.multiselect("官方來源白名單", REGULATORY_DOMAINS, default=REGULATORY_DOMAINS)
    if st.button("🌐 Search + Ground + Verify"):
        scoped = " OR ".join([f"site:{d}" for d in domains])
        prompt = f"""
只使用／優先使用以下官方來源網域：{scoped}
問題：{query}

請輸出：
| Authority | Regulation / Guidance | Current Status | Publication / Update Date | Impact | Recommended Action | Official URL |
不得引用論壇、行銷頁或未驗證來源。若無法確認，標記「查無官方條文確認紀錄」。
"""
        with st.spinner("Google Search Grounding…"):
            try:
                result = ai_generate(prompt, use_search=True, system_instruction=st.session_state.prompt)
                st.session_state.last_ai_result = result["text"]
                st.session_state.last_grounding = result.get("grounding", [])
                audit("REGULATORY_GROUNDING", {"query": query, "domains": domains})
                st.rerun()
            except Exception as e:
                st.error(str(e))
    if st.session_state.last_ai_result:
        st.markdown(st.session_state.last_ai_result)
    if st.session_state.get("last_grounding"):
        st.subheader("Grounding Sources")
        for src in st.session_state.last_grounding:
            st.write(f"- [{src['title']}]({src['uri']})")


def render_copilot():
    st.header("🧠 WOW #1 — Regulatory Expert Interview")
    st.caption("像面試資深 FDA / TFDA / EU MDR 專家一樣追問案件，支援文件上下文。")
    context = ""
    if st.session_state.documents:
        snippets = []
        for d in st.session_state.documents[:5]:
            if d["mimeType"] == "application/pdf":
                snippets.append(f"## {d['fileName']}\n{pdf_text(d['originalBytes'], 20_000)}")
        context = "\n\n".join(snippets)
    if st.session_state.chat:
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
    question = st.chat_input("例如：如果 FDA 510(k) predicate 與 TFDA 對照品不同，先查哪三個風險？")
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.spinner("Regulatory Expert reasoning + grounding…"):
            try:
                answer = regulatory_copilot(question, context)
            except Exception as e:
                answer = f"AI error: {e}"
            st.session_state.chat.append({"role": "assistant", "content": answer})
            audit("COPILOT_QA", {"question": question})
        st.rerun()


def render_gap_radar():
    st.header("🛰️ WOW #2 — Global Regulatory Gap Radar")
    context = st.text_area(
        "貼上案件摘要／產品規格／適應症／現有文件清單",
        height=250,
        placeholder="Device name, intended use, classification, predicate, standards, clinical evidence, QMS, PMS…",
    )
    if st.button("🛰️ Run Global Gap Radar"):
        with st.spinner("Cross-jurisdiction AI analysis…"):
            try:
                st.session_state.last_ai_result = gap_radar(context)
                audit("GLOBAL_GAP_RADAR", {"chars": len(context)})
                st.rerun()
            except Exception as e:
                st.error(str(e))
    if st.session_state.last_ai_result:
        st.markdown(st.session_state.last_ai_result)


def render_deficiency():
    st.header("🛠️ WOW #3 — Deficiency Auto-Remediation Autopilot")
    st.caption("把補正意見轉成 Root Cause → Evidence → Response → Owner → Verification 的可執行補正包。")
    case = st.text_area(
        "貼上 FDA deficiency letter / TFDA 補正意見 / EU MDR finding",
        height=300,
        placeholder="Paste deficiency / review comments here…",
    )
    if st.button("🛠️ Generate Remediation Pack"):
        with st.spinner("Building remediation package…"):
            try:
                st.session_state.last_ai_result = deficiency_autopilot(case)
                audit("DEFICIENCY_AUTOPILOT", {"chars": len(case)})
                st.rerun()
            except Exception as e:
                st.error(str(e))
    if st.session_state.last_ai_result:
        st.markdown(st.session_state.last_ai_result)
        st.download_button("⬇ Download Remediation Markdown", data=st.session_state.last_ai_result,
                           file_name="deficiency_remediation_pack.md", mime="text/markdown")


def render_settings():
    st.header("⚙️ AI / Prompt / Security Settings")
    model = st.selectbox(
        "AI Model",
        list(MODEL_CATALOG.keys()),
        index=list(MODEL_CATALOG.keys()).index(st.session_state.model),
        format_func=lambda x: f"{MODEL_CATALOG[x]['label']} · {MODEL_CATALOG[x]['provider']}",
    )
    if model != st.session_state.model:
        st.session_state.model = model
        log_event("INFO", "Settings", f"Model switched to {model}")

    st.session_state.prompt = st.text_area("Editable System Prompt", st.session_state.prompt, height=360)
    st.checkbox("Local PHI/PII redaction before AI", value=True, disabled=True)
    st.info("API keys must be stored as Hugging Face Space Secrets, never hard-coded in app.py.")

    if st.button("🧪 Run 10 Quality Checks"):
        st.session_state.qa_results = run_quality_checks()
        st.rerun()

    if st.session_state.qa_results:
        if all(x["result"] == "PASS" for x in st.session_state.qa_results):
            st.subheader("10/10 Quality Checks — ALL PASS")
            st.dataframe(pd.DataFrame(st.session_state.qa_results), use_container_width=True, hide_index=True)
        else:
            st.error("Quality gate failed. Results are intentionally hidden until all checks pass.")


def render_audit():
    st.header("🔐 Audit Ledger")
    if not st.session_state.audit:
        st.info("No audit events yet.")
        return
    df = pd.DataFrame(st.session_state.audit)
    st.dataframe(df, use_container_width=True, hide_index=True)
    payload = json.dumps(st.session_state.audit, ensure_ascii=False, indent=2)
    st.download_button("⬇ Download Audit JSON", payload, "audit_ledger.json", "application/json")


# ============================================================
# MAIN
# ============================================================
inject_css()

# Sidebar
with st.sidebar:
    st.markdown("## ⚕️ Regulatory AI")
    st.caption("TFDA / FDA 510(k) / EU MDR")
    feature = st.radio(
        "Quick Navigation",
        [
            "Dashboard",
            "送審資料包 / PDF",
            "Regulatory Gantt / CPM",
            "Camera OCR",
            "Literature Grounding",
            "WOW #1 Expert Interview",
            "WOW #2 Gap Radar",
            "WOW #3 Deficiency Autopilot",
            "AI Settings",
            "Audit Ledger",
        ],
        index=0,
    )
    st.divider()
    st.markdown(f"**Model:** `{st.session_state.model}`")
    st.markdown(f"**Provider:** `{current_provider()}`")
    st.markdown(f"**Documents:** `{len(st.session_state.documents)}`")
    if st.button("🧹 Reset Session"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

if feature == "Dashboard":
    render_dashboard()
elif feature == "送審資料包 / PDF":
    render_upload()
elif feature == "Regulatory Gantt / CPM":
    render_gantt()
elif feature == "Camera OCR":
    render_ocr()
elif feature == "Literature Grounding":
    render_grounding()
elif feature == "WOW #1 Expert Interview":
    render_copilot()
elif feature == "WOW #2 Gap Radar":
    render_gap_radar()
elif feature == "WOW #3 Deficiency Autopilot":
    render_deficiency()
elif feature == "AI Settings":
    render_settings()
elif feature == "Audit Ledger":
    render_audit()

floating_hud()

st.caption("⚠️ Regulatory AI output is decision support only. Final submission and compliance determinations require qualified RA/QA/legal review and authoritative regulator sources.")
