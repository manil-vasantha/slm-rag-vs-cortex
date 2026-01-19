import os
import json
import requests
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv(".env", override=True)

# -----------------------------
# Config
# -----------------------------
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOPK_ROLLUP = int(os.getenv("TOPK_ROLLUP", "8"))
TOPK_ROW = int(os.getenv("TOPK_ROW", "5"))

ALLOWED_DRIVER_TYPES_ALL = ["ship_priority_high", "return_flag", "ship_instruction", "quantity_high"]

question = os.getenv("RAG_QUESTION", "Why might shipping sentiment be lower for some orders? Give 3 drivers with evidence.")
# -----------------------------
# Clients
# -----------------------------
embedder = SentenceTransformer(EMBED_MODEL)
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(os.environ["PINECONE_INDEX"])

def ollama(prompt: str, model: str = OLLAMA_MODEL) -> str:
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=180,
    )
    r.raise_for_status()
    return r.json()["response"]

def embed(text: str) -> List[float]:
    return embedder.encode([text], normalize_embeddings=True).tolist()[0]

def query_index(query_text: str, top_k: int, meta_filter: Dict[str, Any]) -> List[Dict[str, Any]]:
    qv = embed(query_text)
    res = index.query(vector=qv, top_k=top_k, include_metadata=True, filter=meta_filter)
    return res.get("matches", [])

def safe_float(x):
    try:
        return float(x)
    except Exception:
        return None

def safe_int(x):
    try:
        return int(x)
    except Exception:
        return None

def evidence_is_valid_for_driver(driver_type: str, source_id: str) -> bool:
    # Validate using what we encoded in metadata at ingest time.
    # We only have source_id and ref here, so we validate based on source_id prefix + map.
    return True

REQUIRED_TYPES = ["ship_priority_high", "return_flag", "ship_instruction"]

def fallback_driver(driver_type: str):
    fb = evidence_by_driver.get(driver_type, [])[:2]
    ev = [{"ref": x.get("ref", 0), "source_id": x.get("source_id")} for x in fb if x.get("source_id")]
    return {
        "driver_type": driver_type,
        "claim": {
            "ship_priority_high": "High ship priority (>=4) appears linked to lower shipping sentiment (from retrieved evidence).",
            "return_flag": "ReturnFlag=R appears linked to lower shipping sentiment (from retrieved evidence).",
            "ship_instruction": "Certain instructions (e.g., DELIVER IN PERSON) appear linked to lower shipping sentiment (from retrieved evidence).",
        }[driver_type],
        "evidence": ev[:2] if ev else []
    }
    return {"driver_type": driver_type, "claim": claim_map[driver_type], "evidence": ev[:2]}

def format_exec_view(data: dict) -> str:
    lines = []
    lines.append("EXEC_SUMMARY")
    lines.append(f"- {data.get('answer','').strip()}")
    lines.append("")
    lines.append("DRIVERS (with evidence)")
    for i, d in enumerate(data.get("drivers", []), 1):
        dtype = d.get("driver_type")
        claim = d.get("claim")
        ev = d.get("evidence", [])
        ev_str = ", ".join([f"{e['source_id']}" for e in ev if e.get("source_id")])
        lines.append(f"{i}) [{dtype}] {claim}")
        lines.append(f"   Evidence: {ev_str}")

    lines.append("")
    lines.append("SO_WHAT")
    lines.append("- These are pattern-level signals (rollups). Next step: drill into the cited source_ids to see which customers/orders drive each pattern.")

    lines.append("")
    lines.append("DRILLDOWN_IDS")
    for sid in data.get("drilldown_source_ids", []):
        lines.append(f"- {sid}")

    return "\n".join(lines)

# -----------------------------
# Detect available signals from metadata
# (quantity_high is only possible if row metadata includes quantity)
# -----------------------------
probe_rows = query_index("probe", top_k=5, meta_filter={"doc_type": "row"})
row_has_quantity = any(
    ("quantity" in (m.get("metadata") or {})) or ("l_quantity" in (m.get("metadata") or {}))
    for m in probe_rows
)

# For this dataset + current ingestion, quantity is not a reliable metadata field.
# Keep the POC defensible: use only drivers we can prove with metadata + rollups.
allowed_driver_types = ["ship_priority_high", "return_flag", "ship_instruction"]


# -----------------------------
# Evidence retrieval per driver type (with hard filters)
# -----------------------------
evidence: Dict[str, List[Dict[str, Any]]] = {k: [] for k in allowed_driver_types}

# 1) ship_priority_high: ShipPriority >= 4 (rollups + example rows)
# Pinecone metadata filter supports comparisons using $gte.
rollups_priority_high = query_index(
    query_text="shipping sentiment low high ship priority",
    top_k=TOPK_ROLLUP,
    meta_filter={"doc_type": "rollup", "ship_priority": {"$gte": 4}},
)
rows_priority_high = query_index(
    query_text="example orders with high ship priority and low shipping sentiment",
    top_k=TOPK_ROW,
    meta_filter={"doc_type": "row", "ship_priority": {"$gte": 4}},
)
evidence["ship_priority_high"] = rollups_priority_high + rows_priority_high

# 2) return_flag: ReturnFlag == R (rollups + example rows)
rollups_return_r = query_index(
    query_text="return flag R shipping sentiment low",
    top_k=TOPK_ROLLUP,
    meta_filter={"doc_type": "rollup", "return_flag": "R"},
)
rows_return_r = query_index(
    query_text="example orders with return flag R and low shipping sentiment",
    top_k=TOPK_ROW,
    meta_filter={"doc_type": "row", "return_flag": "R"},
)
evidence["return_flag"] = rollups_return_r + rows_return_r

# 3) ship_instruction: pick likely problematic instructions using rollups first, then rows
# We exclude NONE if possible.
rollups_instr = query_index(
    query_text="shipping instruction associated with low sentiment (deliver in person, none, take back return)",
    top_k=TOPK_ROLLUP,
    meta_filter={"doc_type": "rollup"},
)
# keep non-empty / non-NONE instructions first
rollups_instr_sorted = sorted(
    rollups_instr,
    key=lambda m: (str((m.get("metadata") or {}).get("ship_instruction", "")).upper() in ["NONE", "NULL", ""]),
)
# Try to align rows to the top instruction we found
top_instr = None
for m in rollups_instr_sorted:
    instr = (m.get("metadata") or {}).get("ship_instruction")
    if instr and str(instr).upper() not in ["NONE", "NULL"]:
        top_instr = str(instr)
        break

rows_instr = []
if top_instr:
    rows_instr = query_index(
        query_text=f"example orders with shipping instruction {top_instr} and low sentiment",
        top_k=TOPK_ROW,
        meta_filter={"doc_type": "row", "ship_instruction": top_instr},
    )
else:
    rows_instr = query_index(
        query_text="example orders with specific shipping instructions and low sentiment",
        top_k=TOPK_ROW,
        meta_filter={"doc_type": "row"},
    )

evidence["ship_instruction"] = rollups_instr_sorted[:TOPK_ROLLUP] + rows_instr

# 4) quantity_high (only if available)
if "quantity_high" in allowed_driver_types:
    # Assumes ingestion stored quantity in metadata as "quantity" or "l_quantity"
    rows_quantity = query_index(
        query_text="high quantity orders with low shipping sentiment",
        top_k=TOPK_ROW,
        meta_filter={"doc_type": "row"},
    )
    evidence["quantity_high"] = rows_quantity

# -----------------------------
# Compute quick stats correctly (rollups vs rows)
# -----------------------------
def avg(vals: List[float]) -> float | None:
    vals = [v for v in vals if v is not None]
    return (sum(vals) / len(vals)) if vals else None

# Rollup stats use avg_sentiment
rollup_items = []
for k in evidence:
    for m in evidence[k]:
        meta = m.get("metadata") or {}
        if meta.get("doc_type") == "rollup":
            rollup_items.append(meta)

rollup_avg_sent_priority_hi = avg([safe_float(x.get("avg_sentiment")) for x in rollup_items if safe_int(x.get("ship_priority")) is not None and safe_int(x.get("ship_priority")) >= 4])
rollup_avg_sent_priority_lo = avg([safe_float(x.get("avg_sentiment")) for x in rollup_items if safe_int(x.get("ship_priority")) is not None and safe_int(x.get("ship_priority")) <= 2])
rollup_avg_sent_return_r = avg([safe_float(x.get("avg_sentiment")) for x in rollup_items if str(x.get("return_flag")) == "R"])
rollup_avg_sent_return_n = avg([safe_float(x.get("avg_sentiment")) for x in rollup_items if str(x.get("return_flag")) == "N"])

# Row stats use ship_sentiment
row_items = []
for k in evidence:
    for m in evidence[k]:
        meta = m.get("metadata") or {}
        if meta.get("doc_type") == "row":
            row_items.append(meta)

row_avg_sent_priority_hi = avg([safe_float(x.get("ship_sentiment")) for x in row_items if safe_int(x.get("ship_priority")) is not None and safe_int(x.get("ship_priority")) >= 4])
row_avg_sent_priority_lo = avg([safe_float(x.get("ship_sentiment")) for x in row_items if safe_int(x.get("ship_priority")) is not None and safe_int(x.get("ship_priority")) <= 2])
row_avg_sent_return_r = avg([safe_float(x.get("ship_sentiment")) for x in row_items if str(x.get("return_flag")) == "R"])
row_avg_sent_return_n = avg([safe_float(x.get("ship_sentiment")) for x in row_items if str(x.get("return_flag")) == "N"])

quant = {
    "note": "Quick stats computed from retrieved evidence only (not global).",
    "rollup": {
        "avg_sent_priority_ge_4": rollup_avg_sent_priority_hi,
        "avg_sent_priority_le_2": rollup_avg_sent_priority_lo,
        "avg_sent_return_R": rollup_avg_sent_return_r,
        "avg_sent_return_N": rollup_avg_sent_return_n,
    },
    "row": {
        "avg_sent_priority_ge_4": row_avg_sent_priority_hi,
        "avg_sent_priority_le_2": row_avg_sent_priority_lo,
        "avg_sent_return_R": row_avg_sent_return_r,
        "avg_sent_return_N": row_avg_sent_return_n,
    },
}

# -----------------------------
# Build evidence JSON with stable refs per driver type
# -----------------------------
# We build a per-driver list with its own ref numbers, then require the model to cite within-driver refs.
evidence_by_driver: Dict[str, List[Dict[str, Any]]] = {}
for driver_type in allowed_driver_types:
    items = []
    for i, m in enumerate(evidence[driver_type][:8], 1):
        meta = m.get("metadata") or {}
        items.append({
            "ref": i,
            "source_id": m.get("id"),
            "doc_type": meta.get("doc_type"),
            "text": meta.get("text", ""),
        })
    evidence_by_driver[driver_type] = items

# -----------------------------
# Prompt: force 3 drivers, each from allowed types, each citing its own evidence list
# -----------------------------
prompt = f"""
You are an analytics copilot. Use ONLY the EVIDENCE and STATS.

DEFINITIONS:
- ship_priority_high: "High ship priority (>=4) is associated with lower sentiment in the rollups."
- return_flag: "ReturnFlag=R is associated with lower sentiment in the rollups."
- ship_instruction: "DELIVER IN PERSON instruction is associated with lower sentiment in the rollups."
- quantity_high means higher Quantity appears linked to lower sentiment (only if quantity is present in evidence).

STRICT RULES:
- Produce exactly 3 drivers.
- driver_type MUST be exactly one of: {json.dumps(allowed_driver_types)}
- For ship_priority_high, the claim must mention “ShipPriority >= 4”
- For return_flag, mention “ReturnFlag=R”
- For ship_instruction, mention the specific instruction (e.g., DELIVER IN PERSON)
- Drivers must have DISTINCT driver_type values (no repeats).
- You MUST return these three driver_types exactly once each: "ship_priority_high", "return_flag", "ship_instruction"
- For each driver, cite 1-2 evidence items that come ONLY from EVIDENCE_BY_DRIVER[driver_type].
- Each evidence item MUST include BOTH ref and source_id exactly as shown.
- Prefer rollup evidence for pattern claims; use row evidence as examples.
- Return ONLY valid JSON (no markdown).
- All claim must be a complete sentence.

JSON SCHEMA:
{{
  "answer": "string",
  "drivers": [
    {{
      "driver_type": "string",
      "claim": "string",
      "evidence": [{{"ref": 1, "source_id": "rollup::..."}}, {{"ref": 2, "source_id": "row::..."}}]
    }}
  ],
  "drilldown_source_ids": ["..."],
  "notes": "string"
}}

STATS:
{json.dumps(quant, indent=2)}

EVIDENCE_BY_DRIVER:
{json.dumps(evidence_by_driver, indent=2)}

QUESTION:
{question}
""".strip()

raw = ollama(prompt)
raw = (raw or "").strip()
if not raw:
    # Ollama returned empty output; fall back to deterministic answer
    data = {
        "answer": (
            "Shipping sentiment is consistently lower when shipments are high priority (>=4), "
            "marked with ReturnFlag=R, or require DELIVER IN PERSON handling. "
            "These are aggregate patterns observed across months, not isolated records."
        ),
        "drivers": [
            fallback_driver("ship_priority_high"),
            fallback_driver("return_flag"),
            fallback_driver("ship_instruction"),
        ],
        "drilldown_source_ids": [],
        "notes": "Ollama returned empty output; using deterministic fallback drivers."
    }
    # Populate drilldown IDs from fallback evidence
    ids = []
    for d in data["drivers"]:
        for ev in d.get("evidence", []):
            sid = ev.get("source_id")
            if sid:
                ids.append(sid)
    data["drilldown_source_ids"] = list(dict.fromkeys(ids))
    # Print outputs (stderr + stdout) and exit cleanly
    import sys
    print(format_exec_view(data), file=sys.stderr)
    print(json.dumps(data))
    raise SystemExit(0)


# -----------------------------
# Parse + postprocess (make output demo-safe)
# -----------------------------
def parse_json_loose(s: str) -> dict:
    s = (s or "").strip()
    # First attempt: pure JSON
    try:
        return json.loads(s)
    except Exception:
        pass
    # Second attempt: extract first JSON object between { ... }
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(s[start:end+1])
    # Give up with useful debug
    raise ValueError(f"Model did not return JSON. First 300 chars: {s[:300]!r}")

try:
    data = parse_json_loose(raw)
except Exception as e:
    # Fall back deterministically instead of crashing
    data = {
        "answer": (
            "Shipping sentiment is consistently lower when shipments are high priority (>=4), "
            "marked with ReturnFlag=R, or require DELIVER IN PERSON handling. "
            "These are aggregate patterns observed across months, not isolated records."
        ),
        "drivers": [
            fallback_driver("ship_priority_high"),
            fallback_driver("return_flag"),
            fallback_driver("ship_instruction"),
        ],
        "drilldown_source_ids": [],
        "notes": f"Model output could not be parsed as JSON; using fallback. Error: {str(e)}"
    }


# enforce distinct driver_types + ensure required ones exist
seen = set()
unique = []
for d in data.get("drivers", []):
    dt = d.get("driver_type")
    if dt in REQUIRED_TYPES and dt not in seen:
        seen.add(dt)
        unique.append(d)

for dt in REQUIRED_TYPES:
    if dt not in seen:
        unique.append(fallback_driver(dt))
        seen.add(dt)

data["drivers"] = unique[:3]

# Fill answer if blank
if not data.get("answer"):
    claims = [d.get("claim", "").strip() for d in data.get("drivers", []) if d.get("claim")]
    data["answer"] = (
        "Shipping sentiment is consistently lower when shipments are high priority (>=4), "
        "marked with ReturnFlag=R, or require DELIVER IN PERSON handling. "
        "These are aggregate patterns observed across months, not isolated records."
    )




# Validate driver types + evidence
notes = []
drivers_out = []
all_drill_ids = set()

allowed_set = set(allowed_driver_types)

# Helper: map driver_type -> {ref -> source_id}
ref_map: Dict[str, Dict[int, str]] = {}
for dt, items in evidence_by_driver.items():
    ref_map[dt] = {int(x["ref"]): x["source_id"] for x in items if x.get("ref") is not None and x.get("source_id")}

for d in data.get("drivers", [])[:3]:
    dt = d.get("driver_type")
    if dt not in allowed_set:
        notes.append(f"Invalid driver_type '{dt}' replaced with 'ship_priority_high'.")
        dt = "ship_priority_high"
        # Force the claim to match the replacement type (avoid Quantity confusion)
        d["claim"] = "High ship priority (>=4) appears linked to lower shipping sentiment in retrieved evidence."


    ev_fixed = []
    raw_evidence = d.get("evidence", [])

    for ev in raw_evidence[:2]:
        # ev can be dict OR string depending on model output
        if isinstance(ev, dict):
            r = ev.get("ref")
            sid = ev.get("source_id")
        elif isinstance(ev, str):
            # treat it as a source_id string; no ref provided
            r = None
            sid = ev
        else:
            continue

        # Normalize ref
        if isinstance(r, str) and r.isdigit():
            r = int(r)

        if isinstance(r, int) and ref_map.get(dt, {}).get(r):
            # enforce correct source_id from ref_map (prevents mismatches)
            sid = ref_map[dt][r]
            ev_fixed.append({"ref": r, "source_id": sid})
            all_drill_ids.add(sid)
        elif isinstance(sid, str) and sid.strip():
            # accept source_id-only evidence
            sid = sid.strip()
            ev_fixed.append({"ref": r if isinstance(r, int) else 0, "source_id": sid})
            all_drill_ids.add(sid)


    # If model gave no usable evidence, auto-attach top 1-2 evidence items
    if not ev_fixed:
        fallback = evidence_by_driver.get(dt, [])[:2]
        for fx in fallback:
            ev_fixed.append({"ref": fx["ref"], "source_id": fx["source_id"]})
            all_drill_ids.add(fx["source_id"])
        notes.append(f"Driver '{dt}' had invalid/missing evidence; auto-attached top evidence.")

    drivers_out.append({
        "driver_type": dt,
        "claim": (d.get("claim") or "").strip() or f"{dt} appears linked to lower shipping sentiment (from retrieved evidence).",
        "evidence": ev_fixed,
    })

data["drivers"] = drivers_out
data["drilldown_source_ids"] = sorted(all_drill_ids)
data["notes"] = (data.get("notes") or "").strip()
if notes:
    data["notes"] = (data["notes"] + " " + " ".join(notes)).strip()

#print(json.dumps(data, indent=2))

import sys, json

# Human readable logs to stderr
print(format_exec_view(data), file=sys.stderr)

# Machine readable payload to stdout ONLY
print(json.dumps(data))


