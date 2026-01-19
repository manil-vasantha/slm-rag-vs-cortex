import os
import json
import subprocess

from cortex_client import cortex_complete
from snowflake_rollup_context import fetch_rollup_context

import streamlit as st
from dotenv import load_dotenv

from evidence_lookup import fetch_by_source_ids

# -----------------------------
# Setup
# -----------------------------
load_dotenv(".env", override=True)

st.set_page_config(page_title="SLM + RAG POC", layout="wide")
st.title("SLM + RAG-powered Snowflake Dashboard (POC)")

# -----------------------------
# Helpers
# -----------------------------
def run_rag_answer(question: str):
    """
    Runs rag_answer.py and parses the LAST JSON object printed (your RAW_JSON).
    We pass the question via env var so rag_answer can use it deterministically.
    """
    env = os.environ.copy()
    env["RAG_QUESTION"] = question.strip()

    p = subprocess.run(
        ["python", "rag_answer.py"],
        capture_output=True,
        text=True,
        env=env,
    )
    if p.returncode != 0:
        raise RuntimeError(p.stderr or p.stdout)

    # Parse the last JSON object in stdout (assumes rag_answer prints json.dumps(data) last)
    s = p.stdout.strip()
    start = s.rfind("{")
    if start == -1:
        raise RuntimeError("No JSON found in rag_answer output. Check rag_answer.py prints final JSON.")

    data = json.loads(p.stdout)
    return p.stdout, data

def badge(doc_type: str) -> str:
    if doc_type == "rollup":
        return "🧱 Rollup"
    if doc_type == "row":
        return "🔎 Row"
    return "📄 Evidence"

# -----------------------------
# UI
# -----------------------------
q = st.text_input("Ask a question", value="Why is shipping sentiment lower even when volumes are high?")

run = st.button("Run RAG Answer")

col1, col2 = st.columns([1.15, 0.85], gap="large")

if run:
    try:
        raw_out, data = run_rag_answer(q)
        # Build Cortex prompt (same question + rollup context)
        rollup_context = fetch_rollup_context()
        cortex_prompt = f"""
        You are an analytics assistant. Use ONLY the rollup table below (aggregates).
        Do not invent causal stories. State patterns and cite the exact rows you used.

        QUESTION:
        {q}

        ROLLUP_TABLE (lowest avg_sentiment examples):
        {rollup_context}

        Return:
        - Executive Summary (2 sentences)
        - 3 drivers (bullets)
        """

        cortex_resp = cortex_complete(cortex_prompt)

    except Exception as e:
        st.error(str(e))
        st.stop()

    # Left: Answer + Drivers
    with col1:
        st.subheader("Executive Summary")
        st.write(data.get("answer", ""))

        st.subheader("Drivers (with evidence)")
        drivers = data.get("drivers", []) or []
        for i, d in enumerate(drivers, 1):
            dtype = d.get("driver_type", "")
            claim = d.get("claim", "")
            st.markdown(f"**{i}) [{dtype}]** {claim}")

            ev = d.get("evidence", []) or []
            if ev:
                ids = [e.get("source_id") for e in ev if e.get("source_id")]
                st.caption("Evidence: " + ", ".join(ids))
            st.divider()

        notes = (data.get("notes") or "").strip()
        if notes:
            st.subheader("Notes")
            st.write(notes)

        with st.expander("Raw JSON"):
            st.json(data)

        with st.expander("rag_answer.py raw output"):
            st.text(raw_out)

    st.subheader("Cortex vs SLM+RAG (Side-by-side)")

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown("## 🟦 Cortex (Snowflake)")
        st.write(cortex_resp if cortex_resp else "No response from Cortex.")

    with right:
        st.markdown("## 🟩 SLM+RAG (Llama 3.2 + Pinecone)")

        # Executive summary
        st.markdown("**Executive Summary**")
        st.write(data.get("answer", ""))

        # Drivers (concise, no evidence here — evidence is below)
        st.markdown("**Drivers**")
        for d in data.get("drivers", []):
            st.markdown(f"- **{d['driver_type']}**: {d['claim']}")


    # Right: Drilldown Viewer
    with col2:
        st.subheader("Drilldown (source_id → evidence)")
        drill_ids_raw = data.get("drilldown_source_ids", []) or []
        # De-dupe while preserving order
        drill_ids = list(dict.fromkeys([x.strip() for x in drill_ids_raw if x and str(x).strip()]))


        if not drill_ids:
            st.info("No drilldown_source_ids returned.")
        else:
            def format_source_id(sid: str) -> str:
                # sid examples:
                # rollup::2024-10-01|None|4|DELIVER IN PERSON
                # row::97
                if sid.startswith("rollup::"):
                    rest = sid.split("rollup::", 1)[1]
                    parts = rest.split("|")
                    # month | return | priority | instruction
                    if len(parts) >= 4:
                        month, rflag, pri, instr = parts[0], parts[1], parts[2], parts[3]
                        return f"🧱 {month} | R={rflag} | P={pri} | {instr}"
                    return f"🧱 {rest}"
                if sid.startswith("row::"):
                    return f"🔎 {sid}"
                return sid

            selected = st.selectbox("Select a source_id", drill_ids, format_func=format_source_id)


            recs = fetch_by_source_ids([selected])
            r = recs[0] if recs else {"found": False, "source_id": selected}

            if not r.get("found"):
                st.error(f"Not found in Pinecone: {selected}")
            else:
                meta = r.get("metadata", {}) or {}

                st.markdown(f"**Type:** {badge(r.get('doc_type'))}")
                st.markdown(f"**source_id:** `{r.get('source_id')}`")

                # 🔑 Fix #2: Explicit pattern vs example labeling
                if r.get("doc_type") == "rollup":
                    st.caption("🧱 Pattern-level evidence (aggregate)")
                else:
                    st.caption("🔎 Example record (illustrative)")

                st.write(r.get("text", ""))

                with st.expander("Full metadata"):
                    st.json(meta)

