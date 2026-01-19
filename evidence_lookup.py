import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv(".env", override=True)

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(os.environ["PINECONE_INDEX"])

def fetch_by_source_ids(source_ids):
    # Pinecone fetch expects ids list; returns dict with vectors
    resp = index.fetch(ids=source_ids)
    out = []
    vectors = resp.get("vectors", {})
    for sid in source_ids:
        v = vectors.get(sid)
        if not v:
            out.append({"source_id": sid, "found": False})
            continue
        meta = v.get("metadata", {}) or {}
        out.append({
            "source_id": sid,
            "found": True,
            "doc_type": meta.get("doc_type"),
            "text": meta.get("text", ""),
            "metadata": meta
        })
    return out
