import os
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv(".env", override=True)

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(os.environ["PINECONE_INDEX"])

queries = [
    "Which customers have the lowest shipping sentiment?",
    "Does return flag correlate with worse shipping sentiment?",
    "Do higher quantities have worse shipping sentiment?",
    "What shipping instructions show up in negative sentiment cases?"
]

for q in queries:
    qv = embedder.encode([q], normalize_embeddings=True).tolist()[0]
    res = index.query(vector=qv, top_k=5, include_metadata=True)

    print("\n==============================")
    print("Q:", q)
    print("Matches:", len(res.get("matches", [])))

    for i, m in enumerate(res["matches"], 1):
        meta = m.get("metadata", {})
        print(f"\n--- {i} {m.get('id')} score={m.get('score'):.4f}")
        print(meta.get("text", "")[:400])
