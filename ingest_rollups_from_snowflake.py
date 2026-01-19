import os
import pandas as pd
from dotenv import load_dotenv
import snowflake.connector
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv(".env", override=True)

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(os.environ["PINECONE_INDEX"])

ctx = snowflake.connector.connect(
    account=os.environ["SNOWFLAKE_ACCOUNT"],
    user=os.environ["SNOWFLAKE_USER"],
    password=os.environ["SNOWFLAKE_PASSWORD"],
    warehouse=os.environ["SNOWFLAKE_WAREHOUSE"],
    database=os.environ["SNOWFLAKE_DATABASE"],
    schema=os.environ["SNOWFLAKE_SCHEMA"],
    role=os.environ.get("SNOWFLAKE_ROLE"),
)

SQL = """
SELECT
  TO_VARCHAR(DATE_TRUNC('MONTH', ORDER_DATE), 'YYYY-MM-01') AS MONTH,
  L_RETURNFLAG,
  O_SHIPPRIORITY,
  L_SHIPINSTRUCT,
  COUNT(*) AS ORDER_COUNT,
  AVG(SHIP_SENTIMENT) AS AVG_SENTIMENT
FROM SALES_DEMO_CORTEX_V2.PUBLIC.VW_CUSTOMER_SHIP
GROUP BY 1,2,3,4
ORDER BY 1 DESC
LIMIT 500;
"""

df = pd.read_sql(SQL, ctx)
print("Rollup rows fetched:", len(df))

def rollup_to_text(r):
    return (
        f"ROLLUP (aggregate). Month={r.MONTH}. "
        f"ReturnFlag={r.L_RETURNFLAG}. ShipPriority={r.O_SHIPPRIORITY}. "
        f"ShipInstruction={r.L_SHIPINSTRUCT}. "
        f"OrderCount={int(r.ORDER_COUNT)}. AvgSentiment={float(r.AVG_SENTIMENT):.4f}."
    )

texts = [rollup_to_text(r) for r in df.itertuples(index=False)]
vectors = embedder.encode(texts, normalize_embeddings=True).tolist()

to_upsert = []
for r, text, vec in zip(df.itertuples(index=False), texts, vectors):
    rid = f"{r.MONTH}|{r.L_RETURNFLAG}|{r.O_SHIPPRIORITY}|{r.L_SHIPINSTRUCT}"
    meta = {
        "doc_type": "rollup",
        "month": str(r.MONTH),
        "return_flag": str(r.L_RETURNFLAG),
        "ship_priority": int(r.O_SHIPPRIORITY),
        "ship_instruction": str(r.L_SHIPINSTRUCT),
        "order_count": int(r.ORDER_COUNT),
        "avg_sentiment": float(r.AVG_SENTIMENT),
        "text": text,
    }
    to_upsert.append((f"rollup::{rid}", vec, meta))

BATCH = 100
for i in range(0, len(to_upsert), BATCH):
    index.upsert(vectors=to_upsert[i:i+BATCH])
    print("Upserted:", min(i+BATCH, len(to_upsert)), "/", len(to_upsert))

print("Rollup ingest done.")
