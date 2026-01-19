import os, json
import pandas as pd
from dotenv import load_dotenv
import snowflake.connector
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
embedder = SentenceTransformer(MODEL_NAME)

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

# TODO: Replace with YOUR canonical view (same logic as your Snowflake app)
SQL = """
SELECT
  CUSTOMER,
  ORDER_DATE,
  L_QUANTITY,
  L_RETURNFLAG,
  L_SHIPINSTRUCT,
  O_SHIPPRIORITY,
  SHIP_SENTIMENT
FROM SALES_DEMO_CORTEX_V2.PUBLIC.VW_CUSTOMER_SHIP
LIMIT 200;
"""

df = pd.read_sql(SQL, ctx)

def row_to_text(r):
    return (
        f"Customer={r.CUSTOMER}. "
        f"OrderDate={r.ORDER_DATE}. "
        f"Quantity={r.L_QUANTITY}. "
        f"ReturnFlag={r.L_RETURNFLAG}. "
        f"ShippingInstruction={r.L_SHIPINSTRUCT}. "
        f"ShipPriority={r.O_SHIPPRIORITY}. "
        f"ShippingSentimentScore={r.SHIP_SENTIMENT}."
    )
df["ROW_ID"] = df.index.astype(str)
texts = [row_to_text(r) for r in df.itertuples(index=False)]
vectors = embedder.encode(texts, normalize_embeddings=True).tolist()

to_upsert = []
for r, text, vec in zip(df.itertuples(index=False), texts, vectors):
    meta = {
        "doc_type": "row",
        "order_id": str(r.ORDER_ID),
        "order_date": str(r.ORDER_DATE),
        "region": str(r.REGION),
        "ship_type": str(r.SHIP_TYPE),
        "product_type": str(r.PRODUCT_TYPE),
        "sentiment_label": str(r.SENTIMENT_LABEL),
        "sentiment_score": float(r.SENTIMENT_SCORE) if r.SENTIMENT_SCORE is not None else None,
        "text": text,
    }
    to_upsert.append((f"row::{r.ORDER_ID}", vec, meta))

# Batch upsert
BATCH = 200
for i in range(0, len(to_upsert), BATCH):
    index.upsert(vectors=to_upsert[i:i+BATCH])
    print("Upserted", min(i+BATCH, len(to_upsert)), "of", len(to_upsert))

print("Done.")
