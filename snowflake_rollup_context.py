import os
from dotenv import load_dotenv
import snowflake.connector

load_dotenv(".env", override=True)

ROLLUP_SQL = """
SELECT
  TO_VARCHAR(DATE_TRUNC('MONTH', ORDER_DATE), 'YYYY-MM-01') AS MONTH,
  L_RETURNFLAG,
  O_SHIPPRIORITY,
  L_SHIPINSTRUCT,
  COUNT(*) AS ORDER_COUNT,
  AVG(SHIP_SENTIMENT) AS AVG_SENTIMENT
FROM SALES_DEMO_CORTEX_V2.PUBLIC.VW_CUSTOMER_SHIP
GROUP BY 1,2,3,4
ORDER BY AVG_SENTIMENT ASC
LIMIT 25;
"""

def fetch_rollup_context() -> str:
    ctx = snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        warehouse=os.environ["SNOWFLAKE_WAREHOUSE"],
        database=os.environ["SNOWFLAKE_DATABASE"],
        schema=os.environ["SNOWFLAKE_SCHEMA"],
        role=os.environ.get("SNOWFLAKE_ROLE"),
    )
    try:
        cur = ctx.cursor()
        cur.execute(ROLLUP_SQL)
        rows = cur.fetchall()
        # Render as compact text table (LLM-friendly)
        lines = ["MONTH | RETURN | PRIORITY | INSTRUCTION | ORDER_COUNT | AVG_SENTIMENT"]
        for r in rows:
            lines.append(f"{r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {float(r[5]):.4f}")
        return "\n".join(lines)
    finally:
        try:
            cur.close()
        except Exception:
            pass
        ctx.close()
