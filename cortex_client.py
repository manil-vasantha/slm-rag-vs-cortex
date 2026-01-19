import os
from dotenv import load_dotenv
import snowflake.connector

load_dotenv(".env", override=True)

def cortex_complete(prompt: str) -> str:
    """
    Calls Snowflake Cortex COMPLETE. You MUST set CORTEX_MODEL in .env
    to the exact model name you used in your Snowflake demo.
    """
    model = os.getenv("CORTEX_MODEL", "").strip()
    if not model:
        raise RuntimeError("Set CORTEX_MODEL in .env (use the same Cortex model as your Snowflake demo).")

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
        # Parameterized query to avoid quoting headaches
        sql = "SELECT SNOWFLAKE.CORTEX.COMPLETE(%s, %s) AS RESPONSE"
        cur.execute(sql, (model, prompt))
        row = cur.fetchone()
        return (row[0] or "").strip()
    finally:
        try:
            cur.close()
        except Exception:
            pass
        ctx.close()
