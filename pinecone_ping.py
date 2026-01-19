import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
idx = pc.Index(os.environ["PINECONE_INDEX"])

stats = idx.describe_index_stats()
print("OK. Index stats:", stats)
