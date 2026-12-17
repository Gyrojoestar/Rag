# extract 100 of random chunks of text from postgres database for rag evaluation using sqlalchemy

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker 
import os
from dotenv import load_dotenv
import pandas as pd
import collections

load_dotenv()

POSTGRES_USER = os.getenv("POSTGRES_USER")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD")
POSTGRES_DB = os.getenv("POSTGRES_DB")
PORT = "5433"

random_chunks = []
company_count_dict = collections.defaultdict()

DATABASE_URL = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@localhost:{PORT}/{POSTGRES_DB}"
engine = create_engine(DATABASE_URL)
Session = sessionmaker(bind=engine)

# Session is the name used for the class of the sessionmaker factory
# making sure only 10 chunks come from the same company to avoid bias in the evaluation of the RAG model
with Session() as session:
    company_names = session.execute(text("SELECT DISTINCT(company_name) FROM doc_artifacts")).fetchall()
    for company_name in company_names:
        company_name = company_name[0]  # Extract the string from the tuple
        result = session.execute(
            text("""
                    SELECT d.chunk FROM documents d
                    JOIN doc_artifacts da ON d.artifact_id = da.id
                    WHERE company_name = :company_name
                    ORDER BY RANDOM()
                    LIMIT 10
                    """),
            {"company_name": company_name}
        ).fetchall()
        
        print(result)
        
        for chunk in result:
            random_chunks.append((chunk, company_name))  # Append as a tuple (chunk, company_name)
    

# save with company name as csv

df = pd.DataFrame(random_chunks, columns=["chunks", "company_name"])
df.to_csv("random_chunks.csv", index=False)

