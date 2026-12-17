
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
import pandas as pd
import os
from dotenv import load_dotenv
import collections

# get any random chunk from the vector database, run cosine similarity on 
# the vector databse to find the top k chunks ( that are not from the same company) run a reranker 
# and combine them into a pair

load_dotenv()

POSTGRES_USER = os.getenv("POSTGRES_USER")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD")
POSTGRES_DB = os.getenv("POSTGRES_DB")
PORT = "5433"

chunk_pairs = []
company_count_dict = collections.defaultdict()

DATABASE_URL = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@localhost:{PORT}/{POSTGRES_DB}"
engine = create_engine(DATABASE_URL)
Session = sessionmaker(bind=engine)

with Session() as session:
   
   # get random chunk with company name and cosine similarity score
   # get the highest similarity chunk that is not from the same company and not the same chunk
   # do it 5 times and append to a list of tuples (random_chunk_1, random_chunk_2, similarity_score)
   # avoiding ultra high similarity chunks that have sim score differnce of less than 0.1
    while len(chunk_pairs) < 5:
        random_chunk_1 = session.execute(text("""
                                    SELECT d.chunk, da.company_name, 1 - (d.embedding <=> (SELECT embedding FROM documents WHERE chunk = d.chunk)) AS similarity
                                    FROM documents d
                                    JOIN doc_artifacts da ON d.artifact_id = da.id
                                    ORDER BY RANDOM() LIMIT 1
                                    """)).fetchone()
        
        cosine_similarity_query = session.execute(text("""
                                    SELECT d.chunk, da.company_name, 1 - (d.embedding <=> (SELECT embedding FROM documents WHERE chunk = :random_chunk_1)) AS similarity
                                    FROM documents d
                                    JOIN doc_artifacts da ON d.artifact_id = da.id
                                    WHERE d.chunk != :random_chunk_1
                                        AND da.company_name != :random_chunk_1_company
                                    ORDER BY similarity DESC
                                    LIMIT 1
                                    """), {"random_chunk_1": random_chunk_1[0], "random_chunk_1_company": random_chunk_1[1]}
                                    ).fetchone()
        # Avoid ultra high similarity chunks with a difference of less than 0.05
        if cosine_similarity_query and random_chunk_1[2] - cosine_similarity_query[2] >= 0.05:
            chunk_pairs.append((random_chunk_1[0], cosine_similarity_query[0], random_chunk_1[2] - cosine_similarity_query[2]))  # Append as a tuple (random_chunk_1, most_similar_chunk, similarity_score)

# convert to csv
df = pd.DataFrame(chunk_pairs, columns=["Random Chunk", "Most Similar Chunk", "Similarity Score Difference"])
df.to_csv("chunk_pairs.csv", index=False)
