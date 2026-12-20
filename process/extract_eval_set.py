from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
import pandas as pd
import collections
from backend.database.conn import engine
from process.query import get_company_names

# Boolean flags
EXTRACT_SIMILAR_FLAG = False
EXTRACT_RANDOM_FLAG = False
EXTRACT_INTRA_FLAG = False


def extract_similar() -> None:
    if EXTRACT_SIMILAR_FLAG == False:
        print(f"extract_similar skipped...")
        return None
    chunk_pairs = []
    with Session(engine) as session:
        """
        get random chunk with company name and cosine similarity score
        get the highest similarity chunk that is not from the same company and not the same chunk
        do it 5 times and append to a list of tuples (random_chunk_1, random_chunk_2, similarity_score)
        avoiding ultra high similarity chunks that have sim score differnce of less than 0.1

        """

        while len(chunk_pairs) < 5:
            random_chunk_1 = session.execute(text("""
                                        SELECT d.id, d.chunk, da.company_name, d.embedding
                                        FROM documents d
                                        JOIN doc_artifacts da ON d.artifact_id = da.id
                                        ORDER BY RANDOM() LIMIT 1
                                        """)).fetchone()

            most_similar_chunk = session.execute(
                text("""
                                        SELECT d.chunk, da.company_name, 1 - (d.embedding <=> :target_embedding) AS similarity
                                        FROM documents d
                                        JOIN doc_artifacts da ON d.artifact_id = da.id
                                        WHERE d.id != :random_chunk_1_id
                                            AND da.company_name != :random_chunk_1_company
                                        ORDER BY d.embedding <=> :target_embedding ASC
                                        LIMIT 1
                                        """),
                {
                    "random_chunk_1_id": random_chunk_1[0],
                    "random_chunk_1_company": random_chunk_1[2],
                    "target_embedding": random_chunk_1[3]
                },
            ).fetchone()
            # Avoid ultra high similarity chunks with a difference of less than 0.05
            if most_similar_chunk and 1 - most_similar_chunk[2] >= 0.05:
                chunk_pairs.append(
                    (
                        random_chunk_1[1],
                        most_similar_chunk[0],
                        1 - most_similar_chunk[2],
                    )
                )  # Append as a tuple (random_chunk_1, most_similar_chunk, similarity_score)
    # convert to csv
    df = pd.DataFrame(chunk_pairs, columns=["Random Chunk", "Most Similar Chunk", "Similarity Score Difference"])
    df.to_csv("most_similar_chunk_pairs.csv", index=False)

def extract_random() -> None:
    if EXTRACT_RANDOM_FLAG == False:
        print(f"extract_random skipped...")
        return None
    random_chunks = []
    company_names = get_company_names()
    with Session(engine) as session:
        for company_name in company_names:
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

def extract_intra() -> None:
    """one company one annual report"""
    if EXTRACT_INTRA_FLAG == False:
        print(f"extract_intra skipped...")
        return None
    intra_chunk_pairs = []
    company_names = get_company_names()
    with Session(engine) as session:
        while len(intra_chunk_pairs)<10:
            random_chunk_1 = session.execute(text("""
                SELECT d.chunk, da.company_name, d.page_num, d.embedding
                FROM documents d
                JOIN doc_artifacts da ON d.artifact_id = da.id
                ORDER BY RANDOM() LIMIT 1
            """)).fetchone()
            random_intra_similar_chunk = session.execute(text("""
                                                    SELECT d.chunk, da.company_name, d.page_num, 1 - (d.embedding <=> :target_embedding) AS similarity
                                                    FROM documents d
                                                    JOIN doc_artifacts da ON d.artifact_id = da.id
                                                    WHERE d.chunk != :random_chunk_1
                                                        AND da.company_name = :random_chunk_1_company
                                                        AND ABS(d.page_num - :random_chunk_1_page_num) > 50
                                                    ORDER BY RANDOM()
                                                    LIMIT 1
                                                    """), {"random_chunk_1": random_chunk_1[0], "random_chunk_1_company": random_chunk_1[1], "random_chunk_1_page_num": random_chunk_1[2], "target_embedding": random_chunk_1[3]}
                                                    ).fetchone()
            assert random_chunk_1[1] == random_intra_similar_chunk[1], "2 chunks are not from the same company"
            intra_chunk_pairs.append((random_chunk_1, random_intra_similar_chunk, random_chunk_1[1]))
        df = pd.DataFrame(intra_chunk_pairs, columns=["chunk_1", "chunk_2", "company_name"])
        df.to_csv("intra_chunk_pairs.csv", index=False)


extract_similar()
extract_random()
extract_intra()
