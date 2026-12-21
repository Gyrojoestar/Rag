import random

from huggingface_hub import repo_type_and_id_from_hf_id
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
import pandas as pd
import collections
from backend.database.conn import engine
from process.query import get_company_names
from process.eval_filters import is_good_chunk, is_different_enough

# Boolean flags
EXTRACT_SIMILAR_FLAG = True
EXTRACT_RANDOM_FLAG = False
EXTRACT_INTRA_FLAG = False

SIMILAR_CHUNK_PAIR_COUNT = 50
INTRA_CHUNK_PAIR_COUNT = 70
RANDOM_CHUNK_COUNT = 70
MAX_ATTTEMPT = 2000


def extract_similar() -> None:
    if EXTRACT_SIMILAR_FLAG == False:
        print(f"extract_similar skipped...")
        return None
    chunk_pairs = []
    attempts = 0
    with Session(engine) as session:
        """
        get random chunk with company name and cosine similarity score
        get the highest similarity chunk that is not from the same company and not the same chunk
        do it 5 times and append to a list of tuples (random_chunk_1, random_chunk_2, similarity_score)
        avoiding ultra high similarity chunks that have sim score differnce of less than 0.1

        """

        while len(chunk_pairs) < SIMILAR_CHUNK_PAIR_COUNT and attempts < MAX_ATTTEMPT:
            attempts = attempts + 1
            random_chunk_1 = session.execute(text("""
                                        SELECT d.id, d.artifact_id, d.chunk, da.company_name, d.page_num, d.embedding
                                        FROM documents d
                                        JOIN doc_artifacts da ON d.artifact_id = da.id
                                        ORDER BY RANDOM() LIMIT 1
                                        """)).fetchone()
            plan = (
                session.execute(
                    text("""
                EXPLAIN (ANALYZE, BUFFERS)
                SELECT d.id, d.artifact_id, d.chunk, da.company_name, d.page_num, 1 - (d.embedding <=> CAST(:target_embedding AS vector)) AS similarity
                                                        FROM documents d
                                                        JOIN doc_artifacts da ON d.artifact_id = da.id
                                                        WHERE d.id != :random_chunk_1_id
                                                            AND da.company_name != :random_chunk_1_company
                                                        ORDER BY d.embedding <=> :target_embedding ASC
                                                        LIMIT 1
                """),
                    {
                        "random_chunk_1_id": random_chunk_1[0],
                        "random_chunk_1_company": random_chunk_1[3],
                        "target_embedding": random_chunk_1[5],
                    },
                )
                .scalars()
                .all()
            )

            print("\n".join(plan))
            most_similar_chunk = session.execute(
                text("""
                                        SELECT d.id, d.artifact_id, d.chunk, da.company_name, d.page_num, 1 - (d.embedding <=> CAST(:target_embedding AS vector)) AS similarity
                                        FROM documents d
                                        JOIN doc_artifacts da ON d.artifact_id = da.id
                                        WHERE d.id != :random_chunk_1_id
                                            AND da.company_name != :random_chunk_1_company
                                        ORDER BY d.embedding <=> :target_embedding ASC
                                        LIMIT 1
                                        """),
                {
                    "random_chunk_1_id": random_chunk_1[0],
                    "random_chunk_1_company": random_chunk_1[3],
                    "target_embedding": random_chunk_1[5]
                },
            ).fetchone()
            if most_similar_chunk is None:
                continue
            if not is_good_chunk(random_chunk_1[2]) or not is_good_chunk(most_similar_chunk[2]):
                continue
            if not is_different_enough(random_chunk_1[2], most_similar_chunk[2]):
                continue
            # Avoid ultra high similarity chunks with a difference of less than 0.05
            chunk_pairs.append(
                (
                    random_chunk_1[0],
                    random_chunk_1[2],
                    random_chunk_1[3],
                    random_chunk_1[1],
                    random_chunk_1[4],
                    most_similar_chunk[0],
                    most_similar_chunk[2],
                    most_similar_chunk[3],
                    most_similar_chunk[1],
                    most_similar_chunk[4],
                    most_similar_chunk[5],
                )
            )  # Append as a tuple (random_chunk_1, most_similar_chunk, similarity_score)
    # convert to csv
    print(chunk_pairs)
    df = pd.DataFrame(chunk_pairs, columns=["chunk_1_id", "chunk_1_text", "chunk_1_company", "chunk_1_document_id", "chunk_1_page",
"chunk_2_id", "chunk_2_text", "chunk_2_company", "chunk_2_document_id", "chunk_2_page", "similarity"])
    df.to_csv("most_similar_chunk_pairs.csv", index=False)

def extract_random() -> None:
    if EXTRACT_RANDOM_FLAG == False:
        print(f"extract_random skipped...")
        return None
    attempts = 0
    random_chunks = []
    company_names = get_company_names()
    with Session(engine) as session:
        while len(random_chunks) < RANDOM_CHUNK_COUNT and attempts < MAX_ATTTEMPT:
            attempts = attempts + 1
            for company_name in company_names:
                random_chunk = session.execute(
                    text("""
                            SELECT d.id, d.artifact_id, da.company_name, d.chunk, d.page_num FROM documents d
                            JOIN doc_artifacts da ON d.artifact_id = da.id
                            WHERE company_name = :company_name
                            ORDER BY RANDOM()
                            LIMIT 1
                            """),
                    {"company_name": company_name, "random_chunk_count": RANDOM_CHUNK_COUNT}
                ).fetchone()
                if not is_good_chunk(random_chunk[2]):
                    continue
                random_chunks.append(
                    (
                        random_chunk[0],
                        random_chunk[3],
                        random_chunk[2],
                        random_chunk[1],
                        random_chunk[4],
                    )
                )  # Append as a tuple (chunk, company_name)

        # save with company name as csv
        df = pd.DataFrame(
            random_chunks, columns=["chunk_id", "chunk_text", "company", "document_id", "page"]
        )
        df.to_csv("random_chunks.csv", index=False)

def extract_intra() -> None:
    """one company one annual report"""
    if EXTRACT_INTRA_FLAG == False:
        print(f"extract_intra skipped...")
        return None
    attempts = 0
    intra_chunk_pairs = []
    with Session(engine) as session:
        while len(intra_chunk_pairs) < INTRA_CHUNK_PAIR_COUNT and attempts < MAX_ATTTEMPT:
            attempts = attempts + 1
            random_chunk_1 = session.execute(text("""
                SELECT d.id, d.artifact_id, d.chunk, da.company_name, d.page_num, d.embedding
                FROM documents d
                JOIN doc_artifacts da ON d.artifact_id = da.id
                ORDER BY RANDOM() LIMIT 1
            """)).fetchone()
            random_intra_similar_chunk = session.execute(text("""
                                                    SELECT d.id, d.artifact_id, d.chunk, da.company_name, d.page_num, 1 - (d.embedding <=> CAST(:target_embedding AS vector)) AS similarity
                                                    FROM documents d
                                                    JOIN doc_artifacts da ON d.artifact_id = da.id
                                                    WHERE d.id != :random_chunk_1_id
                                                        AND da.company_name = :random_chunk_1_company
                                                        AND ABS(d.page_num - :random_chunk_1_page_num) > 50
                                                    ORDER BY RANDOM()
                                                    LIMIT 1
                                                    """), {
                "random_chunk_1_id": random_chunk_1[0],
                "random_chunk_1_company": random_chunk_1[3],
                "random_chunk_1_page_num": random_chunk_1[4],
                "target_embedding": str(random_chunk_1[5]),
            }
                                                    ).fetchone()
            if random_intra_similar_chunk is None:
                continue
            if not is_good_chunk(random_chunk_1[2]) and not is_good_chunk(random_intra_similar_chunk[2]):
                continue
            if not is_different_enough(random_chunk_1[2], random_intra_similar_chunk[2]):
                continue
            intra_chunk_pairs.append(
                (
                    random_chunk_1[0],
                    random_chunk_1[1],
                    random_chunk_1[3],
                    random_chunk_1[2],
                    random_chunk_1[4],
                    random_intra_similar_chunk[0],
                    random_intra_similar_chunk[1],
                    random_intra_similar_chunk[3],
                    random_intra_similar_chunk[2],
                    random_intra_similar_chunk[4],
                    random_intra_similar_chunk[5],
                )
            )
        df = pd.DataFrame(
            intra_chunk_pairs,
            columns=[
                "chunk_1_id",
                "chunk_1_text",
                "chunk_1_company",
                "chunk_1_document_id",
                "chunk_1_page",
                "chunk_2_id",
                "chunk_2_text",
                "chunk_2_company",
                "chunk_2_document_id",
                "chunk_2_page",
                "similarity",
            ],
        )
        df.to_csv("intra_chunk_pairs.csv", index=False)


extract_similar()
extract_random()
extract_intra()
