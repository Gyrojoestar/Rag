import json
from datetime import datetime
from pathlib import Path
import string
import random
import pandas as pd

import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from backend.database.conn import insert_document_with_hybrid_tokens

import hashlib
import re

vectorizer = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "config" / "blue_chips.json"
PDF_DIRECTORY = PROJECT_ROOT / "data" / "raw_pdfs"

chunker = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120,
    length_function=len,
    is_separator_regex=False,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def clean_page_text(page_text):
    # Join lines the PDF only wrapped, keep real paragraph breaks
    return re.sub(r"(?<!\n)\n(?!\n)", " ", page_text)

def build_embedding_text(company_name, title, chunk_text):
    return "Company: " + company_name + "\nTitle: " + title + "\n" + chunk_text

# Drop repeated chunks inside one document
def remove_duplicate_chunks(
    chunks: list[str],
    page_nums: list[int],
) -> tuple[list[str], list[str]]:
    """Keep only the first copy of each chunk, ignoring case and extra whitespace."""
    if not (
        len(chunks)
        == len(page_nums)
    ):
        raise ValueError(
            "Chunks, page numbers, and embeddings must have matching lengths."
        )

    seen_keys = set()
    unique_chunks = []
    unique_page_nums = []

    for index in range(len(chunks)):
        normalised_text = " ".join(chunks[index].lower().split())
        page_chunk_key = (page_nums[index], normalised_text)
        if page_chunk_key in seen_keys:
            continue  # already stored this one, skip it

        seen_keys.add(page_chunk_key)
        unique_chunks.append(chunks[index])
        unique_page_nums.append(page_nums[index])

    return unique_chunks, unique_page_nums

def extract_pdf_text(pdf_path: Path) -> tuple[list[str], list[int]]:
    with pdf_path.open("rb") as file:
        pdf_reader = PyPDF2.PdfReader(file)

        # Encrypted PDFs can't be read without a password
        if pdf_reader.is_encrypted:
            raise ValueError("PDF is encrypted")

        page_texts = []
        page_nums = []
        for page_num, page in enumerate(pdf_reader.pages, start=1):
            text = page.extract_text() or ""
            # Postgres can't store NUL characters, so remove them
            text = text.replace("\x00", "")
            if text.strip():
                page_texts.append(text)
                page_nums.append(page_num)

        return page_texts, page_nums


def chunk_pages(page_texts: list[str], page_nums: list[int]) -> tuple[list[str], list[int]]:
    if len(page_texts) != len(page_nums):
        raise ValueError("Page texts and page numbers must have matching lengths.")

    chunks = []
    chunk_page_nums = []
    # add page number to corresponding index of chunk in another list
    for page_text, page_num in zip(page_texts, page_nums):
        page_text = clean_page_text(page_text)
        page_chunks = chunker.split_text(page_text)
        chunks.extend(page_chunks)
        chunk_page_nums.extend([page_num] * len(page_chunks))

    return chunks, chunk_page_nums


def load_metadata_index(metadata_path: Path) -> dict:
    if not metadata_path.exists():
        raise FileNotFoundError(f"Required metadata file does not exist: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    return {
        (PROJECT_ROOT / rec["pdf_path"]).resolve(): rec
        for rec in records
        if "pdf_path" in rec
    }


def validate_and_load_metadata(pdf_path: Path, metadata_by_pdf: dict) -> tuple:
    metadata = metadata_by_pdf.get(pdf_path.resolve())
    if not metadata:
        raise ValueError(f"No metadata record matches PDF: {pdf_path.relative_to(PROJECT_ROOT)}")

    broadcast_datetime = datetime.fromisoformat(
        metadata["broadcast_datetime"].replace("Z", "+00:00")
    )

    return (
        metadata["announcement_ref"],
        metadata["announcement_title"],
        metadata["company_name"],
        broadcast_datetime,
        metadata["submitted_by"],
        metadata["designation"],
    )


def process_pdf_for_storage(pdf_path: Path, metadata_by_pdf: dict) -> None:
    (
        announcement_ref,
        title,
        company_name,
        broadcast_datetime,
        submitted_by,
        designation,
    ) = validate_and_load_metadata(pdf_path, metadata_by_pdf)

    texts_to_embed = []

    page_texts, page_nums = extract_pdf_text(pdf_path)
    if not page_texts:
        raise ValueError(f"CRITICAL ERROR: PDF '{pdf_path.name}' yielded zero extractable text.")

    chunks, chunk_page_nums = chunk_pages(page_texts, page_nums)
    chunks, chunk_page_nums = remove_duplicate_chunks(chunks, chunk_page_nums)

    for chunk in chunks:
        texts_to_embed.append(build_embedding_text(company_name, title, chunk))
    embeddings = vectorizer.encode(texts_to_embed, batch_size=32)
    
    too_long_count = 0
    for text_to_embed in texts_to_embed:
        token_count = len(vectorizer.tokenizer.tokenize(text_to_embed))
        if token_count > vectorizer.max_seq_length:
            too_long_count = too_long_count + 1
    print(pdf_path.name, "chunks over token limit:", too_long_count, "of", len(texts_to_embed))

    content_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

    insert_document_with_hybrid_tokens(
        announcement_ref=announcement_ref,
        title=title,
        company_name=company_name,
        broadcast_datetime=broadcast_datetime,
        submitted_by=submitted_by,
        designation=designation,
        content_hash=content_hash,
        chunks=chunks,
        page_nums=chunk_page_nums,
        embeddings=embeddings,
    )


if __name__ == "__main__":
    metadata_by_pdf = load_metadata_index(METADATA_PATH)
    pdf_files = sorted(PDF_DIRECTORY.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {PDF_DIRECTORY}")
    else:
        print(f"Found {len(pdf_files)} PDFs in {PDF_DIRECTORY}. Starting ingestion...")

    for pdf_path in pdf_files:
        try:
            process_pdf_for_storage(pdf_path, metadata_by_pdf)
            print(f"Successfully stored {pdf_path.name} into PostgreSQL.")
        except (FileNotFoundError, KeyError, ValueError) as err:
            print(f"Skipping {pdf_path.name}: {err}")
