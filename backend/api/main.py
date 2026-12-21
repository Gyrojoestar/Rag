import json
import uuid
from datetime import datetime
from pathlib import Path
import hashlib

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from backend.database.conn import insert_document_with_hybrid_tokens, find_ref_by_hash
from model.init import app as rag_graph
from model.init import vectorizer
from process.vectorise import (
    PDF_DIRECTORY,
    build_embedding_text,
    chunk_pages,
    extract_pdf_text,
    remove_duplicate_chunks,
)

from fastapi.middleware.cors import CORSMiddleware
from langgraph.errors import GraphRecursionError

api = FastAPI(title="RAG Announcements API")

# Allow the frontend's address to call this API
api.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple in-memory record of background jobs
# job_id: "queued" / "processing" / "done" / "failed: ..."
jobs = {}
# Maximum lengths that match the columns in init.sql
MAX_REF_LENGTH = 64
MAX_COMPANY_LENGTH = 255
MAX_FILE_SIZE_BYTES = 400 * 1024 * 1024  # 400 MB


def validate_upload_fields(announcement_ref: str, company_name: str, file_bytes: bytes) -> None:
    """Check the inputs BEFORE saving the file, so the user gets an instant error."""
    if len(announcement_ref) > MAX_REF_LENGTH:
        raise HTTPException(status_code=400, detail="announcement_ref is too long")

    if len(company_name) > MAX_COMPANY_LENGTH:
        raise HTTPException(status_code=400, detail="company_name is too long")

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File is too large")

    # Real PDFs start with these 5 bytes, so this catches renamed non-PDF files
    if not file_bytes.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File is not a valid PDF")
    
# Ingest new pdf files
def ingest_pdf(job_id: str, pdf_path: Path, metadata: dict) -> None:
    """Runs in the background: read PDF -> chunk -> embed -> store in Postgres."""
    jobs[job_id] = "processing"

    try:
        # Text processing pipeline:
        
        # Get the text out of the PDF
        page_texts, page_nums = extract_pdf_text(pdf_path)
        if not page_texts:
            raise ValueError("PDF has no extractable text")

        # Split the text into chunks
        chunks, chunk_page_nums = chunk_pages(page_texts, page_nums)

        texts_to_embed = [
            build_embedding_text(metadata["company_name"], metadata["title"], chunk)
            for chunk in chunks
        ]
        embeddings = vectorizer.encode(texts_to_embed)
        chunk_text_embeddings = vectorizer.encode(
            chunks, batch_size=32, normalize_embeddings=True
        )

        # Remove duplicate chunks and embeddings
        chunks, chunk_page_nums, chunk_text_embeddings, embeddings = (
            remove_duplicate_chunks(
                chunks, chunk_page_nums, chunk_text_embeddings, embeddings
            )
        )
        
        # Save everything to the vector database
        insert_document_with_hybrid_tokens(
            announcement_ref=metadata["announcement_ref"],
            title=metadata["title"],
            company_name=metadata["company_name"],
            broadcast_datetime=metadata["broadcast_datetime"],
            submitted_by=metadata["submitted_by"],
            designation=metadata["designation"],
            content_hash=metadata["content_hash"],
            chunks=chunks,
            page_nums=chunk_page_nums,
            embeddings=embeddings,
        )

        jobs[job_id] = "done"

    except Exception as err:
        # Record the error so the client can see what went wrong
        jobs[job_id] = f"failed: {err}"


@api.post("/upload")
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    announcement_ref: str = Form(...),
    title: str = Form(...),
    company_name: str = Form(...),
    broadcast_datetime: str = Form(...),  # ISO format, e.g. 2026-10-26T09:30:00+08:00
    submitted_by: str = Form(...),
    designation: str = Form(...),
):
    # Only accept PDFs
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    # Convert the date string into a datetime object
    try:
        parsed_datetime = datetime.fromisoformat(broadcast_datetime.replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(status_code=400, detail="broadcast_datetime must be ISO format")

    # Save the uploaded file to disk (unique prefix avoids name clashes)
    job_id = str(uuid.uuid4())
    safe_name = Path(file.filename).name
    save_path = PDF_DIRECTORY / f"{job_id}_{safe_name}"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    file_bytes = await file.read()
    validate_upload_fields(announcement_ref, company_name, file_bytes)
    # Fingerprint of the file: identical files always give the same hash
    content_hash = hashlib.sha256(file_bytes).hexdigest()

    existing_ref = find_ref_by_hash(content_hash)

    # Same file already stored under a DIFFERENT announcement_ref
    if existing_ref is not None and existing_ref != announcement_ref:
        raise HTTPException(
            status_code=409,
            detail=f"This PDF was already uploaded as {existing_ref}",
        )
    save_path.write_bytes(file_bytes)

    # Bundle the metadata into one dictionary
    metadata = {
        "announcement_ref": announcement_ref,
        "title": title,
        "company_name": company_name,
        "broadcast_datetime": parsed_datetime,
        "submitted_by": submitted_by,
        "designation": designation,
        "content_hash": content_hash,
    }

    # Schedule the slow work to run AFTER we send the response
    jobs[job_id] = "queued"
    background_tasks.add_task(ingest_pdf, job_id, save_path, metadata)

    return {"job_id": job_id, "status": "queued"}


@api.get("/upload/{job_id}")
async def check_upload_status(job_id: str):
    status = jobs.get(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return {"job_id": job_id, "status": status}


# Streaming chat with Server-Sent Events (SSE)
class ChatRequest(BaseModel):
    question: str
    thread_id: str # unique identifier for each new conversation


async def sse_token_generator(question: str, thread_id: str):
    """Runs the LangGraph workflow and yields each LLM token as an SSE message."""
    inputs = {"messages": [HumanMessage(content=question)],
            "contexts": [],
            "reranked_contexts": [],
            "is_grounded": False,}

    # recursion_limit stops the groundedness -> router loop from running forever
    config = {"recursion_limit": 15,
              "configurable": {"thread_id": thread_id},}

    try:
        # stream_mode="messages" gives us (token_chunk, metadata) as the LLM generates
        async for message_chunk, metadata in rag_graph.astream(
            inputs, config=config, stream_mode="messages"
        ):
            # Only stream the final answer, not the router or the YES/NO judge
            node_name = metadata.get("langgraph_node")
            if node_name != "synthesis":
                continue

            token = message_chunk.content
            if not token:
                continue

            # SSE format is "data: <text>\n\n". JSON keeps newlines in tokens safe.
            payload = json.dumps({"token": token})
            yield f"data: {payload}\n\n"
    
    except GraphRecursionError:
        friendly_message = "I couldn't find enough information in the announcements to answer that."
        error_payload = json.dumps({"error": friendly_message})
        yield f"data: {error_payload}\n\n"

    except Exception as err:
        error_payload = json.dumps({"error": str(err)})
        yield f"data: {error_payload}\n\n"

    # Tell the client we are finished
    yield "data: [DONE]\n\n"


@api.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    return StreamingResponse(
        sse_token_generator(request.question, request.thread_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # stops proxies (e.g. nginx) buffering the stream
        },
    )