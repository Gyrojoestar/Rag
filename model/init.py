from re import S
from typing import Annotated, List, TypedDict
from xml.dom.pulldom import END_DOCUMENT

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, CrossEncoder
from sqlalchemy import text
from sqlalchemy.orm import Session
from collections import defaultdict
import json
from google import genai
from transformers import WordpieceTokenizer
import time

from backend.database.conn import engine
from process.query import get_company_names

LLM_MODEL = "qwen3.5:4b-q4_k_m"
MAX_COMPANY_COUNT = 5
checkpointer = MemorySaver()
JUDGE_MODEL = "gemini-3.5-flash-lite"
client = genai.Client()
TOP_K_CHUNKS = 5

print("Loading embedding model...", flush=True)
vectorizer = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

company_name_list = get_company_names()


# ------ State ------
# everything except messages without reducer, "last write wins"
class AgentState(TypedDict):
    """
    Represents state for the RAG
    Attributes:
        messages: all messages
        chunks: initial list of chunks, returned by `retrieve_node()`
        reranked_chunks: final list of chunks after passing thru the reranker model, returned by `rerank_node()`
        answer_unavailable: whether the best chunk is above the threshold, returned by `retrieve_node()`
        companies: all companies mentioned in the user's question, returned by `extract_companies_node()`
    """

    messages: Annotated[List[AnyMessage], add_messages]
    chunks: List[str]
    reranked_chunks: List[str]
    answer_unavailable: bool
    companies: List[str]


# ------ Gemini Output Schema ------
class CompanyList(BaseModel):
    companies: list[str]


# ------ Tools ------

# @tool
# def response_tool(state: AgentState) -> str:
#     """Return the final answer to the user as a summary of the top chunks."""


# ------ LLM ------
llm = ChatOllama(
    model=LLM_MODEL, temperature=0, verbose=True, num_ctx=4096, reasoning=False
)
print(f"Loaded model: {LLM_MODEL}")
# llm_with_tools = llm.bind_tools(tools)


# ------ Nodes ------
def retrieve_node(state: AgentState) -> dict:
    """
    get the top 10 chunks from each of the relevant companies in question, if score of top 1 chunk not above threshold, mark question as unanswerable
        
    Returns:
        chunks (list[str]): 10 * n number of chunks as a 1D list
        answer_unavailbale (bool): whether the most relevant chunk was above the acceptable threshold
    """
    
    embedded_query = vectorizer.encode(state["messages"][-1].content)
    companies = state["companies"]
    print("companies: ", companies)
    chunks_all_companies = []
    with Session(engine) as session:
        for company in companies:
            retrieve_top_k_query = text("""
                SELECT d.chunk, da.company_name, da.title, d.page_num, 1 - (d.embedding <=> :embedded_query) AS similarity
                FROM documents d
                JOIN doc_artifacts da ON d.artifact_id = da.id
                WHERE da.company_name = :company AND
                LENGTH(TRIM(d.chunk)) > 100
                ORDER BY d.embedding <=> :embedded_query
                LIMIT 10
                """)
            chunks_selected_companies = session.execute(
                retrieve_top_k_query,
                {"embedded_query": str(embedded_query.tolist()), "company": company},
            ).fetchall()
            chunks_all_companies.extend(chunks_selected_companies)
        # tune the threshold later, for now just check if the last chunk has similarity < 0.5, then no answer found
        # stop the chatbot as soon as bool flag is set to True
        if chunks_all_companies[0][4] < 0.5:
            answer_unavailable = True
        else:
            answer_unavailable = False
    return {"chunks": chunks_all_companies, "answer_unavailable": answer_unavailable}

def rerank_node(state: AgentState) -> dict:
    """
    max 5 chunks per company, rerank the chunks based on similarity score and return the top 10 chunks
    
    Returns:
        reranked_chunks(list[str]): 10 most relevant chunks according to the reranker model, sorted by reranker score (desc order)
    """

    company_count = defaultdict(int)
    chunk_question_pairs = []
    stored_chunks = []
    retrieved_chunks = state["chunks"]
    print(retrieved_chunks)
    # print(retrieved_chunks, flush=True)
    user_question = state["messages"][-1].content
    for row in retrieved_chunks:
        chunk, company_name, title, page_num, _ = row
        if company_count[company_name] < MAX_COMPANY_COUNT:
            chunk_info = f"Company: {company_name}\nChunk: {chunk}\nTitle: {title}\nPage Number: {page_num}"
            chunk_question_pairs.append((user_question, chunk_info))
            stored_chunks.append(row)
            company_count[company_name] += 1
    # rerank using cross encoder
    reranker_score = reranker.predict(chunk_question_pairs)
    reranked_chunks = []
    for i in range(len(chunk_question_pairs)):
        # use stored_chunks not chunk_question_pairs cause uses original list (not the capped one)
        chunk, company_name, title, page_num, _ = stored_chunks[i]
        reranked_chunks.append(
            (chunk, company_name, title, page_num, reranker_score[i])
        )
    reranked_chunks.sort(key=lambda x: x[4], reverse=True)

    return {"reranked_chunks": reranked_chunks[:TOP_K_CHUNKS]}


def answer_node(state: AgentState) -> dict:
    context = "\n\n".join(
        [
            f"Company: {company_name}\nChunk: {chunk}\nTitle: {title}\nPage Number: {page_num}"
            for chunk, company_name, title, page_num, _ in state["reranked_chunks"]
        ]
    )
    user_question = state["messages"][-1].content
    if state["answer_unavailable"]:
        answer = "Sorry, I could not find any relevant information."
        print(answer, flush=True)
        return {"messages": [AIMessage(content=answer)]}

    print("Generating answer...", flush=True)
    start_time = time.time()
    response = llm.invoke(
        [
            SystemMessage(content="""
                You are a helpful assistant that answers questions based on the provided context. 
                citing the title, company_name and page_number of the chunk used in your answer at the end of your answer in the format [title, company_name, page_number].
                """),
            HumanMessage(
                content=f"Context:\n{context}\n\nQuestion: {user_question}\nAnswer:"
            ),
        ]
    )
    print("Answer took", round(time.time() - start_time), "seconds", flush=True)

    return {"messages": [AIMessage(content=response.content)]}


def extract_companies_node(state: AgentState) -> list[str]:
    user_question = state["messages"][-1].content
    response = client.models.generate_content(
        model=JUDGE_MODEL,
        contents=f"Approved companies:\n {company_name_list}. Task: return all the approved companies that the question refers to.\nMap acronyms and nicknames to the approved name.\nWrite each name as it appears in the list.\n Return an empty list if none are found.\n\nQuestion: {user_question}",
        config={
            "response_mime_type": "application/json",
            "response_schema": CompanyList,
        },
    )
    list_as_str = response.text
    str_to_list = json.loads(list_as_str)
    companies_list = str_to_list["companies"]
    return {"companies": companies_list}


# routing
def route_after_retrieve(state: AgentState) -> str:
    if state["answer_unavailable"]:
        return "Answer Node"
    else:
        return "Rerank Node"


workflow = StateGraph(AgentState)

workflow.add_node("Retrieve Node", retrieve_node)
workflow.add_node("Rerank Node", rerank_node)
workflow.add_node("Answer Node", answer_node)
workflow.add_node("Extract Companies Node", extract_companies_node)

workflow.add_edge(START, "Extract Companies Node")
workflow.add_edge("Extract Companies Node", "Retrieve Node")
workflow.add_conditional_edges(
    "Retrieve Node",
    route_after_retrieve,
    {"Answer Node": "Answer Node", "Rerank Node": "Rerank Node"},
)

workflow.add_edge("Rerank Node", "Answer Node")
workflow.add_edge("Answer Node", END)

app = workflow.compile()

print("Running retrieval workflow...", flush=True)
result = app.invoke(
    {"messages": [HumanMessage(content="Tell me about Singapore Airlines and DBS.")]}
)
print("Final result:", result["messages"][-1].content, flush=True)
