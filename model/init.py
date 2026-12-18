from typing import Annotated, List, TypedDict
from xml.dom.pulldom import END_DOCUMENT

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from sentence_transformers import SentenceTransformer
from sqlalchemy import text
from sqlalchemy.orm import Session
from collections import defaultdict

from backend.database.conn import engine

LLM_MODEL = "qwen3.5:4b-q4_k_m"
MAX_COMPANY_COUNT = 5
checkpointer = MemorySaver()

print("Loading embedding model...", flush=True)
vectorizer = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# ------ State ------
class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    chunks: List[str]
    reranked_chunks: List[str]
    answer_unavailable: bool


# ------ Tools ------

# @tool
# def response_tool(state: AgentState) -> str:
#     """Return the final answer to the user as a summary of the top chunks."""


# ------ LLM ------
llm = ChatOllama(model=LLM_MODEL, temperature=0, verbose=True, num_ctx=2048)
# llm_with_tools = llm.bind_tools(tools)


# ------ Nodes ------
# top 100 chunks(assuming one company makes one announcement)
def retrieve_node(state: AgentState) -> dict:
    embedded_query = vectorizer.encode(state["messages"][-1].content)
    chunks_all_companies = []
    with Session(engine) as session:
        retrieve_top_k_query = text("""
            SELECT d.chunk, da.company_name, 1 - (d.embedding <=> :embedded_query) AS similarity
            FROM documents d
            JOIN doc_artifacts da ON d.artifact_id = da.id
            ORDER BY d.embedding <=> :embedded_query
            LIMIT 100
            """)
        chunks_all_companies = session.execute(
            retrieve_top_k_query, {"embedded_query": str(embedded_query.tolist())}
        ).fetchall()
        # tune the threshold later, for now just check if the last chunk has similarity < 0.5, then no answer found
        # stop the chatbot as soon as bool flag is set to True
        if chunks_all_companies[len(chunks_all_companies) - 1][2] < 0.5:
            answer_unavailable = True
        else:
            answer_unavailable = False
    return {"chunks": chunks_all_companies, "answer_unavailable": answer_unavailable}


# max 5 chunks per company, rerank the chunks based on similarity score and return the top 10 chunks
def rerank_node(state: AgentState) -> dict:
    company_count = defaultdict(int)
    reranked_chunks = []
    retrieved_chunks = state["chunks"]
    for chunk, company_name, similarity in retrieved_chunks:
        if company_count[company_name] < MAX_COMPANY_COUNT:
            reranked_chunks.append((chunk, company_name, similarity))
            company_count[company_name] += 1

    # Sort the reranked chunks by similarity in descending order and take the top 10
    reranked_chunks.sort(key=lambda x: x[2], reverse=True)
    reranked_chunks = reranked_chunks[:10]

    return {"reranked_chunks": reranked_chunks}


def answer_node(state: AgentState) -> dict:
    context = "\n\n".join(
        [
            f"Company: {company_name}\nChunk: {chunk}\nSimilarity: {similarity:.4f}"
            for chunk, company_name, similarity in state["reranked_chunks"]
        ]
    )
    user_question = state["messages"][-1].content
    if state["answer_unavailable"]:
        answer = "Sorry, I could not find any relevant information."
        print(answer, flush=True)
        return {
            "messages": [AIMessage(content=answer)]
        }

    print("Generating answer...", flush=True)
    response = llm.invoke(
        [
            SystemMessage(
                content="You are a helpful assistant that answers questions based on the provided context."
            ),
            HumanMessage(
                content=f"Context:\n{context}\n\nQuestion: {user_question}\nAnswer:"
            ),
        ]
    )

    print(response.content, flush=True)
    return {"messages": [AIMessage(content=response.content)]}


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

workflow.add_edge(START, "Retrieve Node")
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
    {"messages": [HumanMessage(content="Tell me about Singapore Airlines.")]}
)
