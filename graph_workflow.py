# graph_workflow.py
from langgraph.graph import StateGraph, END
from typing import TypedDict
from agents.website_agent import crawl_and_store_url
from agents.pdf_agent import ingest_document
from agents.llm_agent import query_local_llm
from agents.evaluator_agent import evaluate_answer, auto_eval
from core.utils import retrieve_context, store_documents

class AgentState(TypedDict):
    query: str
    source_type: str
    source_input: str
    collection_name: str
    context: str
    answer: str
    metrics: dict
    next: str

def router_node(state: AgentState):
    if state["source_type"] == "website":
        state["next"] = "website"
    elif state["source_type"] == "pdf":
        state["next"] = "pdf"
    else:
        raise ValueError(f"Unknown source_type: {state['source_type']}")
    return state

def website_node(state: AgentState):
    collection_name = "website_collection"
    docs = crawl_and_store_url(state["source_input"], collection_name)
    store_documents(docs, collection_name)
    state["collection_name"] = collection_name
    return state

def pdf_node(state: AgentState):
    result = ingest_document(state["source_input"])
    collection_id = result["collection_id"]
    docs = result.get("documents", [])
    store_documents(docs, collection_id)
    state["collection_name"] = collection_id
    return state

def llm_node(state: AgentState):
    # Retrieve top-k limited context (top_k=3)
    combined_context, docs = retrieve_context(state["query"], state["collection_name"], top_k=3)
    state["context"] = combined_context

    # If retrieve didn't find anything -> short-circuit
    if not combined_context or combined_context.strip() == "":
        state["answer"] = "⚠️ Not Supported by Context"
        state["metrics"] = {
            "faithfulness": 0.0,
            "relevance": 0.0,
            "fluency": 0.0,
            "hallucination_score": 1.0
        }
        return state

    # Call LLM safely (it will also check presence of query)
    raw_answer = query_local_llm(combined_context, state["query"])

    # verify & metrics -- pass docs list (full chunk texts) to evaluator
    verified_answer = evaluate_answer(raw_answer, docs)
    state["answer"] = verified_answer

    metrics = auto_eval(verified_answer, state["query"], docs)
    state["metrics"] = metrics
    return state


def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("router", router_node)
    workflow.add_node("website", website_node)
    workflow.add_node("pdf", pdf_node)
    workflow.add_node("llm", llm_node)
    workflow.set_entry_point("router")
    workflow.add_conditional_edges("router", lambda state: state["next"], {"website": "website", "pdf": "pdf"})
    workflow.add_edge("website", "llm")
    workflow.add_edge("pdf", "llm")
    workflow.add_edge("llm", END)
    return workflow.compile()
