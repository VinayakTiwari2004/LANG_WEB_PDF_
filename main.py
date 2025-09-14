import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import streamlit as st
from graph_workflow import build_graph
import asyncio
import sys

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

st.set_page_config(page_title="LangGraph Multi-Agent QnA", layout="wide")

st.title("🌐📄 Multi-Agent QnA System (LangGraph + Ollama + Verification)")

graph = build_graph()

# Input options
source_type = st.radio("Select source type", ["Website", "PDF"])
user_query = st.text_input("Enter your question:")

if source_type == "Website":
    url = st.text_input("Enter website URL:")
    if st.button("Ask Website Agent"):
        state = {"query": user_query, "source_type": "website", "source_input": url}
        result = graph.invoke(state)

        st.subheader("📝 Final Answer:")
        st.write(result["answer"])

        st.subheader("📊 Auto-Eval Metrics:")
        st.json(result["metrics"])

elif source_type == "PDF":
    uploaded_file = st.file_uploader("Upload PDF/Doc/Image", type=["pdf", "docx", "doc", "txt", "jpg", "png"])
    if uploaded_file and st.button("Ask PDF Agent"):
        file_path = f"./storage/{uploaded_file.name}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        state = {"query": user_query, "source_type": "pdf", "source_input": file_path}
        result = graph.invoke(state)

        st.subheader("📝 Final Answer:")
        st.write(result["answer"])

        st.subheader("📊 Auto-Eval Metrics:")
        st.json(result["metrics"])
