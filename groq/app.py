import streamlit as st
import os

from dotenv import load_dotenv
load_dotenv()

# LLM
from langchain_groq import ChatGroq

# Loader
from langchain_community.document_loaders import WebBaseLoader

# Embeddings
from langchain_community.embeddings import OllamaEmbeddings

# Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vector store
from langchain_community.vectorstores import FAISS

# Chains
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,)

from langchain_classic.chains import create_retrieval_chain

# Prompt
from langchain_core.prompts import ChatPromptTemplate


# API KEY
groq_api_key = os.getenv("GROQ_API_KEY")

# Initialize once
if "vector" not in st.session_state:
    st.session_state.embeddings = OllamaEmbeddings(model="nomic-embed-text")  # ✅ correct

    st.session_state.loader = WebBaseLoader("https://groq.com/blog")
    st.session_state.documents = st.session_state.loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = splitter.split_documents(st.session_state.documents)

    st.session_state.vector = FAISS.from_documents(
        docs,
        st.session_state.embeddings
    )


st.title("🔎 Groq Blog Search")

# LLM
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model="llama-3.1-8b-instant",  # ✅ correct
    temperature=0
)

# Prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question based ONLY on the context.

<context>
{context}
</context>

Question: {input}
""")

# Retriever
retriever = st.session_state.vector.as_retriever()

# Document chain
document_chain = create_stuff_documents_chain(llm, prompt)

# Retrieval chain
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# UI
query = st.text_input("Enter your query:")

if query:
    with st.spinner("Searching..."):
        response = retrieval_chain.invoke({"input": query})

    st.write("### Response:")
    st.write(response["answer"])