from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import Ollama
import streamlit as st
import os
from dotenv import load_dotenv


load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")

#Prompt Template

prompt=ChatPromptTemplate.from_messages([
    ("system","You are a helpful assistant that helps users to find information about the world.please answer the following question."),
    ("user","Question:{question}"),
])

#Streamlit Framework
st.title("Langchain Chatbot")
imput_text=st.text_input("Enter your question here")

#openAI LLM
llm=Ollama(model="gemma3")
output_parser=StrOutputParser()
chain=prompt | llm | output_parser

if imput_text:
    st.write(chain.invoke({"question":imput_text}))
