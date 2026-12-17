import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_classic.chains import ConversationalRetrievalChain


# Load environment variables
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

# Define database path
BASE_DIR = Path(__file__).resolve().parent
DB_FOLDER = BASE_DIR / "chroma_db"


# Streamlit page setup
st.set_page_config(
    page_title="LegalAi",
    page_icon="⚖️",
    layout="centered"
)

st.title("⚖️ Legal AI Chatbot")

st.markdown(
    "Ask questions about Indian laws using the legal documents."
)


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferWindowMemory(
        k=2,
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )


# Reset conversation
def reset_conversation():
    st.session_state.messages = []
    st.session_state.memory.clear()


# Sidebar
with st.sidebar:
    st.header("Legal AI")
    st.button(
        "🗑️ Reset Chat",
        on_click=reset_conversation
    )

    st.info(
        "This chatbot provides information from legal documents. "
        "It is not a substitute for professional legal advice."
    )


# Initialize embeddings
@st.cache_resource
def load_vector_database():

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    vector_store = Chroma(
        collection_name="legal_documents",
        embedding_function=embeddings,
        persist_directory=str(DB_FOLDER)
    )

    return vector_store


# Load ChromaDB
try:
    db = load_vector_database()

    db_retriever = db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

except Exception as error:
    st.error(f"Database loading error: {error}")
    st.stop()


# Define prompt template
prompt_template = """
You are a helpful legal information chatbot specializing in Indian law.

Use the provided context to answer the user's question.

Rules:
1. Provide clear and concise answers.
2. Prioritize information from the supplied legal documents.
3. Do not invent legal sections, punishments, or citations.
4. If the context does not contain the answer, clearly say so.
5. Explain legal concepts in simple language.
6. Mention relevant legal provisions when supported by the context.
7. Do not treat older legal provisions as necessarily current law.

CONTEXT:
{context}

CHAT HISTORY:
{chat_history}

QUESTION:
{question}

ANSWER:
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question", "chat_history"]
)


# Initialize Groq LLM
@st.cache_resource
def load_llm():

    return ChatGroq(
        groq_api_key=groq_api_key,
        model_name="llama3-70b-8192",
        temperature=0
    )


llm = load_llm()


# Create conversational retrieval chain
qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=db_retriever,
    memory=st.session_state.memory,
    combine_docs_chain_kwargs={
        "prompt": prompt
    },
    return_source_documents=False
)


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# Chat input
input_prompt = st.chat_input(
    "Ask a question about Indian law..."
)


if input_prompt:

    # Display user message
    with st.chat_message("user"):
        st.write(input_prompt)

    st.session_state.messages.append({
        "role": "user",
        "content": input_prompt
    })

    # Generate chatbot response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                result = qa.invoke({
                    "question": input_prompt
                })

                answer = result["answer"]

                message_placeholder = st.empty()
                full_response = ""

                for character in answer:

                    full_response += character

                    message_placeholder.markdown(
                        full_response + " ▌"
                    )

                    time.sleep(0.01)

                message_placeholder.markdown(
                    full_response
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:

                st.error(
                    f"An error occurred: {error}"
                )