import streamlit as st
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.messages import HumanMessage, AIMessage

# Load environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# Initialize LLM
llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama3-70b-8192")

# Define the prompt template
prompt_template = """
<s>[INST]You are a legal chatbot specializing in the Indian Penal Code. Answer the user's question accurately and concisely based on your knowledge. Keep responses short, professional, and do not generate new questions.
CHAT HISTORY:
{chat_history}
QUESTION:
{question}
ANSWER:
</s>[INST]
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["chat_history", "question"])

# Memory to keep last 2 turns
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferWindowMemory(k=2, memory_key="chat_history", return_messages=True)

# App UI Setup
st.set_page_config(page_title="Legal Ai",page_icon="⚖")
st.title("🧑‍⚖ Legal Ai- Indian Penal Code Assistant")
st.markdown("Ask me anything about the Indian Penal Code (IPC) 📜. I will answer clearly and professionally.")

# Nice Styling
st.markdown("""
    <style>
    .stChatMessage { font-size: 18px; }
    div.stButton > button:first-child {
        background-color: #ffdddd;
        color: black;
    }
    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# Function to reset chat
def reset_chat():
    st.session_state.memory.clear()
    st.session_state.messages = []

# Chat messages
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input box
user_input = st.chat_input("Ask a legal question...")

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Prepare chat history
    chat_history = ""
    for message in st.session_state.memory.chat_memory.messages:
        if isinstance(message, HumanMessage):
            chat_history += f"User: {message.content}\n"
        elif isinstance(message, AIMessage):
            chat_history += f"Assistant: {message.content}\n"

    # Create formatted prompt
    formatted_prompt = prompt.format(chat_history=chat_history, question=user_input)

    # Get response
    with st.chat_message("assistant"):
        with st.spinner("Thinking... 💭"):
            response = llm.invoke(formatted_prompt)
            st.markdown(response.content)

    # Save to memory
    st.session_state.memory.chat_memory.add_user_message(user_input)
    st.session_state.memory.chat_memory.add_ai_message(response.content)

    # Save in messages
    st.session_state.messages.append({"role": "assistant", "content": response.content})

# Reset button
st.sidebar.title("⚙ Settings")
st.sidebar.button("🔄 Reset Chat", on_click=reset_chat)