⚖️ Legal AI Chatbot
An AI-powered legal information chatbot designed to help users understand Indian laws through natural language conversations.

The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from legal documents and generate clear, concise responses.

📌 Project Overview
Legal AI Chatbot allows users to ask questions about Indian laws, including the Indian Penal Code, company law, labour law, and copyright-related legislation.

The chatbot searches uploaded legal documents and uses an AI language model to generate responses based on relevant information.

Disclaimer: This project is for educational and informational purposes only. It does not provide professional legal advice. Legal provisions may have changed since the source documents were published.

✨ Features
💬 Interactive chatbot interface built with Streamlit
📚 Legal document search using ChromaDB
🧠 AI-generated answers using Groq
🔍 Semantic search using Google Gemini embeddings
📄 PDF document processing and text splitting
🗂️ Conversation history for follow-up questions
🔄 Reset chat functionality
🔐 API key management using environment variables
🛠️ Technologies Used
Technology	Purpose
Python	Backend development
Streamlit	Chatbot user interface
LangChain	RAG pipeline and conversation management
ChromaDB	Vector database
Google Gemini Embeddings	Document and query embeddings
Groq API	AI response generation
PyPDF	PDF document processing
GitHub	Version control

📁 Project Structure
LegalAiChatbot/
│
├── app.py
├── ingestion.py
├── test.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── LEGAL-DATA/        # Local legal PDF documents
├── chroma_db/         # Generated vector database
└── .env               # Local API keys (not committed)
Note: The local PDF documents and generated ChromaDB database are not included in the current GitHub repository.

⚙️ Installation
1. Clone the repository
git clone https://github.com/sania13996/LegalAiChatbot.git
cd LegalAiChatbot
2. Create a virtual environment
python -m venv .venv
Activate it on Windows PowerShell:
.\.venv\Scripts\Activate.ps1

4. Install dependencies
python -m pip install -r requirements.txt
The dependency list should be kept updated to include langchain-chroma and the other packages used by the application.

🔑 API Key Configuration
Create a .env file in the project root:

GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
You can obtain API keys from:

Google AI Studio: https://aistudio.google.com/
Groq Console: https://console.groq.com/
Security: Never upload your .env file or share your API keys publicly.

📚 Prepare the Knowledge Base
Create a folder named LEGAL-DATA.
Add the legal PDF documents you are authorized to use.
Run the ingestion script:
python ingestion.py
This script:

Loads PDF documents.
Splits them into smaller chunks.
Generates embeddings using Google Gemini.
Stores the embeddings in ChromaDB.
Note: Google API quotas may limit the number of documents processed. Avoid repeatedly running ingestion against an existing database without checking for duplicates.

🚀 Run the Chatbot
Start the Streamlit application:

python -m streamlit run app.py
Open the local URL displayed in the terminal, usually:

http://localhost:8501
Ask a question such as: What is theft under the Indian Penal Code?

The chatbot retrieves relevant document information and generates a response.

⚠️ Current Limitations
The Google embedding API has free-tier usage limits.
The vector database must be generated locally before the chatbot can retrieve documents.
The chatbot may provide incomplete answers if documents are missing from the database.
Some older legal documents may not reflect current Indian legislation.
AI-generated answers should be verified against authoritative legal sources.
🔮 Future Improvements
Deploy the chatbot as a public web application
Add document citations to chatbot responses
Expand the legal document knowledge base
Improve API rate-limit handling
Add support for uploading PDFs through the interface
Improve response accuracy and error handling
👩‍💻 Author
Sania Singh

GitHub: https://github.com/sania13996

📄 License
No license has been added yet. All rights are reserved unless a license is explicitly provided.
