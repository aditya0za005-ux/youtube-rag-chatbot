# 🎬 YouTube RAG Chatbot

A conversational AI application that allows users to chat with any YouTube video using Retrieval-Augmented Generation (RAG).

The app extracts video transcripts, converts them into vector embeddings, stores them using FAISS, and uses an LLM to answer questions contextually from the video content.

Built with:

* Streamlit
* LangChain
* FAISS
* HuggingFace Embeddings
* Groq LLMs
* YouTube Transcript API

---

# 🚀 Features

## ✅ Ask Questions About Any YouTube Video

Paste a YouTube URL and chat naturally with the video.

Examples:

* "What is this video about?"
* "Summarize the video"
* "What does he say about AI?"
* "What happened after that?"
* "Explain that part again"

---

## ✅ Conversational Memory

The chatbot remembers previous chat messages and understands follow-up questions.

Examples:

* "What does he do?"
* "Where does he work?"
* "What else?"
* "Then what happened?"

---

## ✅ Transcript-Based Responses

All answers are grounded in the YouTube transcript.

This reduces hallucinations and keeps responses factual.

---

## ✅ Timestamp-Aware Context

Transcript chunks include timestamps, allowing the model to reference specific sections of the video when needed.

---

## ✅ Vector Search with FAISS

The transcript is converted into embeddings and stored in a FAISS vector database for fast semantic retrieval.

---

## ✅ Fast Inference with Groq

Uses Groq-hosted Llama models for extremely fast responses.

---

# 🧠 How It Works

## Step 1 — User Pastes YouTube URL

The user enters a YouTube video URL into the Streamlit UI.

Example:

```text
https://youtu.be/example
```

---

## Step 2 — Transcript Extraction

The app extracts captions/transcripts using:

```python
YouTubeTranscriptApi
```

The transcript is fetched as timestamped text chunks.

---

## Step 3 — Document Creation

Each transcript segment is converted into a LangChain `Document`.

Example:

```python
Document(
    page_content=chunk.text,
    metadata={"start": chunk.start}
)
```

---

## Step 4 — Text Splitting

The transcript is split into smaller overlapping chunks.

This improves retrieval quality.

```python
RecursiveCharacterTextSplitter
```

Configuration:

```python
chunk_size = 1000
chunk_overlap = 200
```

---

## Step 5 — Embedding Generation

Each chunk is converted into vector embeddings using:

```python
BAAI/bge-small-en-v1.5
```

from HuggingFace.

---

## Step 6 — Vector Database Creation

Embeddings are stored inside:

```python
FAISS
```

This enables semantic similarity search.

---

## Step 7 — Retrieval

When the user asks a question:

1. The question is embedded
2. Similar transcript chunks are retrieved
3. Relevant context is passed to the LLM

---

## Step 8 — LLM Response Generation

The retrieved transcript context + chat history are passed into:

```python
llama-3.3-70b-versatile
```

via Groq.

The LLM generates conversational answers grounded in transcript data.

---

# 🏗️ Architecture

```text
YouTube URL
      ↓
Transcript Extraction
      ↓
LangChain Documents
      ↓
Text Splitting
      ↓
Embeddings
      ↓
FAISS Vector Store
      ↓
Retriever
      ↓
LLM (Groq)
      ↓
Conversational Answer
```

---

# 🛠️ Tech Stack

| Technology             | Purpose               |
| ---------------------- | --------------------- |
| Streamlit              | Frontend UI           |
| LangChain              | RAG pipeline          |
| FAISS                  | Vector database       |
| HuggingFace Embeddings | Semantic embeddings   |
| Groq                   | LLM inference         |
| Llama 3.3              | Response generation   |
| YouTube Transcript API | Transcript extraction |
| Python                 | Backend               |

---

# 📂 Project Structure

```text
youtube_rag/
│
├── app.py
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

## 1. Clone Repository

```bash
git clone https://github.com/yourusername/youtube-rag-chatbot.git
```

---

## 2. Move Into Project Folder

```bash
cd youtube-rag-chatbot
```

---

## 3. Create Virtual Environment

### Linux / Mac

```bash
python -m venv venv
source venv/bin/activate
```

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

---

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a `.env` file.

Example:

```env
GROQ_API_KEY=your_api_key_here
```

---

# ▶️ Run the Application

```bash
streamlit run app.py
```

The app will open at:

```text
http://localhost:8501
```

---

# 📦 Requirements

Example `requirements.txt`:

```text
streamlit
python-dotenv
youtube-transcript-api
langchain
langchain-community
langchain-core
langchain-groq
langchain-huggingface
faiss-cpu
sentence-transformers
```

---

# 💬 Example Usage

## Input

```text
What does he say about AI agents?
```

## Response

```text
The speaker explains that AI agents can automate repetitive tasks and make decisions using tools and memory...
```

---

# 🧠 RAG Pipeline Explanation

## What is RAG?

RAG stands for:

```text
Retrieval-Augmented Generation
```

Instead of relying only on the LLM's internal knowledge, the model retrieves relevant external context before generating a response.

---

## Why Use RAG?

Benefits:

* Reduces hallucinations
* Enables video-specific answers
* Improves factual accuracy
* Makes responses grounded in transcript data
* Allows querying long videos efficiently

---

# 🔍 Semantic Search

The app does not use simple keyword search.

It uses semantic similarity.

This means:

* "AI agents" can match "autonomous systems"
* "What does he do?" can match role/job explanations
* "Summarize that section" can retrieve contextual chunks

---

🧠 Conversational Memory

The application maintains conversational context across interactions by storing recent chat exchanges in Streamlit session state.

st.session_state.messages

Before each LLM invocation, recent user and assistant messages are formatted and injected into the prompt as structured chat history.

This enables the model to:

Understand follow-up questions
Resolve references such as "he", "that", or "what else"
Maintain conversational continuity
Preserve discussion context across multiple turns
Deliver more natural and context-aware responses

Example:

User: What does he do?
Assistant: He works at Kotak Mahindra Bank.


User: What else?

Without conversational memory, the second query lacks sufficient context. By passing prior exchanges into the prompt, the model can correctly interpret the follow-up and generate a coherent response.

This creates a more human-like conversational experience compared to isolated single-turn question answering systems.
---

# 🎨 UI Features

## Sidebar Video Loader

Users can:

* Paste video URLs
* Load transcripts
* Initialize vector store

---

## Embedded YouTube Player

The video is displayed directly inside Streamlit.

---

## Chat Interface

Uses:

```python
st.chat_message()
```

for a modern ChatGPT-like interface.

---

# ⚡ Performance Optimizations

## Streamlit Caching

The app uses:

```python
@st.cache_resource
```

This prevents rebuilding embeddings repeatedly.

---

## Efficient Retrieval

Only the top relevant chunks are retrieved:

```python
k = 4
```

This improves speed and token efficiency.

---

# 🚧 Limitations

## Transcript Dependency

The app requires captions/subtitles.

Videos without transcripts cannot be processed.

---

## Long Videos

Very long videos may increase:

* embedding time
* memory usage
* retrieval latency

---

## Caption Quality

Auto-generated YouTube captions may contain inaccuracies.

---

# 🔮 Future Improvements

Potential upgrades:

* Multi-video chat
* Persistent vector database
* YouTube playlist support
* Better memory handling
* Streaming responses
* Voice input
* Whisper transcription fallback
* Hybrid search
* Reranking
* Authentication
* Cloud deployment
* Docker support
* LangGraph integration
* Agentic workflows

---

# ☁️ Deployment Options

You can deploy this project on:

* Streamlit Cloud
* HuggingFace Spaces
* Render
* Railway
* AWS
* GCP
* Azure
* Docker containers

---

# 🔐 Security Notes

Never upload:

* `.env`
* API keys
* secrets
* credentials

Add them to:

```text
.gitignore
```

---

# 📚 Learning Concepts Used

This project demonstrates:

* RAG
* Vector databases
* Embeddings
* Semantic search
* Conversational AI
* Prompt engineering
* LangChain pipelines
* LLM integration
* Streamlit apps
* Context retrieval
* Chat memory

---

# 🎯 Use Cases

* Educational video assistants
* Podcast Q&A systems
* Video summarization
* AI tutors
* Research assistants
* Knowledge retrieval systems
* Content analysis
* Interactive learning tools

---

# 👨‍💻 Author

Aditya Oza

GitHub:

```text
https://github.com/aditya0za005-ux
```

---

# ⭐ If You Like This Project

Consider:

* Starring the repository
* Forking the project
* Contributing improvements
* Sharing feedback

---

# 📜 License

This project is open-source and available under the MIT License.
