import os
import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from urllib.parse import urlparse, parse_qs

load_dotenv()

# Helpers

def get_video_id(url: str) -> str:

    parsed = urlparse(url)

    if parsed.hostname in ("youtu.be",):
        return parsed.path.lstrip("/")

    if parsed.hostname in ("www.youtube.com", "youtube.com"):
        return parse_qs(parsed.query).get("v", [None])[0]

    raise ValueError("Not a valid YouTube URL")


def get_transcript(video_url: str):

    video_id = get_video_id(video_url)

    try:

        ytt = YouTubeTranscriptApi()

        return ytt.fetch(video_id)

    except TranscriptsDisabled:

        raise RuntimeError(
            "No captions available for this video."
        )


def seconds_to_timestamp(seconds):

    seconds = int(seconds)

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"

    return f"{minutes:02d}:{secs:02d}"


def format_docs(docs):

    parts = []

    for doc in docs:

        ts = seconds_to_timestamp(
            doc.metadata.get("start", 0)
        )

        parts.append(
            f"[{ts}] {doc.page_content}"
        )

    return "\n\n".join(parts)


@st.cache_resource(show_spinner="⏳ Fetching transcript...")
def build_chain(video_url: str):

    fetched = get_transcript(video_url)

    docs = [

        Document(
            page_content=chunk.text,
            metadata={"start": chunk.start}
        )

        for chunk in fetched
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.5
    )

    prompt = PromptTemplate(
        template="""
You are a smart and conversational AI assistant for YouTube videos.

Your job is to answer naturally while staying grounded in the transcript context.

Rules:
- Talk naturally like ChatGPT.
- Be conversational and engaging.
- Casual reactions like "crazy", "damn", "wow", "that's wild", "nah that's insane" should get natural responses.
- Use transcript context for factual answers.
- Mention timestamps ONLY when useful or when the user explicitly asks for them.
- Do NOT mention timestamps in every response.
- If the transcript partially contains the answer, try your best instead of instantly saying "I don't know."
- Only say "I don't know" if the answer truly does not exist in the transcript.
- Keep answers clean and readable.
- Do not sound robotic.

Transcript Context:
{context}

User Question:
{question}
""",
        input_variables=["context", "question"]
    )

    chain = (

        RunnableParallel({

            "context":
            retriever | RunnableLambda(format_docs),

            "question":
            RunnablePassthrough()

        })

        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


# UI

st.set_page_config(
    page_title="YouTube RAG",
    page_icon="🎬"
)

st.title("🎬 YouTube Video Q&A")

st.caption(
    "Ask anything about any YouTube video — powered by RAG."
)


with st.sidebar:

    st.markdown("Load Video")

    st.divider()

    video_url = st.text_input(
        "🔗 YouTube URL",
        placeholder="https://youtu.be/..."
    )

    load_btn = st.button(
        "Load Video",
        type="primary",
        use_container_width=True
    )

    st.divider()

    st.markdown(
        "*Answers are based strictly on the video transcript.*"
    )


if "chain" not in st.session_state:
    st.session_state.chain = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "loaded_url" not in st.session_state:
    st.session_state.loaded_url = None


if load_btn:

    if not video_url:

        st.sidebar.error(
            "Enter a YouTube URL."
        )

    else:

        try:

            st.session_state.chain = build_chain(
                video_url
            )

            st.session_state.messages = []

            st.session_state.loaded_url = video_url

            st.sidebar.success(
                "Ready! Ask your questions ⬇️"
            )

        except Exception as e:

            st.sidebar.error(
                f"Error: {e}"
            )


if st.session_state.loaded_url:

    st.video(
        st.session_state.loaded_url,
        autoplay=False
    )


if st.session_state.chain:

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):

            st.markdown(msg["content"])

    if question := st.chat_input(
        "Ask something about the video..."
    ):

        st.session_state.messages.append({

            "role": "user",
            "content": question

        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                answer = st.session_state.chain.invoke(
                    question
                )

            st.markdown(answer)

            st.session_state.messages.append({

                "role": "assistant",
                "content": answer

            })

else:

    st.info(
        "👈 Paste a YouTube URL in the sidebar and hit Load Video to get started."
    )