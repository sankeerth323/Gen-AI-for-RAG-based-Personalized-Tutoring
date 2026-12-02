from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import time
from langchain_core.documents import Document
import json
import streamlit as st
from googleapiclient.discovery import build

def load_and_chunk_pdf(pdf_path: str):
    """
    Load a PDF, extract text page by page, and split into chunks.
    Each chunk carries metadata: source filename + page number.
    Returns a list of chunk documents.
    """
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()  # each item = one page, with metadata['page']

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(pages)

    # Drop empty / whitespace-only chunks
    chunks = [c for c in chunks if c.page_content.strip()]

    return chunks

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = "chroma_db"    
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@st.cache_resource
def get_embeddings():
    """Load the embedding model once and cache it in memory."""
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def build_vector_store(chunks, collection_name: str):
    """
    Embed all chunks and persist them to a ChromaDB collection.
    If the collection already exists, it is replaced.
    """
    embeddings = get_embeddings()

    # Delete an existing collection of the same name, if any, so re-uploads don't duplicate
    existing = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    try:
        existing.delete_collection()
    except Exception:
        pass

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=CHROMA_DIR,
    )
    return vector_store


def get_vector_store(collection_name: str):
    """Open an existing persistent collection for retrieval."""
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )

def retrieve(vector_store, query: str, k: int = 4):
    """
    Retrieve the top-k most similar chunks for a query.
    Returns a list of (document, score) tuples.
    """
    results = vector_store.similarity_search_with_score(query, k=k)
    return results

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

LLM_MODEL = "gemini-3.5-flash-lite"

LEVEL_INSTRUCTIONS = {
    "Beginner": (
        "You are talking to a 10-year-old. "
        "1. Use extremely simple words. "
        "2. Use a real-world analogy (e.g., comparing empires to school cliques, families, or games). "
        "3. Keep sentences very short. "
        "4. Do NOT use complex academic terms without defining them immediately."
    ),
    "Intermediate": (
        "You are talking to a high school student. "
        "1. Give a clear, direct, and factual explanation. "
        "2. Use standard textbook language. "
        "3. Do not use unnecessary analogies. "
        "4. Keep it concise."
    ),
    "Expert": (
        "You are talking to a university history professor. "
        "1. Use advanced academic terminology. "
        "2. Focus on nuance, historical context, and the 'why' behind the facts. "
        "3. Structure the answer as a mini-essay with a formal tone. "
        "4. Do not simplify anything."
    ),
}


def get_llm():
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


def build_prompt(question: str, contexts, chat_history, level: str, socratic: bool) -> str:
    """
    Build the prompt with context chunks, citation markers, chat history, 
    and personalization instructions.
    """
    context_block = ""
    for i, (doc, _score) in enumerate(contexts, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        context_block += f"[{i}] (source: {source}, page {page})\n{doc.page_content}\n\n"

    # Build history block (last 4 messages)
    history_block = ""
    if chat_history:
        for msg in chat_history[-4:]:
            role = "Student" if msg["role"] == "user" else "Assistant"
            history_block += f"{role}: {msg['content']}\n"
    else:
        history_block = "(No previous conversation)"

    level_rule = LEVEL_INSTRUCTIONS.get(level, LEVEL_INSTRUCTIONS["Intermediate"])

    if socratic:
        mode_rule = (
            "Do NOT give the final answer directly. Instead, guide the learner "
            "with 1-2 short Socratic questions that lead them to discover the "
            "answer from the provided context. Keep it under 80 words."
        )
    else:
        mode_rule = (
            "Answer the question directly and completely. Prioritize the CONTEXT."
        )

    prompt = f"""You are a personalized, intelligent study assistant. 

Rules:
1. PRIMARY SOURCE: Answer using the information in the CONTEXT section below. Cite the source in square brackets, e.g. [1] or [2, 4].
2. FOLLOW-UPS: Use the CHAT HISTORY to understand follow-up questions (e.g., "explain that simpler" or "what about X?").
3. OUTSIDE KNOWLEDGE: If the user asks a question that cannot be answered from the context, OR asks for extra details/analogies not present in the text, you MAY use your general knowledge to help them. However, you MUST clearly state: "Note: This information is outside your uploaded material, but..."
4. If the question is completely unrelated to the topic, politely decline.
5. {mode_rule}
6. Explanation level: {level}. {level_rule}

CHAT HISTORY:
{history_block}

CONTEXT:
{context_block}

QUESTION: {question}

ANSWER:"""
    return prompt


def generate_answer(question: str, contexts, chat_history, level: str = "Intermediate", socratic: bool = False) -> str:
    """Full generation step: build prompt, call Gemini, return answer text."""
    prompt = build_prompt(question, contexts, chat_history, level, socratic)
    llm = get_llm()
    last_err = None
    for attempt in range(3):
        try:
            response = llm.invoke(prompt)
            content = response.content
            if isinstance(content, list):
                text_parts = []
                for block in content:
                    if isinstance(block, dict) and "text" in block:
                        text_parts.append(block["text"])
                    elif isinstance(block, str):
                        text_parts.append(block)
                return "".join(text_parts)
            else:
                return str(content)
        except Exception as e:
            last_err = e
            wait = 2 ** attempt
            print(f"Attempt {attempt+1} failed, retrying in {wait}s...")
            time.sleep(wait)
    return f"[Model busy, please try again later. Error: {last_err}]"

def generate_quiz(contexts) -> str:
    """
    Generate a 3-question multiple choice quiz based strictly on the retrieved context.
    """
    context_block = ""
    for i, (doc, _score) in enumerate(contexts, start=1):
        context_block += f"[{i}] {doc.page_content}\n\n"

    prompt = f"""You are an expert teacher. Based ONLY on the context below, create a 3-question multiple-choice quiz to test a student's knowledge.

Rules:
- Each question must have exactly 4 options (A, B, C, D).
- The questions must be answerable using ONLY the context provided.
- Format the output cleanly using Markdown.
- Put the correct answers at the very bottom under a "### Answer Key" heading.

CONTEXT:
{context_block}

QUIZ:"""
    
    llm = get_llm()
    # Reuse retry logic
    import time
    for attempt in range(3):
        try:
            response = llm.invoke(prompt)
            content = response.content
            if isinstance(content, list):
                return "".join(block.get("text", "") for block in content if isinstance(block, dict))
            return str(content)
        except Exception as e:
            time.sleep(2 ** attempt)
            
    return "Failed to generate quiz due to model load. Try again."

def generate_quiz_json(contexts, num_questions: int = 3, difficulty: str = "Medium") -> list:
    """Generate an interactive quiz and return it as a parsed JSON list."""
    context_block = ""
    for doc, _score in contexts:
        context_block += f"{doc.page_content}\n\n"

    prompt = f"""You are an expert teacher. Based ONLY on the context below, create a {difficulty}-difficulty multiple-choice quiz with exactly {num_questions} questions.

Rules:
- Each question must have exactly 4 options.
- The output MUST be a valid JSON array of objects, with NO other text before or after it.
- Format exactly like this:
[
  {{
    "question": "The question text here?",
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "correct_answer_index": 2
  }}
]
(correct_answer_index is 0 for A, 1 for B, 2 for C, 3 for D).

CONTEXT:
{context_block}

JSON OUTPUT:"""

    llm = get_llm()
    for attempt in range(3):
        try:
            response = llm.invoke(prompt)
            content = response.content
            if isinstance(content, list):
                content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
            
            # Clean up potential markdown formatting from the LLM
            content = content.replace("```json", "").replace("```", "").strip()
            return json.loads(content)
        except Exception as e:
            print(f"Quiz JSON parsing failed (attempt {attempt+1}): {e}")
            time.sleep(2)
            
    return []

def get_youtube_recommendations(query: str, max_results: int = 3) -> list:
    """
    Search YouTube using the official Google API for the top relevant videos.
    """
    try:
        api_key = os.getenv("YOUTUBE_API_KEY")
        if not api_key:
            print("YouTube API key not found in .env")
            return []

        youtube = build('youtube', 'v3', developerKey=api_key)
        
        # Search for the query, filtering for high-definition videos
        search_response = youtube.search().list(
            q=f"{query} explained",
            part='id,snippet',
            maxResults=max_results,
            type='video',
            videoDefinition='high'
        ).execute()

        videos = []
        for search_result in search_response.get('items', []):
            video_id = search_result['id']['videoId']
            videos.append({
                "title": search_result['snippet']['title'],
                "link": f"https://www.youtube.com/watch?v={video_id}",
                "thumbnail": search_result['snippet']['thumbnails']['high']['url'],
                "channel": search_result['snippet']['channelTitle'],
                "duration": "Click to view"
            })
            
        return videos
    except Exception as e:
        print(f"YouTube search failed: {e}")
        return []