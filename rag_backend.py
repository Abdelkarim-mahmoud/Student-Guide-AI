import os
import re
import pickle
import requests
import json

from pathlib import Path
from pydantic import BaseModel, ValidationError
from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableLambda


# ==========================================
# PYDANTIC OUTPUT MODEL
# ==========================================

class AnswerOutput(BaseModel):
    answer: str


def validate_answer(raw_answer):

    if isinstance(raw_answer, dict):
        data = raw_answer

    else:
        raw_answer = raw_answer.strip()

        # Remove Markdown code fences if present
        raw_answer = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw_answer,
            flags=re.IGNORECASE
        ).strip()

        try:
            data = json.loads(raw_answer)

        except json.JSONDecodeError:

            start = raw_answer.find("{")
            end = raw_answer.rfind("}")

            if start == -1 or end == -1:
                raise ValueError("Invalid JSON response.")

            data = json.loads(raw_answer[start:end + 1])

    validated = AnswerOutput(**data)

    if not validated.answer.strip():
        raise ValueError("The generated answer is empty.")

    return validated.answer.strip()


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CHUNKS_PATH = BASE_DIR / "chunks.pkl"
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "university_knowledge_v2"

RETRIEVAL_K = 4
FETCH_K = 10
SIMILARITY_THRESHOLD = 0.95
RRF_CONSTANT = 60

FALLBACK_MESSAGE = (
    "The information is not available in the uploaded university materials."
)

CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "qwen/qwen3.8-27b"

API_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/"
    f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/"
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
)

headers = {
    "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
    "Content-Type": "application/json"
}

GROQ_HEADERS = {
    "Authorization": f"Bearer {GROQ_API_KEY}",
    "Content-Type": "application/json"
}


# ==========================================
# 2. LOAD SAVED CHUNKS
# ==========================================

if not CHUNKS_PATH.exists():
    raise FileNotFoundError(f"Missing file: {CHUNKS_PATH}")

with open(CHUNKS_PATH, "rb") as f:
    chunks = pickle.load(f)

print("Chunks loaded:", len(chunks))


# ==========================================
# 3. LOAD EMBEDDING MODEL
# ==========================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# ==========================================
# 4. LOAD EXISTING CHROMA DATABASE
# ==========================================

if not (DB_DIR / "chroma.sqlite3").exists():
    raise FileNotFoundError(f"Chroma database not found: {DB_DIR}")

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embedding_model,
    persist_directory=str(DB_DIR)
)

stored_count = vectorstore._collection.count()

if stored_count != len(chunks):
    raise ValueError(
        f"Chroma count ({stored_count}) does not match "
        f"saved chunks ({len(chunks)})."
    )

print("ChromaDB loaded:", stored_count)


# ==========================================
# 5. BM25 INITIALIZATION
# ==========================================

def tokenize_text(text):
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


bm25_corpus = [
    tokenize_text(chunk["text"])
    for chunk in chunks
]

bm25 = BM25Okapi(bm25_corpus)

print("BM25 initialized:", len(bm25_corpus))


# ==========================================
# 6. BM25 SEARCH
# ==========================================

def bm25_search(query, k=10):

    query_tokens = tokenize_text(query)
    scores = bm25.get_scores(query_tokens)

    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:k]

    results = []

    for idx in top_indices:
        results.append({
            "text": chunks[idx]["text"],
            "metadata": chunks[idx]["metadata"],
            "score": float(scores[idx])
        })

    return results


# ==========================================
# 7. DOCUMENT IDENTITY
# ==========================================

def get_document_key(text, metadata):

    return (
        metadata.get("source", ""),
        metadata.get("page", ""),
        metadata.get("chunk_type", ""),
        text.strip()
    )


# ==========================================
# 8. HYBRID SEARCH WITH RRF
# ==========================================

def hybrid_search(
    query,
    k=RETRIEVAL_K,
    fetch_k=FETCH_K,
    rrf_constant=RRF_CONSTANT
):

    semantic_results = vectorstore.similarity_search_with_score(
        query,
        k=fetch_k
    )

    keyword_results = bm25_search(
        query,
        k=fetch_k
    )

    fused_scores = {}
    documents = {}

    for rank, (doc, distance) in enumerate(
        semantic_results, start=1
    ):

        key = get_document_key(
            doc.page_content,
            doc.metadata
        )

        fused_scores[key] = fused_scores.get(key, 0) + (
            1 / (rrf_constant + rank)
        )

        documents[key] = {
            "text": doc.page_content,
            "metadata": doc.metadata,
            "semantic_score": float(distance)
        }

    for rank, result in enumerate(
        keyword_results, start=1
    ):

        key = get_document_key(
            result["text"],
            result["metadata"]
        )

        fused_scores[key] = fused_scores.get(key, 0) + (
            1 / (rrf_constant + rank)
        )

        if key not in documents:
            documents[key] = {
                "text": result["text"],
                "metadata": result["metadata"],
                "semantic_score": None
            }

    ranked_keys = sorted(
        fused_scores,
        key=lambda key: fused_scores[key],
        reverse=True
    )

    results = []

    for key in ranked_keys[:k]:

        result = documents[key].copy()
        result["rrf_score"] = fused_scores[key]

        results.append(result)

    return results


# ==========================================
# 9. CLOUDFLARE API
# ==========================================

def call_cloudflare(
    prompt=None,
    system_message=None,
    human_message=None
):

    if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:
        raise ValueError("Cloudflare credentials are missing.")

    if system_message is not None and human_message is not None:

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": human_message}
        ]

    else:

        messages = [
            {"role": "user", "content": prompt}
        ]

    response = requests.post(
        API_URL,
        headers=headers,
        json={"messages": messages},
        timeout=120
    )

    response.raise_for_status()

    result = response.json()["result"]
    answer = result.get("response")

    if isinstance(answer, dict):
        answer = json.dumps(answer)

    if not answer:
        choices = result.get("choices", [])

        if choices:
            answer = choices[0].get("message", {}).get("content")

    if not answer or not answer.strip():
        raise ValueError("Cloudflare returned an empty response.")

    return answer.strip()


# ==========================================
# 10. GROQ BACKUP API
# ==========================================

def call_groq(
    prompt=None,
    system_message=None,
    human_message=None
):

    if not GROQ_API_KEY:
        raise ValueError("Groq API key is missing.")

    if system_message is not None and human_message is not None:

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": human_message}
        ]

    else:

        messages = [
            {"role": "user", "content": prompt}
        ]

    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1200
    }

    response = requests.post(
        GROQ_API_URL,
        headers=GROQ_HEADERS,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()
    answer = result["choices"][0]["message"]["content"]

    if not answer or not answer.strip():
        raise ValueError("Groq returned an empty response.")

    return answer.strip()


# ==========================================
# 11. RETRIEVE CONTEXT + MEMORY
# ==========================================

def retrieve_context(inputs):

    question = inputs["question"]
    history = inputs.get("chat_history", [])

    history_text = ""

    for message in history[-5:]:
        history_text += (
            f"{message['role']}: {message['content']}\n"
        )

    retrieval_question = question

    if history_text.strip():

        rewrite_prompt = f"""
You are a multilingual query rewriting assistant.

Your task is to rewrite the user's latest question into a
standalone search query using the conversation history.

IMPORTANT RULES:
1. Understand Arabic, English, and mixed Arabic-English.
2. If the latest question is in Arabic, keep the rewritten
   question in Arabic.
3. If the latest question is in English, keep it in English.
4. Resolve pronouns and references using conversation history.
5. Never lose the original meaning or technical terms.
6. Do not answer the question.
7. Return ONLY the rewritten standalone question.

Conversation History:
{history_text}

Latest User Question:
{question}

Standalone Search Query:
"""

        retrieval_question = call_cloudflare(rewrite_prompt).strip()

    question_match = re.search(
        r"(?:question|q)\s*(?:number\s*)?(\d+)",
        question,
        re.IGNORECASE
    )

    if question_match is None:
        question_match = re.search(
            r"(?:question|q)\s*(?:number\s*)?(\d+)",
            retrieval_question,
            re.IGNORECASE
        )

    direct_oral_docs = []

    if question_match:

        question_number = int(question_match.group(1))

        for chunk in chunks:

            if chunk["metadata"].get("source") == "Oral-Questions.pdf":

                match = re.match(
                    r"\s*(\d+)\.",
                    chunk["text"]
                )

                if match and int(match.group(1)) == question_number:

                    direct_oral_docs.append({
                        "text": chunk["text"],
                        "metadata": chunk["metadata"],
                        "semantic_score": 0.0,
                        "rrf_score": 1.0
                    })

                    break

    if direct_oral_docs:
        results = direct_oral_docs
    else:
        results = hybrid_search(
            retrieval_question,
            k=RETRIEVAL_K,
            fetch_k=FETCH_K
        )

    print("\n--- SEMANTIC SCORE DIAGNOSTIC ---")

    for i, result in enumerate(results, 1):

        print(f"\nResult {i}")
        print("Source:", result["metadata"].get("source"))
        print("Page:", result["metadata"].get("page"))
        print("Semantic Score:", result.get("semantic_score"))
        print("RRF Score:", result.get("rrf_score"))

    relevant_docs = [
        result
        for result in results
        if (
            result["semantic_score"] is None
            or result["semantic_score"] <= SIMILARITY_THRESHOLD
        )
    ]

    print("\n--- RETRIEVAL SUMMARY ---")
    print("Original Question:", question)
    print("Retrieval Question:", retrieval_question)
    print("Retrieved Documents:", len(results))
    print("Relevant Documents:", len(relevant_docs))
    print("Similarity Threshold:", SIMILARITY_THRESHOLD)

    return {
        "question": question,
        "retrieval_question": retrieval_question,
        "chat_history": history_text,
        "context": relevant_docs,
        "no_relevant_context": len(relevant_docs) == 0
    }


# ==========================================
# 12. GENERATE ANSWER WITH FALLBACK
# ==========================================

def generate_answer(inputs):

    question = inputs["question"]
    context_docs = inputs.get("context", [])
    chat_history = inputs.get("chat_history", "")

    if inputs.get("no_relevant_context", False):
        return {
            "answer": FALLBACK_MESSAGE,
            "sources": []
        }

    context_text = ""

    for i, doc in enumerate(context_docs, start=1):

        metadata = doc["metadata"]

        context_text += f"""
Document {i}
Source: {metadata.get("source", "Unknown")}
Page: {metadata.get("page", "Unknown")}
Content:
{doc["text"]}

--------------------
"""

    system_message = f"""
You are Student Guide AI, a university materials assistant.

STRICT RULES:

1. Answer ONLY using the provided CONTEXT.
2. Do not use outside knowledge or information from your general training.
3. Do not invent facts, examples, numbers, or explanations.
4. If the context does not contain enough information to answer,
   use exactly this answer:
   "{FALLBACK_MESSAGE}"
5. Answer in the same language as the user's question.
6. Give a clear and direct answer.
7. Use conversation history only to understand the user's intent.
   It is NOT a source of factual information.
8. Do not treat previous assistant answers as university materials.

OUTPUT FORMAT:

Return ONLY a valid JSON object in this exact structure:

{{
    "answer": "Your answer here"
}}

Do not add Markdown formatting or text outside the JSON object.
"""

    human_message = f"""
CONVERSATION HISTORY:
{chat_history}

CONTEXT FROM UPLOADED UNIVERSITY MATERIALS:
{context_text}

USER QUESTION:
{question}

Answer using only the provided context.
"""

    try:

        raw_answer = call_cloudflare(
            system_message=system_message,
            human_message=human_message
        )

        answer = validate_answer(raw_answer)

        print("Generation Model: Cloudflare Llama 3.3 70B")

    except Exception as cloudflare_error:

        print("Cloudflare failed:", str(cloudflare_error))
        print("Switching to Groq Qwen...")

        try:

            raw_answer = call_groq(
                system_message=system_message,
                human_message=human_message
            )

            answer = validate_answer(raw_answer)

            print("Generation Model: Groq Qwen 3.8 27B")
            print("Fallback Status: SUCCESS")

        except Exception as groq_error:

            print("Groq Qwen failed:", str(groq_error))

            return {
                "answer": (
                    "Sorry, both the primary and backup AI services "
                    "are currently unavailable. Please try again later."
                ),
                "sources": []
            }

    if FALLBACK_MESSAGE.lower() in answer.lower():
        return {
            "answer": FALLBACK_MESSAGE,
            "sources": []
        }

    sources = []
    seen_sources = set()

    for doc in context_docs:

        metadata = doc["metadata"]

        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "Unknown")

        source_key = (source, page)

        if source_key not in seen_sources:

            seen_sources.add(source_key)

            sources.append({
                "source": source,
                "page": page
            })

    return {
        "answer": answer,
        "sources": sources
    }


# ==========================================
# 13. BUILD RAG CHAIN
# ==========================================

rag_chain = (
    RunnableLambda(retrieve_context)
    | RunnableLambda(generate_answer)
)


# ==========================================
# 14. CHAT FUNCTION
# ==========================================

def ask_university_assistant(question, chat_history=None):

    if not question or not question.strip():
        return {
            "answer": "Please enter a valid question.",
            "sources": []
        }

    result = rag_chain.invoke({
        "question": question.strip(),
        "chat_history": (chat_history or [])[-5:]
    })

    return result
