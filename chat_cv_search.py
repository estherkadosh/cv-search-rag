
# 1 - Imports and settings
import pathlib
import sys
import os

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

INDEX_DIR = "chroma_db_clean"
MODEL_NAME = "all-MiniLM-L6-v2"

os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("ספריות נטענו בהצלחה")


# 2 - System Prompt
SYSTEM_RULES = (
    "You are a CV search assistant.\n"
    "- Answer ONLY from the provided resume documents.\n"
    "- If a candidate is not mentioned in the context, say so explicitly.\n"
    "- Do not invent candidate names or experience.\n"
    "- Keep answers concise: up to 5 bullets or sentences.\n"
    "- Add bracketed citations [1], [2], ... mapped to the numbered sources."
    "- Each source belongs to the candidate identified in its metadata.\n"
    "- Never attribute one candidate's experience to another candidate.\n"
    "- When asked who did something, identify the candidate by name.\n"
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_RULES),
    (
        "human",
        "QUESTION: {question}\n\n"
        "CONTEXT (numbered sources):\n{context}\n\n"
        "Answer concisely and include bracketed citations."
    )
])

print("System Prompt מוכן")


# 3 - Connect to index
def ensure_index():
    persist_path = pathlib.Path(INDEX_DIR).resolve()

    if not persist_path.exists() or not any(persist_path.iterdir()):
        print(
            "לא נמצא אינדקס. "
            "הריצו קודם את המחברת pdf_search_engine.ipynb."
        )
        sys.exit(1)



def format_context(docs) -> str:
    parts = []

    for i, doc in enumerate(docs, 1):
        candidate = doc.metadata.get(
            "candidate_name", "Unknown"
        )
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", 0) + 1

        parts.append(
            f"[{i}]\n"
            f"Candidate: {candidate}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content:\n{doc.page_content}\n"
        )

    return "\n\n".join(parts)


def make_components():
    embedding_fn = HuggingFaceEmbeddings(
        model_name=MODEL_NAME
    )

    persist_path = pathlib.Path(INDEX_DIR).resolve()

    vectordb = Chroma(
        collection_name="cv_clean",
        embedding_function=embedding_fn,
        persist_directory=str(persist_path),
    )

    print("Indexed chunks:", vectordb._collection.count())

    retriever = vectordb.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 6,
            "fetch_k": 20,
            "lambda_mult": 0.5,
        },
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.0,
    )

    return retriever, llm


ensure_index()
retriever, llm = make_components()

print("מנוע הצ'אט מוכן")


# 4 - Answer function
def answer_question(question: str) -> str:
    question = (question or "").strip()

    if not question:
        return "Please enter a question."

    try:
        docs = retriever.invoke(question)
    except Exception as e:
        return f"[שגיאה] שגיאה בשליפת מסמכים: {e}"

    if not docs:
        return "No relevant documents were retrieved."

    print("\n--- Retrieved Sources ---")

    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", 0) + 1

        print(f"\n[{i}] File: {source} | Page: {page}")
        print(doc.page_content[:400])
        print("-" * 40)

    context = format_context(docs)

    try:
        msg = ANSWER_PROMPT.invoke({
            "question": question,
            "context": context,
        })

        response = llm.invoke(msg)
        return response.content.strip()

    except Exception as e:
        return f"[שגיאה] שגיאה מ-LLM: {e}"


# 5 - Chat loop
print("\nCV RAG Chat -- הקלד exit ליציאה")

while True:
    try:
        q = input("\nאתה: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")
        break

    if q.lower() in {"exit", "quit"}:
        print("Bye!")
        break

    if not q:
        print("Please enter a question.")
        continue

    print(f"\nעוזר:\n{answer_question(q)}")

