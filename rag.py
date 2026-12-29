"""CV search over five synthetic PDFs: index, retrieve, answer, verify, refuse."""
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

# 1- Config
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "chroma_db_clean"
COLLECTION = "cv_clean"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE, CHUNK_OVERLAP = 500, 50
K, FETCH_K, LAMBDA = 6, 20, 0.5
MODES = ("similarity", "mmr")  # similarity won on the gold set, see README
MAX_REPAIRS = 1
DEFAULT_MODEL = "gpt-6-luna"  # gpt-4o-mini is switched off on 14 Jan 2027

CANDIDATES = {
    "resume_1.pdf": "Nora Exampleton",
    "resume_2.pdf": "Milo Fablewick",
    "resume_3.pdf": "Tessa Cloudwhistle",
    "resume_4.pdf": "Lior Sketchmallow",
    "resume_5.pdf": "Ada Quillnova",
}

NOT_FOUND = "The documents do not contain the answer to this question."
NOT_VERIFIED = "I could not produce an answer whose citations match the sources. Please read the sources below."

SYSTEM_RULES = """You are a CV search assistant.
- Answer ONLY from the numbered sources. Never use outside knowledge.
- If the sources do not contain the answer, set answerable to false and leave answer empty.
- A skill in a list is not proof of a project, a job or a role. Say only what the source says.
- At most 5 short sentences. End EVERY sentence with its citation, like [1] or [2][3].
- Name the candidate in every sentence, never he or she, and cite a source that belongs to that candidate.
- Mention only the candidates who match the question.
- Never attribute one candidate's experience to another."""


# 2- Types
class Draft(BaseModel):
    """What the model must return."""
    answerable: bool = Field(description="False if the sources do not contain the answer")
    answer: str = Field(description="Short answer, every sentence ends with citations like [1]")


@dataclass
class Source:
    number: int
    candidate: str
    file: str
    page: int
    text: str


@dataclass
class Result:
    status: str  # answered, refused_empty, refused_model, rejected
    answer: str
    sources: list[Source]
    repairs: int = 0
    first_problems: list[str] = field(default_factory=list)


# 3- Index
def load_chunks():
    from langchain_community.document_loaders import PyMuPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    pages = [page for name in CANDIDATES for page in PyMuPDFLoader(str(DATA_DIR / name)).load()]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", "."])
    chunks = splitter.split_documents(pages)
    for chunk in chunks:
        name = Path(chunk.metadata["source"]).name
        chunk.metadata = {"candidate_name": CANDIDATES[name], "resume_id": name, "page": chunk.metadata["page"]}
    return chunks


class MiniLM:
    """all-MiniLM-L6-v2 through Chroma's ONNX build, so torch is not needed."""

    def __init__(self):
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        self._embed = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])

    def embed_documents(self, texts):
        return [[float(x) for x in v] for v in self._embed(list(texts))]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def open_store():
    from langchain_chroma import Chroma

    return Chroma(collection_name=COLLECTION, persist_directory=str(INDEX_DIR), embedding_function=MiniLM())


def build_index():
    """Rebuild from scratch, so running it twice never doubles the chunks."""
    store = open_store()
    store.reset_collection()
    chunks = load_chunks()
    store.add_documents(chunks, ids=[f"{c.metadata['resume_id']}-{i}" for i, c in enumerate(chunks)])
    return store, len(chunks)


# 4- Retrieve
def retrieve(store, question, mode=MODES[0]):
    if mode == "mmr":
        docs = store.max_marginal_relevance_search(question, k=K, fetch_k=FETCH_K, lambda_mult=LAMBDA)
    else:
        docs = store.similarity_search(question, k=K)
    return [
        Source(i, d.metadata["candidate_name"], d.metadata["resume_id"], d.metadata["page"] + 1, d.page_content)
        for i, d in enumerate(docs, 1)
    ]


def format_context(sources):
    return "\n\n".join(
        f"[{s.number}]\nCandidate: {s.candidate}\nFile: {s.file}\nPage: {s.page}\nContent:\n{s.text}" for s in sources)


# 5- Verify: range, presence and ownership of every citation
def split_sentences(answer):
    parts = re.split(r"(?<=\])\s*(?:[.;])?\s+(?=[A-Z\-*•\d])|\n+", answer.strip())
    return [p.strip(" -*•\t") for p in parts if p and re.search(r"\w", p)]


def check_citations(answer, sources):
    """Return a list of problems. Empty means every check passed."""
    by_number = {s.number: s for s in sources}
    problems = []
    for sentence in split_sentences(answer):
        cited = [int(n) for n in re.findall(r"\[(\d+)\]", sentence)]
        if not cited:
            problems.append(f"no citation: {sentence!r}")
            continue
        outside = [n for n in cited if n not in by_number]
        if outside:
            problems.append(f"citation {outside} is not one of the {len(sources)} sources")
            continue
        owners = {by_number[n].candidate for n in cited}
        named = {c for c in CANDIDATES.values() if c in sentence or c.split()[0] in sentence.split()}
        missing = named - owners
        if missing:
            problems.append(f"{', '.join(sorted(missing))} named, but the cited source belongs to {', '.join(sorted(owners))}")
    return problems


# 6- Answer
def answer_question(question, store, generate, mode=MODES[0]):
    """generate(system, user) -> Draft. Refuses, answers, or rejects what it cannot verify."""
    sources = retrieve(store, question, mode)
    if not sources:
        return Result("refused_empty", NOT_FOUND, [])
    user = f"QUESTION: {question}\n\nSOURCES:\n{format_context(sources)}"
    draft = generate(SYSTEM_RULES, user)
    if not draft.answerable or not draft.answer.strip():
        return Result("refused_model", NOT_FOUND, sources)
    problems = first = check_citations(draft.answer, sources)
    repairs = 0
    while problems and repairs < MAX_REPAIRS:
        repairs += 1
        draft = generate(SYSTEM_RULES, f"{user}\n\nYOUR PREVIOUS ANSWER:\n{draft.answer}\n\n"
                                       "IT FAILED THESE CHECKS, fix them:\n- " + "\n- ".join(problems))
        if not draft.answerable or not draft.answer.strip():
            return Result("refused_model", NOT_FOUND, sources, repairs, first)
        problems = check_citations(draft.answer, sources)
    if problems:
        return Result("rejected", NOT_VERIFIED, sources, repairs, first)
    return Result("answered", draft.answer.strip(), sources, repairs, first)


# 7- Model
def openai_generate(model=None):
    from langchain_openai import ChatOpenAI

    model = model or os.getenv("CHAT_MODEL") or DEFAULT_MODEL
    fixed = {} if model.startswith("gpt-6") else {"temperature": 0}  # gpt-6 models accept only the default, 1
    llm = ChatOpenAI(model=model, **fixed).with_structured_output(Draft)
    return lambda system, user: llm.invoke([("system", system), ("human", user)])
