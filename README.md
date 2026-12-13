# CV Search RAG: grounded answers with page citations

Ask questions across five CV PDFs and get a short answer that names the
candidate and the page each claim came from, or an explicit statement that the
documents do not contain the answer.

I designed and built this exercise for the RAG module I teach at the Hebrew
University Hi-Tech Academy: the retrieval design, the answer rules, the sample
data and the evaluation of what the retriever actually returns.

## Problem

A recruiter reads several CVs to answer one question ("who knows Kubernetes?",
"who studied in Haifa?"). Plain similarity search returns loose chunks with no
answer and no provenance, and a model that is not constrained will happily move
one candidate's experience onto another candidate's name. What makes a CV search
tool usable is the opposite: a short answer, every claim tied to a document and
a page, and the retrieved passages printed alongside so a person can check them.

## Pipeline

1. **Load** the five PDFs with `PyMuPDFLoader`, one document object per page.
2. **Split** into 500-character chunks with 50 characters of overlap
   (`RecursiveCharacterTextSplitter`, separators `\n\n`, `\n`, `.`).
3. **Tag** every chunk with `candidate_name` and `resume_id`, so the candidate
   is a property of the source rather than something the model has to infer from
   the text.
4. **Embed and store** with `all-MiniLM-L6-v2` in a local Chroma collection
   (`cv_clean`, persisted in `chroma_db_clean/`).
5. **Retrieve** with MMR (`k=6`, `fetch_k=20`, `lambda_mult=0.5`) so the six
   passages are varied instead of six near-duplicates of the same paragraph.
6. **Answer** with a system prompt that carries the rules: answer only from the
   supplied resumes, say when a candidate is not mentioned, never invent a name,
   cite as `[1]`, `[2]` against the numbered sources, never attribute one
   candidate's experience to another, and when asked who did something, name the
   candidate.
7. **Show the evidence** — the retrieved sources are printed with file, page and
   a 400-character preview before the answer, so retrieval can be judged
   separately from generation.

## Files

| File | Role |
|---|---|
| `pdf_search_engine.ipynb` | The index build, step by step: load, split, tag, embed, persist, and three sample questions. Run this first. |
| `chat_cv_search.py` | Interactive loop over the finished index. Each question is independent, with no conversation memory. |
| `data/resume_1..5.pdf` | Five synthetic CVs. Invented people, universities and employers, each stamped "Invented person". |
| `requirements.txt` | Pinned Python dependencies. |

The five PDFs are generated sample data, not real people. Nothing in this repo
contains a real CV, a real name or a real employer.

## Run

```bash
pip install -r requirements.txt
cp .env.example .env          # add OPENAI_API_KEY

# 1. build the index (slow the first time: it downloads the MiniLM model)
jupyter notebook pdf_search_engine.ipynb

# 2. ask questions
python chat_cv_search.py
```

`chat_cv_search.py` checks for the index first and stops with a message telling
you to run the notebook if `chroma_db_clean/` is missing or empty.

## Design notes

- **Candidate identity is metadata, not inference.** The most damaging error in
  a CV search tool is crediting one person with another's experience. Carrying
  `candidate_name` on every chunk and printing it in the numbered sources means
  the model is handed the attribution instead of guessing it, and a reader can
  see when it gets it wrong.
- **MMR over plain top-k.** With five CVs, top-k similarity returns six
  variations of the same sentence. MMR trades a little relevance for coverage,
  which is what a broad question ("what languages are mentioned") needs.
- **The evidence is always shown.** The retrieved sources print before the
  answer, so a wrong answer can be traced to retrieval or to generation rather
  than argued about.

## Limitations

- Five documents is a demo corpus. At real scale you would rank candidates
  first and retrieve inside the top few, not put every CV into one collection.
- The bracketed citations are requested by the prompt but not validated in code:
  a reply can cite `[9]` when six sources were supplied. Validating the citation
  range and rejecting an out-of-range reply is the next thing to add.
- There is no evaluation set of questions with known answers, so answer quality
  is not measured here, only inspected.
- PDF text extraction depends on layout. A two-column CV can lose most of its
  text before retrieval ever sees it.
