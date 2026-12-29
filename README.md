# CV Search RAG: answers with checked citations, or a refusal

[![ci](https://github.com/estherkadosh/cv-search-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/estherkadosh/cv-search-rag/actions/workflows/ci.yml)

Ask questions across five CV PDFs and get a short answer in which every sentence
cites a file and a page, or a fixed refusal when the documents do not contain
the answer. The citations are checked in code, not only requested in the prompt.

I designed and built this exercise for the RAG module I teach at the Hebrew
University Hi-Tech Academy.

## Problem

A recruiter reads several CVs to answer one question ("who knows Kubernetes?").
Plain similarity search returns loose chunks with no provenance, and an
unconstrained model will happily move one candidate's experience onto another
candidate's name. A usable tool does the opposite: a short answer, every claim
tied to a document and a page, and the passages printed next to it.

## Pipeline

```mermaid
flowchart LR
  P[5 PDFs] --> S[500 / 50 chunks, tagged with candidate, file, page] --> E[MiniLM] --> C[(Chroma)]
  C -->|top 6| A[Model answers, structured output]
  A -->|not in the sources| X[Fixed refusal]
  A --> V{Citations pass?}
  V -->|yes| O[Answer with numbered sources]
  V -->|no, once| A
  V -->|still no| R[Rejected, sources shown]
```

1. **Load and split** into 500-character chunks with 50 overlap.
2. **Tag** every chunk with the candidate, file and page, so attribution is
   metadata and not something the model infers.
3. **Embed and store** with `all-MiniLM-L6-v2` (ONNX build, no torch) in Chroma.
4. **Retrieve** six passages. `similarity` is the default, `mmr` is available.
5. **Answer** as structured output: `answerable` and `answer`.
6. **Check** every sentence: it has a citation, the number exists, and if it
   names a candidate, a cited source belongs to that candidate. A failed answer
   goes back once with the list of problems. If it fails again it is rejected.
7. **Refuse** with one fixed sentence when retrieval is empty or the model says
   the sources do not contain the answer.

## Run

```bash
pip install -r requirements.txt
cp .env.example .env                  # add OPENAI_API_KEY
python build_index.py                 # downloads the 80 MB model once
python chat_cv_search.py
python evaluate.py                    # about 50 model calls; CHAT_MODEL picks the model
```

Tests need no key and no model: `pip install -r requirements-dev.txt`, `pytest`.
`pdf_search_engine.ipynb` walks through the same functions step by step.

## Results

![Similarity search finds the answer more often](docs/results.svg)

2026-12-16, `gpt-4o-mini`, temperature 0, one run per mode. 24 questions: 16 with
an answer in the CVs and 8 without. Every answer and passage is in
`output/evaluation.json`.

| | Similarity, k = 6 | MMR, k = 6, fetch 20, λ 0.5 |
|---|---:|---:|
| Proving passage retrieved | 16 of 16 | 9 of 16 |
| Correct answers | 16 of 16 | 9 of 16 |
| Wrong refusals | 0 of 16 | 5 of 16 |
| Correct refusals | 7 of 8 | 8 of 8 |
| Answers that passed the citation checks first time | 17 of 17 | 11 of 11 |

- The first version of this repo used MMR, to get varied passages. The gold set
  showed the cost: the five CVs open in the same layout, MMR treats those
  openings as near-duplicates, and drops the ones that hold the answer. All
  seven MMR mistakes are missing passages, not model mistakes.
- The refusal that failed: asked for the title of a PhD thesis, the model gave
  the degree and then said the title is not mentioned. True, but not a refusal.
- The citation checks never had to repair a real answer in these runs. The
  repair and reject paths are covered by tests only.

### A second model: gpt-6-luna

`gpt-6-luna` is the default since 2026-12-29: OpenAI switches `gpt-4o-mini` off on
14 January 2027. Same 24 questions, index and settings. gpt-6-luna accepts only
its default temperature, 1, so answers can change from run to run; two runs gave
the same counts. Every answer is in `output/evaluation-gpt-6-luna.json`.

| | Similarity, k = 6 | MMR, k = 6, fetch 20, λ 0.5 |
|---|---:|---:|
| Proving passage retrieved | 16 of 16 | 9 of 16 |
| Correct answers | 16 of 16 | 9 of 16 |
| Wrong refusals | 0 of 16 | 5 of 16 |
| Correct refusals | 8 of 8 | 8 of 8 |
| Answers that passed the citation checks first time | 16 of 16 | 11 of 11 |

- Retrieval does not depend on the model, so the MMR gap stays: the seven MMR
  misses are the same missing passages.
- The question gpt-4o-mini answered instead of refusing gets the fixed refusal
  from gpt-6-luna.

### Retrieval only: k, lambda, and what MMR drops

`python retrieval_sweep.py` makes no model calls. It asks, for the 16 answerable questions, whether every proving
passage was retrieved. The whole index has 10 chunks, so k = 10 retrieves all of it.

| k | 2 | 3 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| Similarity | 69% | 94% | 94% | 100% | 100% | 100% |
| MMR, λ = 0.5 | 56% | 56% | 56% | 56% | 75% | 100% |
| MMR, λ = 0.75 | 56% | 62% | 62% | 88% | 94% | 100% |
| MMR, λ = 1 (pure relevance) | 69% | 94% | 94% | 100% | 100% | 100% |

At the shipped settings (k = 6, λ = 0.5) MMR dropped 41 chunks that similarity kept, across the
16 questions. 9 of them held a proving passage, and
7 questions lost their evidence. That is the whole gap between 16 and 9 correct answers:
the variety MMR adds comes from other people's CVs. With five CVs and 10 chunks, these shares describe this index only.

## Limitations

- **Ten chunks, six retrieved.** Similarity search sees 60% of the collection on
  every question. At real scale its advantage over MMR may shrink or reverse.
- Retrieval mode was chosen on the same 24 questions it is reported on. There is
  no held-out set, and one person has not yet reviewed another's labels.
- The checks prove that a citation exists and belongs to the right person. They
  do not prove that the passage supports the sentence. A person still reads it.
- All five PDFs are one page long, so the page number is always 1.
- PDF text extraction depends on layout. A two-column CV can lose text before
  retrieval sees it.

## Files

| File | Role |
|---|---|
| `rag.py` | Index, retrieval, prompt, citation checks, refusal. |
| `build_index.py` | Builds `chroma_db_clean/`. Safe to run again. |
| `chat_cv_search.py` | Interactive loop. Prints the sources, then the answer. |
| `evaluate.py` | Runs the gold questions with both retrieval modes. |
| `data/gold_questions.json` | 24 questions, expected names, proving text. |
| `data/resume_1..5.pdf` | Five synthetic CVs. Invented people, schools and employers, each stamped "Invented person". |

MIT licence. Nothing in this repo contains a real CV, name or employer.
