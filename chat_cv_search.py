"""Ask questions over the index. Each question is independent, there is no memory."""
import sys

from dotenv import load_dotenv

import rag


# 1- Print
def show(result):
    for s in result.sources:
        print(f"\n[{s.number}] {s.candidate} | {s.file} | page {s.page}\n{s.text[:400]}\n" + "-" * 40)
    print(f"\n{result.answer}")


# 2- Loop
def main():
    load_dotenv()
    if not rag.INDEX_DIR.exists():
        print("No index found. Run: python build_index.py")
        return 1
    store, generate = rag.open_store(), rag.openai_generate()
    print("Ask about the five CVs. Type exit to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if not question:
            continue
        try:
            show(rag.answer_question(question, store, generate))
        except Exception as exc:
            print(f"The model call failed: {type(exc).__name__}")


if __name__ == "__main__":
    sys.exit(main())
