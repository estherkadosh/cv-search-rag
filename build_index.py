"""Build the Chroma index from data/*.pdf. Safe to run again."""
import rag

if __name__ == "__main__":
    _, count = rag.build_index()
    print(f"{count} chunks from {len(rag.CANDIDATES)} PDFs -> {rag.INDEX_DIR.name}/")
