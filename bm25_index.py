# BM25 is  a classical keyword-based ranking algorithm — 
# It scores chunks highly when they contain the exact words from your query,
# weighted by how rare those words are across the whole corpus. 
# No neural networks, no embeddings — just precise word matching.

import pickle
import re
from rank_bm25 import BM25Okapi
from utils import tokenize

def tokenize(text):                             #Check the utils file , if this function is redundent.
    # Lowercase , keep only latters and numbers , split into words
    text = text.lower()
    tokens = re.findall(r'\b[a-z0-9]+\b',text)

    # Remove common stopwords that add no search value
    stopwords = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
        "for", "of", "with", "by", "from", "is", "was", "are", "were",
        "be", "been", "has", "have", "had", "that", "this", "it", "its"
    }
    return [token for token in tokens if token not in stopwords]

def build_bm25_index(chunks):
    tokenized_chunks = [tokenize(chunk) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    return bm25,tokenized_chunks

if __name__ == "__main__":
    # Load our existing chunks
    with open("data/processed/judgement_01_embeddings.pkl", "rb") as f:
        data = pickle.load(f)

    chunks = data["chunks"]

    # Build the BM25 index
    bm25, tokenized = build_bm25_index(chunks)

    # Save it alongside the existing embeddings
    with open("data/processed/judgement_01_bm25.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "chunks" : chunks}, f)

    print(f" BM25 index built over {len(chunks)} chunks")
    print(f"Sample tokens from chunk 0 :{tokenized[0][:15]}")

