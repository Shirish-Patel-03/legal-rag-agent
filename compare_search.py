import pickle
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util
import re
from utils import tokenize

def tokenize(text):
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

# Load both indexes
with open("data/processed/judgement_01_embeddings.pkl", "rb") as f:
    embed_data=pickle.load(f)

with open("data/processed/judgement_01_bm25.pkl", "rb") as f:
    bm25_data=pickle.load(f)

chunks = embed_data["chunks"]
chunk_embedding = embed_data["embeddings"]
bm25 = bm25_data["bm25"]
 
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

def vector_search(query , top_k=3):
    query_embedding = embed_model.encode(query)
    similarities = util.cos_sim(query_embedding , chunk_embedding)[0]
    top_indices = similarities.argsort(descending=True)[:top_k]
    return [(idx.item(), similarities[idx].item()) for idx in top_indices]

def bm25_search(query, top_k=3):
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)
    top_indices = sorted(range(len(scores)), key = lambda i: scores[i], reverse=True)[:top_k]
    return[(idx,scores[idx]) for idx in top_indices]

def compare(query):
    print(f"\n Query : {query}")
    print("="*60)

    print("\n[VECTOR SEARCH - finds similar meaning]")
    for rank, (idx, score) in enumerate(vector_search(query)):
        print(f"Rank {rank+1} (score: {score:.4f}): {chunks[idx][:200]}")

    print("\n[BM25 SEARCH - finds exact keyword matches]")
    for rank, (idx, score) in enumerate(bm25_search(query)):
        print(f"Rank {rank+1} (score: {score:.4f}): {chunks[idx][:200]}")

# Test with two very different query types
# Query 1: conceptual - vector search should win
compare("What rights do female heirs have over inherited property?")

# Query 2: exact term - BM25 should win  
compare("Section 23 Hindu Succession Act dwelling house")