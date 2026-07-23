import pickle
from sentence_transformers import SentenceTransformer,util
from utils import tokenize

# Load both indexes
with open("data/processed/judgement_01_embeddings.pkl","rb") as f:
    embed_data= pickle.load(f)

with open("data/processed/judgement_01_bm25.pkl","rb") as f :
    bm25_data=pickle.load(f)


chunks = embed_data["chunks"]
chunk_embeddings = embed_data["embeddings"]
bm25 = bm25_data["bm25"]

embed_model = SentenceTransformer('all-MiniLM-L6-v2')

def hybrid_search(query,top_k=3,k=60):
    #----- Vector search ranking ---
    query_embeddings = embed_model.encode(query)
    similarities = util.cos_sim(query_embeddings , chunk_embeddings)[0]
    vector_ranked = similarities.argsort(descending=True).tolist()

    # --- BM25 search rankings ---
    tokenized_query = tokenize(query)
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_ranked = sorted(range(len(bm25_scores)),key=lambda i : bm25_scores[i],reverse=True)

    # --- Reciprocal rank fusion ---
    rrf_scores ={}

    for rank, idx in enumerate(vector_ranked):
        rrf_scores[idx] = rrf_scores.get(idx,0) +1 /(k+ rank +1)

    for rank, idx in enumerate(bm25_ranked):
            rrf_scores[idx] = rrf_scores.get(idx,0) +1 /(k+ rank +1)

    # Sort by combined RRF scores
    sorted_chunks = sorted(rrf_scores.items(), key=lambda x : x[1], reverse =True)[:top_k]

    return[(chunks[idx] ,score) for idx,score in sorted_chunks]


if __name__ == "__main__":
    queries = [
        "What rights do female heirs have over inherited property?",
        "Section 23 Hindu Succession Act dwelling house"
    ]

    for query in queries:
        print(f"\nQUERY: {query}")
        print("=" * 60)
        results = hybrid_search(query)
        for rank, (result_chunk, score) in enumerate(results):
            print(f"Rank {rank+1} (RRF score: {score:.4f}): {result_chunk[:200]}")
        print()
