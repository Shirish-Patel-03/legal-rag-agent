from sentence_transformers import SentenceTransformer,util
import pickle

model = SentenceTransformer('all-MiniLM-L6-v2')

# Load our saved chunks and embeddings
with open("data/processed/judgement_01_embeddings.pkl", "rb") as f:
    data=pickle.load(f)

chunks = data["chunks"]
chunks_embeddings = data["embeddings"]

# Ask a question
query = " What did the court say about the dwelling house and tenants?"

# Embed query the same way we embedded the chunks
query_embedding = model.encode(query)

# Compare the query against every chunk , get similarity scores
similarities = util.cos_sim(query_embedding,chunks_embeddings)[0]

# Find the top 3 most similar chunks
top_results = similarities.argsort(descending=True)[:3]

print(f"Query: {query}\n")
for rank,idx in enumerate(top_results):
    idx = idx.item()
    score=similarities[idx].item()
    print(f"---Rank{rank+1}(similarity:{score:.4f})")
    print(chunks[idx][:400])
    print()
