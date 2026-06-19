from sentence_transformers import SentenceTransformer
from chunk_text import chunk_by_sentences
import pickle                                            # We're using pickle to save this to disk — it's Python's built-in way of saving objects (lists, arrays, dictionaries) exactly as they are in memory, so we can reload them later without recomputing anything.

# Load a pre-trained embedding model - download once,then cached locally
model=SentenceTransformer('all-MiniLM-L6-v2')

# Load the clean judgement text
with open("data/processed/judgement_01.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Reuse the chunking function we already build 
chunks= chunk_by_sentences(text)
print(f"Total chunks to embed:{len(chunks)}")

# Embed every chunk - this turns our list of text into list of vectors
chunk_embeddings = model.encode(chunks,show_progress_bar=True)

print(f"Shape pf all embeddings :{chunk_embeddings.shape}")

# Save both the chunk(text) and their embedding(nubers) together
# so we don't have to reembedd everytime we want to search

with open("data/processed/judgement_01_embeddings.pkl","wb") as f:
    pickle.dump({"chunks": chunks,"embeddings":chunk_embeddings},f)

print("Saved chunks and embeddings to data/processed/judgement_01_embeddings.pkl")
































"""

# Try it on single sentence first
sample_text = "The court held that anticipatory bail can be granted in dowry harassment cases."
embedding = model.encode(sample_text)

print(f"Embedding shape :{embedding.shape}")
print(f"First 10 numbers: {embedding[:10]}")

# Two sentences that mean similar things, worded very differently
sentence_a = "The court held that anticipatory bail can be granted in dowry harassment cases."
sentence_b = "Pre-arrest protection was allowed by the judges in matters involving dowry cruelty."

# A sentence about something completely unrelated
sentence_c = "The dwelling house was inherited by the deceased's daughters under Section 23."

embedding_a = model.encode(sentence_a)
embedding_b = model.encode(sentence_b)
embedding_c = model.encode(sentence_c)

similarity_ab = util.cos_sim(embedding_a, embedding_b)
similarity_ac = util.cos_sim(embedding_a, embedding_c)

print(f"Similarity between A and B (should be HIGH - similar meaning): {similarity_ab.item():.4f}")
print(f"Similarity between A and C (should be LOWER - different topic): {similarity_ac.item():.4f}")

"""