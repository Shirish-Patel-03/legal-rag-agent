import os
import pickle
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer,util

load_dotenv()
client=genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
embed_model=SentenceTransformer("all-MiniLM-L6-v2")

# Load our saved chunks and embeddings from Phase 2
with open("data/processed/judgement_01_embeddings.pkl","rb") as f:
    data=pickle.load(f)

chunks=data["chunks"]
chunk_embeddings=data["embeddings"]

def retrieve_top_chunks(query,top_k=3):
    query_embedding=embed_model.encode(query)
    similarities=util.cos_sim(query_embedding,chunk_embeddings)[0]
    top_indices = similarities.argsort(descending=True)[:top_k]
    return [chunks[idx.item()] for idx in top_indices]

def generate_answer(query,retrieved_chunks):
    # Build the context block form retrived chunks, numbered so that the LLM can site them
    context ="\n\n".join(
        [f"[Chunka{i+1}]:{chunk}" for i,chunk in enumerate(retrieved_chunks)]
    )

    prompt=f"""You are a legal reseach assistant. Answer the question using ONLY the context below . If the context dosen't contain enough information to answer, say so clearly - do not make up information.
    Cite which chunk number(s) you used for each claim, like [Chunk 1]
    CONTEXT: {context}
    QUESTION :{query}
    ANSWER : """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

# Test it 
query= "What did the court say about the dwelling house and tenants?"
retrived=retrieve_top_chunks(query)
answer=generate_answer(query,retrived)

print(f"QUESTION :{query}\n")
print(f"ANSWER :\n{answer}")