from chunk_text import chunk_by_sentences

with open("data/processed/judgement_01.txt","r",encoding="utf-8") as f:
    text=f.read()

chunks = chunk_by_sentences(text)
print(f"Total chunks created :{len(chunks)}")
print()
for i,chunks in enumerate(chunks[:3]):
    print(f"---CHUNK{i}(length:{len(chunks)}chars)----")
    print(chunks[:300])    # First 300 characters only so we don't flood the terminal
    print()