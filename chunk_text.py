import re

def chunk_by_sentences(text, max_chunk_size=1500):
    # Split into sentences - looks for '.', '?', or ':' followed by a space and capital letter
    sentences = re.split(r'(?<=[.?:])\s+(?=[A-Z])', text)
    
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(current_chunk) + len(sentence) > max_chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk = current_chunk + " " + sentence if current_chunk else sentence

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks