import fitz   # different name then the pip PyMuPDF
from clean_text import clean_judgement_text

# Opens the pdf
doc = fitz.open("data/raw/judgment_01.pdf")

all_text = []
for page_num in range(len(doc)):
    page = doc[page_num]
    raw_text = page.get_text()
    cleaned = clean_judgement_text(raw_text)
    all_text.append(cleaned)

full_document_text = "\n\n".join(all_text) 

print(f"Total characters : {len(full_document_text)}")
print(f"Total page processed : {len(all_text)}")

# Save it so we don't have to re-extract everytime
with open("data/processed/judgement_01.txt", "w", encoding="utf-8") as f:
    f.write(full_document_text)

print("Saved to data/processed/judgement_01.txt")










""" # Temporoay check for Glued letters in a sentence 
for i,line in enumerate(raw_text.split("\n")):
    print(f"{i}: {repr(line)}")
"""