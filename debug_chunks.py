with open("data/processed/judgement_01.txt","r",encoding="utf-8") as f:
    text=f.read()

parts=text.split("\n\n")
print(f"Number of parts after splitting on blank lines :{len(parts)}")
for i,p in enumerate(parts[:5]):
    print(f"Parts {i}: {len(p)} chars")