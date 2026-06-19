import re

def clean_judgement_text(raw_text):
    lines = raw_text.split("\n")
    cleaned_lines = []

    for line in lines :
        stripped = line.strip()

        # Skip if empty
        if not stripped :
            continue

        #Case 1:-  Skip lines that are just a single letter  - paragraph mark
        if len(stripped) == 1 and stripped.isalpha():
            continue

        # Case 2:- Skip lines that are just a number (likely page number)
        if stripped.isdigit():
            continue

        # Case 3:- Skip lines that are just punctuation mark 
        if len(stripped) <= 2 and not any (c.isalnum() for c in stripped):
            continue

        # Case 4:- Line starts with a single capital letter + space,
        # followed by more real text - strip just that letter prefix
        match = re.match(r"^[A-Z]\s+(.+)",stripped)
        if match :
            stripped = match.group(1)

        cleaned_lines.append(stripped)
        
        # Join lines with spaces ,but insert a paragraph brake after each sentences
        # that ends wthi '.' followed by what looks like a new topic starting
    text= "".join(cleaned_lines)

    return text

"""     
This is the logic:-
The raw text is splitted into indivisual lines.
Then loop goes through each line deciding wether to keep or skip
Line with single alphabet , numbers and pucntuations gets skipped

"""