import re

def tokenize(text):
    text = text.lower()
    tokens = re.findall(r'\b[a-z0-9]+\b', text)
    stopwords = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
        "for", "of", "with", "by", "from", "is", "was", "are", "were",
        "be", "been", "has", "have", "had", "that", "this", "it", "its"
    }
    return [token for token in tokens if token not in stopwords]