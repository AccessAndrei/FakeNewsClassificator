import re, string
from typing import Iterable
import nltk
from nltk.corpus import stopwords
nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))

_punct_tbl = str.maketrans("", "", string.punctuation)

def basic_clean(text: str) -> str:
    text = text or ""
    text = text.lower().translate(_punct_tbl)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def remove_stopwords(tokens):
    if not STOPWORDS:
        return list(tokens)
    return [t for t in tokens if t not in STOPWORDS]

def preprocess_text(text: str) -> str:
    text = basic_clean(text)
    toks = text.split()
    toks = remove_stopwords(toks)
    return " ".join(toks)
