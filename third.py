#!/usr/bin/env python3
"""
Simple NLP Chatbot (NLTK + scikit-learn)
Save as: chatbot_nlp.py
Run: python chatbot_nlp.py
"""

import sys
import json
import os
import readline   # nicer CLI editing on unix
from typing import List, Tuple

# --- try imports and give friendly message if not installed ---
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
except Exception as e:
    print("This script requires `nltk`. Install with: pip install nltk")
    raise

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception as e:
    print("This script requires `scikit-learn`. Install with: pip install scikit-learn")
    raise

# --- NLTK setup helper (first run) ---
def ensure_nltk_data():
    needed = ["punkt", "wordnet", "omw-1.4", "stopwords"]
    for pkg in needed:
        try:
            nltk.data.find(pkg)
        except LookupError:
            print(f"Downloading NLTK package: {pkg} ...")
            nltk.download(pkg)

# --- Example corpus (intents) ---
# You can replace / extend this list or load from a JSON file.
INTENTS = [
    {
        "tag": "greeting",
        "patterns": ["hello", "hi", "hey", "good morning", "good evening"],
        "responses": ["Hello! How can I help you today?", "Hi there — what can I do for you?"]
    },
    {
        "tag": "goodbye",
        "patterns": ["bye", "goodbye", "see you", "see ya"],
        "responses": ["Goodbye! Have a grea]()
