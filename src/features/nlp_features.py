"""
NLP and Text Feature Engineering Module (Phase 4)
INT395 University Project

Provides TF-IDF vectorization and linguistic feature pipelines for
text response assessment and interview practice simulation.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from src.preprocessing.text_preprocessor import TextPreprocessor
from typing import Dict, List, Any, Optional

class ResponseTextFeatureExtractor:
    """Extracts combined TF-IDF and linguistic disfluency/structural features from text."""

    def __init__(self, max_tfidf_features: int = 50):
        self.preprocessor = TextPreprocessor()
        self.max_tfidf_features = max_tfidf_features
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_tfidf_features,
            stop_words="english",
            ngram_range=(1, 2)
        )
        self.is_fitted = False

    def extract_linguistic_features(self, text: str, duration_sec: Optional[float] = None) -> Dict[str, Any]:
        """Extracts disfluency, vocabulary diversity, and structural metrics."""
        return self.preprocessor.extract_features(text, duration_sec=duration_sec)

    def fit_tfidf(self, corpus: List[str]):
        """Fits TF-IDF vectorizer on response text corpus."""
        clean_corpus = [self.preprocessor.clean_text(doc) for doc in corpus if doc]
        if len(clean_corpus) > 0:
            self.tfidf_vectorizer.fit(clean_corpus)
            self.is_fitted = True
        return self

    def transform_tfidf(self, text: str) -> np.ndarray:
        """Transforms text to TF-IDF sparse/dense vector."""
        if not self.is_fitted:
            # Fit on text dynamically if not pre-fitted
            self.fit_tfidf([text])
        clean = self.preprocessor.clean_text(text)
        return self.tfidf_vectorizer.transform([clean]).toarray()[0]

