"""
Text Preprocessing and NLP Feature Extraction Module
INT395 University Project

Provides NLP analysis for interview response evaluation, including:
- Tokenization & sentence segmentation
- Vocabulary diversity (Type-Token Ratio)
- Disfluency / filler-word detection (preserving disfluencies)
- Structural analysis (STAR method compliance)
- Speaking pace (WPM) when paired with duration
"""

import re
import string
from typing import Dict, List, Any, Optional

FILLER_WORDS = {
    "um", "uh", "er", "ah", "like", "you know", "i mean", 
    "actually", "basically", "literally", "sort of", "kind of",
    "so yeah", "honestly", "right"
}

STAR_KEYWORDS = {
    "situation": ["situation", "context", "background", "company", "project", "when i was", "at my previous", "team"],
    "task": ["task", "goal", "objective", "responsibility", "assigned", "challenge", "problem", "needed to"],
    "action": ["action", "implemented", "developed", "created", "designed", "executed", "decided", "built", "solved", "analyzed"],
    "result": ["result", "outcome", "achieved", "improved", "increased", "reduced", "delivered", "successful", "impact", "learned"]
}

class TextPreprocessor:
    """Preprocesses interview response transcripts and extracts linguistic/structural features."""

    def __init__(self, filler_words: Optional[set] = None):
        self.filler_words = filler_words if filler_words is not None else FILLER_WORDS

    def clean_text(self, text: str, preserve_disfluencies: bool = True) -> str:
        """
        Cleans and normalizes text while strictly preserving disfluencies (um, uh)
        for accurate fluency and communication weakness analysis.
        """
        if not text or not isinstance(text, str):
            return ""
            
        # Standardize whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize_words(self, text: str) -> List[str]:
        """Extracts words while preserving lowercased tokens."""
        clean = self.clean_text(text).lower()
        # Remove punctuation except apostrophes in contractions
        clean = re.sub(r"[^\w\s']", "", clean)
        tokens = [t.strip("'") for t in clean.split() if t.strip("'")]
        return tokens

    def tokenize_sentences(self, text: str) -> List[str]:
        """Splits text into sentences based on punctuation boundaries."""
        clean = self.clean_text(text)
        if not clean:
            return []
        sentences = re.split(r"(?<=[.!?])\s+", clean)
        return [s.strip() for s in sentences if s.strip()]

    def extract_features(self, text: str, duration_sec: Optional[float] = None) -> Dict[str, Any]:
        """
        Extracts comprehensive NLP features from a response transcript:
        - word_count
        - unique_word_count
        - sentence_count
        - avg_sentence_length
        - vocabulary_diversity (TTR)
        - filler_word_count
        - filler_word_ratio
        - detected_fillers
        - star_score
        - star_components_found
        - speaking_pace_wpm (if duration provided)
        """
        words = self.tokenize_words(text)
        sentences = self.tokenize_sentences(text)
        
        word_count = len(words)
        unique_word_count = len(set(words))
        sentence_count = max(1, len(sentences))
        avg_sentence_len = round(word_count / sentence_count, 2) if sentence_count > 0 else 0.0
        
        # Vocabulary Diversity: Type-Token Ratio (TTR)
        ttr = round(unique_word_count / word_count, 4) if word_count > 0 else 0.0
        
        # Filler Word Analysis
        text_lower = text.lower() if text else ""
        detected_fillers = {}
        total_fillers = 0
        
        for filler in self.filler_words:
            # Match filler as a distinct word/phrase
            pattern = r"\b" + re.escape(filler) + r"\b"
            count = len(re.findall(pattern, text_lower))
            if count > 0:
                detected_fillers[filler] = count
                total_fillers += count
                
        filler_ratio = round(total_fillers / word_count, 4) if word_count > 0 else 0.0
        
        # STAR Method Analysis
        star_found = {}
        for component, keywords in STAR_KEYWORDS.items():
            found_keywords = [kw for kw in keywords if re.search(r"\b" + re.escape(kw) + r"\b", text_lower)]
            star_found[component] = len(found_keywords) > 0
            
        star_score = round(sum(star_found.values()) / 4.0, 2)
        
        # Speaking Pace (Words Per Minute)
        pace_wpm = None
        if duration_sec and duration_sec > 0:
            pace_wpm = round((word_count / duration_sec) * 60.0, 1)
            
        return {
            "word_count": word_count,
            "unique_word_count": unique_word_count,
            "sentence_count": sentence_count,
            "avg_sentence_length": avg_sentence_len,
            "vocabulary_diversity": ttr,
            "filler_word_count": total_fillers,
            "filler_word_ratio": filler_ratio,
            "detected_fillers": detected_fillers,
            "star_score": star_score,
            "star_components": star_found,
            "speaking_pace_wpm": pace_wpm
        }

