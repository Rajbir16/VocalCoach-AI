"""
Grammar & Linguistic Style Checker (Grammarly-Style Evaluation)
INT395 University Project

Provides genuine, detailed grammatical analysis, error highlighting,
correction suggestions, and overall delivery polish scoring for candidate responses.
"""

import re
from typing import Dict, List, Any, Optional

class GrammarChecker:
    """
    Analyzes candidate text responses for grammar errors, typos, word choice,
    sentence structure, and professional tone issues.
    """

    # Subject-verb mismatch patterns (regex, correction, rule explanation)
    AGREEMENT_RULES = [
        (r"\b(i)\s+(is)\b", "I am", "Subject-verb mismatch: 'I' takes 'am', not 'is'."),
        (r"\b(he|she|it)\s+(are)\b", r"\1 is", "Subject-verb mismatch: Third-person singular requires 'is'."),
        (r"\b(they|we|you)\s+(is)\b", r"\1 are", "Subject-verb mismatch: Plural subjects require 'are'."),
        (r"\b(we|they|you)\s+(was)\b", r"\1 were", "Subject-verb mismatch: Plural subjects take 'were', not 'was'."),
        (r"\b(he|she|it)\s+(don't)\b", r"\1 doesn't", "Subject-verb mismatch: Singular takes 'doesn't'."),
        (r"\b(he|she|it)\s+(have)\b", r"\1 has", "Subject-verb mismatch: Singular takes 'has', not 'have'."),
        (r"\b(they|we|you)\s+(has)\b", r"\1 have", "Subject-verb mismatch: Plural takes 'have', not 'has'.")
    ]

    # Article rules: 'a' vs 'an'
    AN_VOWELS = [
        (r"\b(a)\s+(apple|orange|idea|issue|algorithm|opportunity|interview|experience|objective|error|action|impact|outcome|understanding|increase|engineer|analyst|asset|example)\b",
         r"an \2", "Use article 'an' before words beginning with a vowel sound."),
        (r"\b(an)\s+(project|problem|company|team|challenge|database|task|meeting|question|server|system|career|solution|model|framework|result|table|deadline)\b",
         r"a \2", "Use article 'a' before words beginning with a consonant sound.")
    ]

    # Commonly confused words
    CONFUSED_WORDS = [
        (r"\btheir\s+is\b", "there is", "Confused word: 'their' (possessive) should be 'there' (location/existence)."),
        (r"\btheir\s+are\b", "there are", "Confused word: 'their' should be 'there'."),
        (r"\byour\s+(welcome|right|wrong|good)\b", r"you're \1", "Confused word: 'your' (possessive) vs 'you're' (contraction of you are)."),
        (r"\bbetter\s+then\b", "better than", "Confused word: use 'than' for comparisons ('better than'), not 'then'."),
        (r"\bmore\s+then\b", "more than", "Confused word: use 'than' for comparisons, not 'then'."),
        (r"\bloose\s+(money|time|job|customers|points|focus)\b", r"lose \1", "Confused word: 'loose' (not tight) vs 'lose' (misplace / forfeit)."),
        (r"\bcould\s+of\b", "could have", "Informal error: 'could of' should be 'could have'."),
        (r"\bshould\s+of\b", "should have", "Informal error: 'should of' should be 'should have'."),
        (r"\bwould\s+of\b", "would have", "Informal error: 'would of' should be 'would have'."),
        (r"\balot\b", "a lot", "Spelling: 'alot' is not standard English; use 'a lot'."),
        (r"\bdefinately\b", "definitely", "Spelling typo: 'definately' should be 'definitely'."),
        (r"\bseperate\b", "separate", "Spelling typo: 'seperate' should be 'separate'.")
    ]

    # Informal slang / conversational slang to polish for interviews
    INFORMAL_SLANG = [
        (r"\bgonna\b", "going to", "Informal contraction: in professional interviews, use 'going to' instead of 'gonna'."),
        (r"\bwanna\b", "want to", "Informal contraction: in professional interviews, use 'want to' instead of 'wanna'."),
        (r"\bkinda\b", "kind of", "Informal slang: use 'kind of' or speak more specifically."),
        (r"\bgotta\b", "need to / have to", "Informal contraction: use 'have to' or 'need to'."),
        (r"\byea\b", "yes", "Informal speech: use 'yes' in an interview setting."),
        (r"\byeah\b", "yes", "Informal speech: use 'yes' rather than 'yeah' in a professional interview.")
    ]

    def check_grammar(self, text: str) -> Dict[str, Any]:
        """
        Runs comprehensive grammatical and style checks on input text.

        Returns:
            Dict containing:
                - issues: List of detected issues with sentence, error, suggested fix, and category.
                - total_issues_count: Total issues detected.
                - grammar_score: Quality score from 0 to 100%.
                - corrected_text: Text with automated fixes applied.
                - feedback_summary: Natural-language coaching feedback.
        """
        if not text or not isinstance(text, str) or not text.strip():
            return {
                "issues": [],
                "total_issues_count": 0,
                "grammar_score": 100,
                "corrected_text": "",
                "feedback_summary": "No text provided for analysis."
            }

        issues = []
        corrected_text = text

        # 1. Duplicate word check ("the the", "I I", "and and")
        dup_pattern = r"\b([A-Za-z]+)\s+\1\b"
        for match in re.finditer(dup_pattern, text, flags=re.IGNORECASE):
            word = match.group(1)
            issues.append({
                "category": "Repeated Word",
                "severity": "high",
                "detected": match.group(0),
                "suggestion": word,
                "explanation": f"Duplicate word '{word}' found. Remove the repeated occurrence."
            })
        corrected_text = re.sub(dup_pattern, r"\1", corrected_text, flags=re.IGNORECASE)

        # 2. Subject-verb agreement
        for pattern, repl, explanation in self.AGREEMENT_RULES:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                issues.append({
                    "category": "Subject-Verb Agreement",
                    "severity": "high",
                    "detected": match.group(0),
                    "suggestion": re.sub(pattern, repl, match.group(0), flags=re.IGNORECASE),
                    "explanation": explanation
                })
                corrected_text = re.sub(pattern, repl, corrected_text, flags=re.IGNORECASE)

        # 3. Article usage (a vs an)
        for pattern, repl, explanation in self.AN_VOWELS:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                issues.append({
                    "category": "Article Usage (A vs An)",
                    "severity": "medium",
                    "detected": match.group(0),
                    "suggestion": re.sub(pattern, repl, match.group(0), flags=re.IGNORECASE),
                    "explanation": explanation
                })
                corrected_text = re.sub(pattern, repl, corrected_text, flags=re.IGNORECASE)

        # 4. Commonly confused words
        for pattern, repl, explanation in self.CONFUSED_WORDS:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                issues.append({
                    "category": "Word Choice & Spelling",
                    "severity": "medium",
                    "detected": match.group(0),
                    "suggestion": re.sub(pattern, repl, match.group(0), flags=re.IGNORECASE),
                    "explanation": explanation
                })
                corrected_text = re.sub(pattern, repl, corrected_text, flags=re.IGNORECASE)

        # 5. Informal interview slang
        for pattern, repl, explanation in self.INFORMAL_SLANG:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                issues.append({
                    "category": "Professional Vocabulary",
                    "severity": "low",
                    "detected": match.group(0),
                    "suggestion": repl,
                    "explanation": explanation
                })
                corrected_text = re.sub(pattern, repl, corrected_text, flags=re.IGNORECASE)

        # 6. Lowercase standalone 'i'
        standalone_i_pattern = r"(?<=\s)i(?=[\s',.])|^i(?=[\s',.])"
        for match in re.finditer(standalone_i_pattern, text):
            issues.append({
                "category": "Capitalization",
                "severity": "medium",
                "detected": "i",
                "suggestion": "I",
                "explanation": "The pronoun 'I' must always be capitalized."
            })
            break
        corrected_text = re.sub(standalone_i_pattern, "I", corrected_text)

        # 7. Sentence capitalization and spacing
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        for sentence in sentences:
            # Check lowercase sentence starter
            if sentence and sentence[0].islower():
                issues.append({
                    "category": "Capitalization",
                    "severity": "low",
                    "detected": sentence[:15] + "...",
                    "suggestion": sentence[0].upper() + sentence[1:15] + "...",
                    "explanation": "Sentences must start with a capital letter."
                })
                break

            # Check run-on sentence (> 35 words)
            word_count = len(sentence.split())
            if word_count > 35:
                issues.append({
                    "category": "Sentence Clarity & Run-on",
                    "severity": "medium",
                    "detected": sentence[:40] + f"... ({word_count} words)",
                    "suggestion": "Split into two concise sentences",
                    "explanation": f"Sentence is {word_count} words long. In interviews, long sentences can cause you to lose your train of thought."
                })

        # Calculate Grammar & Style Quality Score (0 - 100)
        # Deductions: high severity = -10, medium = -5, low = -2
        deductions = 0
        for issue in issues:
            if issue["severity"] == "high":
                deductions += 10
            elif issue["severity"] == "medium":
                deductions += 5
            else:
                deductions += 2

        grammar_score = max(50, 100 - deductions)

        # Generate genuine human feedback summary
        if len(issues) == 0:
            summary = "Excellent grammar and professional phrasing! Your sentence structure is clean and easy to follow."
        elif len(issues) <= 2:
            summary = "Strong grammatical foundation with minor polish opportunities. Review the highlighted corrections below."
        elif len(issues) <= 4:
            summary = "Good overall communication, but several grammatical and phrasing issues were detected that can distract the interviewer."
        else:
            summary = "Multiple grammatical and structural mistakes were identified. We recommend reviewing the suggestions below before your live interview."

        return {
            "issues": issues,
            "total_issues_count": len(issues),
            "grammar_score": grammar_score,
            "corrected_text": corrected_text,
            "feedback_summary": summary
        }
