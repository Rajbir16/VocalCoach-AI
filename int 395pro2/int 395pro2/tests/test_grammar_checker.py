"""
Test Suite for Grammar and Linguistic Style Checker
INT395 University Project
"""

import pytest
from src.preprocessing.grammar_checker import GrammarChecker

def test_grammar_checker_clean_text():
    checker = GrammarChecker()
    clean_sentence = "In my previous project, I implemented database indexing, which improved response latency by forty percent."
    res = checker.check_grammar(clean_sentence)
    assert res["total_issues_count"] == 0
    assert res["grammar_score"] == 100
    assert "Excellent" in res["feedback_summary"]

def test_grammar_checker_detects_duplicate_words():
    checker = GrammarChecker()
    text = "We faced a major issue in the the database."
    res = checker.check_grammar(text)
    assert res["total_issues_count"] > 0
    categories = [i["category"] for i in res["issues"]]
    assert "Repeated Word" in categories

def test_grammar_checker_detects_subject_verb_mismatch():
    checker = GrammarChecker()
    text = "They is working on the project."
    res = checker.check_grammar(text)
    categories = [i["category"] for i in res["issues"]]
    assert "Subject-Verb Agreement" in categories

def test_grammar_checker_detects_articles():
    checker = GrammarChecker()
    text = "I worked on a algorithm for the project."
    res = checker.check_grammar(text)
    categories = [i["category"] for i in res["issues"]]
    assert "Article Usage (A vs An)" in categories

def test_grammar_checker_detects_confused_words():
    checker = GrammarChecker()
    text = "Their is a problem and we could of done better then that."
    res = checker.check_grammar(text)
    assert res["total_issues_count"] >= 2

def test_grammar_checker_empty_input():
    checker = GrammarChecker()
    res = checker.check_grammar("")
    assert res["total_issues_count"] == 0
    assert res["grammar_score"] == 100
