"""
Test Suite for Speech Transcriber (ASR)
INT395 University Project
"""

import pytest
from pathlib import Path
from src.speech.transcriber import SpeechTranscriber

def test_speech_transcriber_initialization():
    transcriber = SpeechTranscriber()
    assert transcriber is not None

def test_transcribe_missing_file():
    transcriber = SpeechTranscriber()
    res = transcriber.transcribe("non_existent_file.wav")
    assert res["success"] is False
    assert "not found" in res["error"]
