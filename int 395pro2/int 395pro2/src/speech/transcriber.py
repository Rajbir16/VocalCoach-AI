"""
Speech Transcription & ASR Module
INT395 University Project

Transcribes spoken audio into text using SpeechRecognition (Google ASR),
with fallback and error handling.
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional

try:
    import speech_recognition as sr
except ImportError:
    sr = None

class SpeechTranscriber:
    """Automated Speech Recognition (ASR) engine for converting spoken audio to text."""

    def __init__(self):
        self.recognizer = sr.Recognizer() if sr else None

    def transcribe(self, audio_file_path: str, language: str = "en-US") -> Dict[str, Any]:
        """
        Transcribes a WAV audio file into text using ASR.
        
        Args:
            audio_file_path: Path to the WAV audio file.
            language: Speech recognition language code (default 'en-US').
            
        Returns:
            Dict containing:
                - success (bool)
                - transcript (str)
                - source (str): Flagged as 'ASR-generated'
                - error (str or None)
        """
        if not os.path.exists(audio_file_path):
            return {
                "success": False,
                "transcript": "",
                "source": "error",
                "error": f"Audio file not found: {audio_file_path}"
            }
            
        if self.recognizer is None:
            return {
                "success": False,
                "transcript": "",
                "source": "error",
                "error": "SpeechRecognition library is not installed."
            }

        try:
            with sr.AudioFile(audio_file_path) as source:
                # Adjust for ambient noise and record
                self.recognizer.adjust_for_ambient_noise(source, duration=0.2)
                audio_data = self.recognizer.record(source)

            # Recognize using Google Web Speech API (free endpoint)
            text = self.recognizer.recognize_google(audio_data, language=language)
            return {
                "success": True,
                "transcript": text.strip(),
                "source": "ASR-generated (Google Web Speech)",
                "error": None
            }

        except sr.UnknownValueError:
            return {
                "success": False,
                "transcript": "",
                "source": "unrecognized",
                "error": "Speech was captured but audio was unintelligible or muffled."
            }

        except sr.RequestError as e:
            return {
                "success": False,
                "transcript": "",
                "source": "network_error",
                "error": f"ASR network service unavailable: {e}"
            }

        except Exception as e:
            return {
                "success": False,
                "transcript": "",
                "source": "error",
                "error": f"Transcription error: {str(e)}"
            }
