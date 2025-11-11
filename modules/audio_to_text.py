"""
Audio to Text Transcription Module
Uses OpenAI Whisper for local speech-to-text conversion
"""

import whisper
import streamlit as st
from pathlib import Path
import tempfile
import os
from typing import Optional, Dict, Any
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioTranscriber:
    """Handles audio transcription using Whisper"""
    
    def __init__(self, model_size: str = "base"):
        """
        Initialize the transcriber with a Whisper model
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
        """
        self.model_size = model_size
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the Whisper model"""
        try:
            if self.model is None:
                logger.info(f"Loading Whisper model: {self.model_size}")
                self.model = whisper.load_model(self.model_size)
                logger.info("Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading Whisper model: {str(e)}")
            raise
    
    @st.cache_data
    def transcribe_audio_file(_self, audio_file_path: str) -> Dict[str, Any]:
        """
        Transcribe an audio file to text
        
        Args:
            audio_file_path: Path to the audio file
            
        Returns:
            Dictionary containing transcription results
        """
        try:
            if not os.path.exists(audio_file_path):
                raise FileNotFoundError(f"Audio file not found: {audio_file_path}")
            
            logger.info(f"Transcribing audio file: {audio_file_path}")
            
            # Transcribe the audio
            result = _self.model.transcribe(audio_file_path)
            
            # Extract segments for detailed analysis
            segments = []
            for segment in result["segments"]:
                segments.append({
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"].strip(),
                    "confidence": getattr(segment, "avg_logprob", 0.0)
                })
            
            transcription_result = {
                "full_text": result["text"].strip(),
                "segments": segments,
                "language": result.get("language", "unknown"),
                "duration": segments[-1]["end"] if segments else 0,
                "confidence": sum(seg["confidence"] for seg in segments) / len(segments) if segments else 0
            }
            
            logger.info("Transcription completed successfully")
            return transcription_result
            
        except Exception as e:
            logger.error(f"Error during transcription: {str(e)}")
            return {
                "full_text": "",
                "segments": [],
                "language": "unknown",
                "duration": 0,
                "confidence": 0,
                "error": str(e)
            }
    
    def transcribe_uploaded_file(self, uploaded_file) -> Dict[str, Any]:
        """
        Transcribe an uploaded audio file from Streamlit
        
        Args:
            uploaded_file: Streamlit uploaded file object
            
        Returns:
            Dictionary containing transcription results
        """
        tmp_file_path = None
        try:
            # Get file extension
            file_extension = uploaded_file.name.split('.')[-1].lower()
            if file_extension not in ['wav', 'mp3', 'm4a', 'flac', 'ogg', 'wma']:
                file_extension = 'wav'  # Default fallback
            
            # Create temporary file with explicit path
            import uuid
            temp_dir = tempfile.gettempdir()
            unique_id = str(uuid.uuid4())[:8]
            tmp_file_path = os.path.join(temp_dir, f"streamlit_audio_{unique_id}.{file_extension}")
            
            # Write file content
            with open(tmp_file_path, 'wb') as f:
                f.write(uploaded_file.getvalue())
            
            logger.info(f"Created temporary file: {tmp_file_path}")
            logger.info(f"File exists: {os.path.exists(tmp_file_path)}")
            logger.info(f"File size: {os.path.getsize(tmp_file_path)} bytes")
            
            # Transcribe the temporary file
            result = self._transcribe_file_direct(tmp_file_path)
            
            return result
            
        except Exception as e:
            logger.error(f"Error transcribing uploaded file: {str(e)}")
            return {
                "full_text": "",
                "segments": [],
                "language": "unknown",
                "duration": 0,
                "confidence": 0,
                "error": str(e)
            }
        finally:
            # Clean up temporary file
            if tmp_file_path and os.path.exists(tmp_file_path):
                try:
                    os.unlink(tmp_file_path)
                    logger.info(f"Cleaned up temporary file: {tmp_file_path}")
                except Exception as cleanup_error:
                    logger.warning(f"Could not clean up temporary file: {cleanup_error}")
    
    def _transcribe_file_direct(self, audio_file_path: str) -> Dict[str, Any]:
        """
        Direct transcription without caching for uploaded files
        
        Args:
            audio_file_path: Path to the audio file
            
        Returns:
            Dictionary containing transcription results
        """
        try:
            if not os.path.exists(audio_file_path):
                raise FileNotFoundError(f"Audio file not found: {audio_file_path}")
            
            logger.info(f"Transcribing audio file: {audio_file_path}")
            
            # Transcribe the audio directly
            result = self.model.transcribe(audio_file_path)
            
            # Extract segments for detailed analysis
            segments = []
            for segment in result["segments"]:
                segments.append({
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"].strip(),
                    "confidence": getattr(segment, "avg_logprob", 0.0)
                })
            
            transcription_result = {
                "full_text": result["text"].strip(),
                "segments": segments,
                "language": result.get("language", "unknown"),
                "duration": segments[-1]["end"] if segments else 0,
                "confidence": sum(seg["confidence"] for seg in segments) / len(segments) if segments else 0
            }
            
            logger.info("Transcription completed successfully")
            return transcription_result
            
        except Exception as e:
            logger.error(f"Error during transcription: {str(e)}")
            return {
                "full_text": "",
                "segments": [],
                "language": "unknown",
                "duration": 0,
                "confidence": 0,
                "error": str(e)
            }
    
    def get_supported_formats(self) -> list:
        """Get list of supported audio formats"""
        return ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.wma']
    
    def validate_audio_file(self, file_path: str) -> bool:
        """
        Validate if the audio file format is supported
        
        Args:
            file_path: Path to the audio file
            
        Returns:
            True if supported, False otherwise
        """
        file_extension = Path(file_path).suffix.lower()
        return file_extension in self.get_supported_formats()

# Global transcriber instance
@st.cache_resource
def get_transcriber(model_size: str = "base") -> AudioTranscriber:
    """Get a cached transcriber instance"""
    return AudioTranscriber(model_size=model_size)

def demo_transcription():
    """Demo function for testing transcription"""
    transcriber = get_transcriber()
    
    # Test with a sample audio file if available
    sample_files = [
        "modules/data/sample_calls/sample_call_1.wav",
        "modules/data/sample_calls/sample_call_2.mp3"
    ]
    
    for sample_file in sample_files:
        if os.path.exists(sample_file):
            result = transcriber.transcribe_audio_file(sample_file)
            print(f"Transcription for {sample_file}:")
            print(f"Text: {result['full_text'][:100]}...")
            print(f"Duration: {result['duration']:.2f} seconds")
            print(f"Language: {result['language']}")
            print("-" * 50)

if __name__ == "__main__":
    demo_transcription()
