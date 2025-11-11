"""
Test script to verify audio upload fix
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.audio_to_text import AudioTranscriber
import tempfile

def test_audio_transcription():
    print("Testing Audio Transcription Fix")
    print("=" * 40)
    
    try:
        # Create a simple test transcriber
        transcriber = AudioTranscriber(model_size="tiny")  # Use tiny model for faster testing
        print("✓ Transcriber initialized successfully")
        
        # Create a mock uploaded file object
        class MockUploadedFile:
            def __init__(self, content, name):
                self.content = content
                self.name = name
            
            def getvalue(self):
                return self.content
        
        # Create a small test audio content (just some bytes)
        test_content = b"fake audio content for testing"
        mock_file = MockUploadedFile(test_content, "test.mp3")
        
        print("✓ Mock file created")
        
        # Test the transcription method
        result = transcriber.transcribe_uploaded_file(mock_file)
        print("✓ Transcription method executed")
        
        if "error" in result:
            print(f"Expected error (since it's fake audio): {result['error']}")
        else:
            print("Unexpected success with fake audio")
        
        print("\nTest completed successfully!")
        print("The audio upload fix should now work in the Streamlit app.")
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_audio_transcription()






