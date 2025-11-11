"""
Text Summarization Module
Uses Hugging Face T5 and BART models for generating concise summaries
"""

import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from typing import Dict, List, Any, Optional
import logging
import re
from textblob import TextBlob

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CallSummarizer:
    """Handles text summarization for insurance call transcripts"""
    
    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        """
        Initialize the summarizer with a pre-trained model
        
        Args:
            model_name: Hugging Face model name (t5-small, facebook/bart-large-cnn, etc.)
        """
        self.model_name = model_name
        self.summarizer = None
        self.tokenizer = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the summarization model"""
        try:
            if self.summarizer is None:
                logger.info(f"Loading summarization model: {self.model_name}")
                
                # Use pipeline for easier integration
                self.summarizer = pipeline(
                    "summarization",
                    model=self.model_name,
                    tokenizer=self.model_name,
                    device=0 if torch.cuda.is_available() else -1
                )
                
                logger.info("Summarization model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading summarization model: {str(e)}")
            # Fallback to a simpler model
            try:
                self.summarizer = pipeline(
                    "summarization",
                    model="t5-small",
                    device=0 if torch.cuda.is_available() else -1
                )
                logger.info("Fallback model (t5-small) loaded successfully")
            except Exception as fallback_error:
                logger.error(f"Error loading fallback model: {str(fallback_error)}")
                self.summarizer = None
    
    def _chunk_text(self, text: str, max_length: int = 1000) -> List[str]:
        """
        Split text into chunks that fit within model limits
        
        Args:
            text: Input text to chunk
            max_length: Maximum length per chunk
            
        Returns:
            List of text chunks
        """
        if len(text) <= max_length:
            return [text]
        
        # Split by sentences first
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk + sentence) <= max_length:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    @st.cache_data
    def summarize_text(_self, text: str, max_length: int = 150, min_length: int = 30) -> Dict[str, Any]:
        """
        Summarize the given text
        
        Args:
            text: Input text to summarize
            max_length: Maximum length of summary
            min_length: Minimum length of summary
            
        Returns:
            Dictionary containing summary and metadata
        """
        try:
            if not text or not text.strip():
                return {
                    "summary": "",
                    "key_points": [],
                    "call_type": "unknown",
                    "confidence": 0.0,
                    "error": "Empty text provided"
                }
            
            if _self.summarizer is None:
                # Fallback to rule-based summarization
                return _self._rule_based_summary(text)
            
            # Clean and preprocess text
            cleaned_text = _self._preprocess_text(text)
            
            # Chunk text if too long
            chunks = _self._chunk_text(cleaned_text, max_length=1000)
            summaries = []
            
            for chunk in chunks:
                if len(chunk.strip()) > 50:  # Only summarize substantial chunks
                    try:
                        result = _self.summarizer(
                            chunk,
                            max_length=max_length,
                            min_length=min_length,
                            do_sample=False
                        )
                        summaries.append(result[0]['summary_text'])
                    except Exception as chunk_error:
                        logger.warning(f"Error summarizing chunk: {chunk_error}")
                        # Add the chunk as-is if summarization fails
                        summaries.append(chunk[:max_length])
            
            # Combine summaries if multiple chunks
            if len(summaries) > 1:
                combined_summary = " ".join(summaries)
                # Re-summarize the combined summary if it's too long
                if len(combined_summary) > max_length * 2:
                    try:
                        final_result = _self.summarizer(
                            combined_summary,
                            max_length=max_length,
                            min_length=min_length,
                            do_sample=False
                        )
                        final_summary = final_result[0]['summary_text']
                    except:
                        final_summary = combined_summary[:max_length]
                else:
                    final_summary = combined_summary
            else:
                final_summary = summaries[0] if summaries else ""
            
            # Extract key information
            key_points = _self._extract_key_points(text)
            call_type = _self._classify_call_type(text)
            
            return {
                "summary": final_summary.strip(),
                "key_points": key_points,
                "call_type": call_type,
                "confidence": 0.85,  # Placeholder confidence score
                "original_length": len(text),
                "summary_length": len(final_summary)
            }
            
        except Exception as e:
            logger.error(f"Error during summarization: {str(e)}")
            return _self._rule_based_summary(text)
    
    def _rule_based_summary(self, text: str) -> Dict[str, Any]:
        """
        Fallback rule-based summarization when ML models are unavailable
        
        Args:
            text: Input text to summarize
            
        Returns:
            Dictionary containing summary and metadata
        """
        try:
            # Simple sentence extraction based on keywords and length
            sentences = re.split(r'(?<=[.!?])\s+', text)
            
            # Score sentences based on insurance-related keywords
            insurance_keywords = [
                'claim', 'policy', 'premium', 'coverage', 'accident', 'damage',
                'repair', 'estimate', 'deductible', 'claimant', 'incident',
                'vehicle', 'property', 'liability', 'collision', 'comprehensive'
            ]
            
            scored_sentences = []
            for sentence in sentences:
                score = 0
                sentence_lower = sentence.lower()
                
                # Score based on keywords
                for keyword in insurance_keywords:
                    score += sentence_lower.count(keyword) * 2
                
                # Score based on length (prefer medium-length sentences)
                if 20 <= len(sentence) <= 100:
                    score += 1
                
                # Score based on position (first and last sentences are important)
                if sentence in [sentences[0], sentences[-1]]:
                    score += 2
                
                scored_sentences.append((sentence, score))
            
            # Sort by score and take top sentences
            scored_sentences.sort(key=lambda x: x[1], reverse=True)
            top_sentences = [sent[0] for sent in scored_sentences[:3]]
            
            summary = ". ".join(top_sentences)
            if summary and not summary.endswith('.'):
                summary += "."
            
            return {
                "summary": summary,
                "key_points": self._extract_key_points(text),
                "call_type": self._classify_call_type(text),
                "confidence": 0.6,  # Lower confidence for rule-based
                "original_length": len(text),
                "summary_length": len(summary),
                "method": "rule_based"
            }
            
        except Exception as e:
            logger.error(f"Error in rule-based summarization: {str(e)}")
            return {
                "summary": text[:200] + "..." if len(text) > 200 else text,
                "key_points": [],
                "call_type": "unknown",
                "confidence": 0.3,
                "error": str(e)
            }
    
    def _preprocess_text(self, text: str) -> str:
        """
        Clean and preprocess text for summarization
        
        Args:
            text: Raw text to preprocess
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove timestamps and speaker labels (basic patterns)
        text = re.sub(r'\d{1,2}:\d{2}:\d{2}', '', text)
        text = re.sub(r'\[Speaker \d+\]', '', text)
        text = re.sub(r'Agent:', 'Agent said:', text)
        text = re.sub(r'Customer:', 'Customer said:', text)
        
        return text.strip()
    
    def _extract_key_points(self, text: str) -> List[str]:
        """
        Extract key points from the conversation
        
        Args:
            text: Input text
            
        Returns:
            List of key points
        """
        key_points = []
        text_lower = text.lower()
        
        # Insurance-specific key point extraction
        if 'claim' in text_lower:
            key_points.append("Customer discussing a claim")
        
        if 'accident' in text_lower or 'crash' in text_lower:
            key_points.append("Accident/crash incident mentioned")
        
        if 'policy' in text_lower:
            key_points.append("Policy-related discussion")
        
        if 'premium' in text_lower or 'payment' in text_lower:
            key_points.append("Payment/premium discussion")
        
        if 'coverage' in text_lower:
            key_points.append("Coverage inquiry or issue")
        
        if 'repair' in text_lower or 'estimate' in text_lower:
            key_points.append("Repair or estimate discussion")
        
        if 'urgent' in text_lower or 'emergency' in text_lower:
            key_points.append("Urgent situation")
        
        if 'complaint' in text_lower or 'issue' in text_lower:
            key_points.append("Customer complaint or issue")
        
        return key_points[:5]  # Limit to top 5 key points
    
    def _classify_call_type(self, text: str) -> str:
        """
        Classify the type of call based on content
        
        Args:
            text: Input text
            
        Returns:
            Call type classification
        """
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['claim', 'accident', 'crash', 'damage']):
            return "claim_inquiry"
        elif any(word in text_lower for word in ['new policy', 'quote', 'coverage', 'premium']):
            return "new_policy"
        elif any(word in text_lower for word in ['complaint', 'issue', 'problem', 'dissatisfied']):
            return "complaint"
        elif any(word in text_lower for word in ['cancel', 'terminate', 'end policy']):
            return "cancellation"
        elif any(word in text_lower for word in ['update', 'change', 'modify']):
            return "policy_update"
        else:
            return "general_inquiry"

# Global summarizer instance
@st.cache_resource
def get_summarizer(model_name: str = "facebook/bart-large-cnn") -> CallSummarizer:
    """Get a cached summarizer instance"""
    return CallSummarizer(model_name=model_name)

def demo_summarization():
    """Demo function for testing summarization"""
    summarizer = get_summarizer()
    
    sample_text = """
    Customer: Hi, I need to file a claim for an accident that happened yesterday. 
    I was rear-ended at a red light on Main Street around 3 PM. The other driver 
    was clearly at fault and admitted it. My car has significant damage to the 
    rear bumper and trunk area. I have the police report number and photos of 
    the damage. Can you help me get this started?
    
    Agent: I'm sorry to hear about your accident. I can definitely help you file 
    this claim. Let me get some basic information from you first. Can you provide 
    your policy number and the police report number?
    
    Customer: My policy number is ABC123456 and the police report is #789. 
    I'm really concerned about getting this resolved quickly because I need my 
    car for work.
    """
    
    result = summarizer.summarize_text(sample_text)
    print("Summary:", result['summary'])
    print("Key Points:", result['key_points'])
    print("Call Type:", result['call_type'])

if __name__ == "__main__":
    demo_summarization()
