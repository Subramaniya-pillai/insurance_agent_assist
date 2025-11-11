"""
Sentiment Analysis Module
Uses TextBlob and DistilBERT for detecting customer mood and emotions
"""

import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
from textblob import TextBlob
import re
from typing import Dict, List, Any, Optional, Tuple
import logging
import numpy as np

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SentimentAnalyzer:
    """Handles sentiment analysis for insurance call transcripts"""
    
    def __init__(self):
        """Initialize the sentiment analyzer"""
        self.textblob_analyzer = None
        self.distilbert_analyzer = None
        self.emotion_analyzer = None
        self._load_models()
    
    def _load_models(self):
        """Load sentiment analysis models"""
        try:
            # Load DistilBERT for sentiment analysis
            logger.info("Loading DistilBERT sentiment model...")
            self.distilbert_analyzer = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english",
                device=0 if torch.cuda.is_available() else -1
            )
            logger.info("DistilBERT sentiment model loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load DistilBERT model: {str(e)}")
            self.distilbert_analyzer = None
        
        try:
            # Load emotion analysis model
            logger.info("Loading emotion analysis model...")
            self.emotion_analyzer = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                device=0 if torch.cuda.is_available() else -1
            )
            logger.info("Emotion analysis model loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load emotion model: {str(e)}")
            self.emotion_analyzer = None
    
    @st.cache_data
    def analyze_sentiment(_self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment of the given text
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary containing sentiment analysis results
        """
        try:
            if not text or not text.strip():
                return {
                    "overall_sentiment": "neutral",
                    "confidence": 0.0,
                    "polarity": 0.0,
                    "subjectivity": 0.0,
                    "emotions": [],
                    "escalation_risk": "low",
                    "recommendations": [],
                    "error": "Empty text provided"
                }
            
            # Clean text
            cleaned_text = _self._preprocess_text(text)
            
            # Analyze with multiple methods
            textblob_result = _self._analyze_with_textblob(cleaned_text)
            distilbert_result = _self._analyze_with_distilbert(cleaned_text)
            emotion_result = _self._analyze_emotions(cleaned_text)
            
            # Combine results
            overall_sentiment = _self._combine_sentiment_results(
                textblob_result, distilbert_result
            )
            
            # Calculate escalation risk
            escalation_risk = _self._calculate_escalation_risk(
                textblob_result, emotion_result, cleaned_text
            )
            
            # Generate recommendations
            recommendations = _self._generate_recommendations(
                overall_sentiment, escalation_risk, emotion_result
            )
            
            return {
                "overall_sentiment": overall_sentiment,
                "confidence": max(
                    textblob_result.get("confidence", 0),
                    distilbert_result.get("confidence", 0)
                ),
                "polarity": textblob_result.get("polarity", 0),
                "subjectivity": textblob_result.get("subjectivity", 0),
                "emotions": emotion_result.get("emotions", []),
                "escalation_risk": escalation_risk,
                "recommendations": recommendations,
                "textblob_result": textblob_result,
                "distilbert_result": distilbert_result
            }
            
        except Exception as e:
            logger.error(f"Error during sentiment analysis: {str(e)}")
            return {
                "overall_sentiment": "neutral",
                "confidence": 0.0,
                "polarity": 0.0,
                "subjectivity": 0.0,
                "emotions": [],
                "escalation_risk": "low",
                "recommendations": [],
                "error": str(e)
            }
    
    def _analyze_with_textblob(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment using TextBlob
        
        Args:
            text: Input text
            
        Returns:
            TextBlob analysis results
        """
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            # Convert polarity to sentiment label
            if polarity > 0.1:
                sentiment = "positive"
            elif polarity < -0.1:
                sentiment = "negative"
            else:
                sentiment = "neutral"
            
            # Calculate confidence based on polarity magnitude
            confidence = min(abs(polarity) * 2, 1.0) if sentiment != "neutral" else 0.5
            
            return {
                "sentiment": sentiment,
                "polarity": polarity,
                "subjectivity": subjectivity,
                "confidence": confidence
            }
            
        except Exception as e:
            logger.error(f"Error in TextBlob analysis: {str(e)}")
            return {
                "sentiment": "neutral",
                "polarity": 0.0,
                "subjectivity": 0.0,
                "confidence": 0.0
            }
    
    def _analyze_with_distilbert(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment using DistilBERT
        
        Args:
            text: Input text
            
        Returns:
            DistilBERT analysis results
        """
        try:
            if self.distilbert_analyzer is None:
                return {"sentiment": "neutral", "confidence": 0.0}
            
            # Truncate text if too long
            max_length = 512
            if len(text) > max_length:
                text = text[:max_length]
            
            result = self.distilbert_analyzer(text)[0]
            
            return {
                "sentiment": result["label"].lower(),
                "confidence": result["score"]
            }
            
        except Exception as e:
            logger.error(f"Error in DistilBERT analysis: {str(e)}")
            return {"sentiment": "neutral", "confidence": 0.0}
    
    def _analyze_emotions(self, text: str) -> Dict[str, Any]:
        """
        Analyze emotions in the text
        
        Args:
            text: Input text
            
        Returns:
            Emotion analysis results
        """
        try:
            if self.emotion_analyzer is None:
                return {"emotions": []}
            
            # Truncate text if too long
            max_length = 512
            if len(text) > max_length:
                text = text[:max_length]
            
            results = self.emotion_analyzer(text)
            
            # Extract top emotions
            emotions = []
            for result in results[:3]:  # Top 3 emotions
                emotions.append({
                    "emotion": result["label"],
                    "confidence": result["score"]
                })
            
            return {"emotions": emotions}
            
        except Exception as e:
            logger.error(f"Error in emotion analysis: {str(e)}")
            return {"emotions": []}
    
    def _combine_sentiment_results(self, textblob_result: Dict, distilbert_result: Dict) -> str:
        """
        Combine results from different sentiment analysis methods
        
        Args:
            textblob_result: TextBlob analysis results
            distilbert_result: DistilBERT analysis results
            
        Returns:
            Combined sentiment label
        """
        # Weight the results based on confidence
        textblob_sentiment = textblob_result.get("sentiment", "neutral")
        distilbert_sentiment = distilbert_result.get("sentiment", "neutral")
        
        textblob_confidence = textblob_result.get("confidence", 0)
        distilbert_confidence = distilbert_result.get("confidence", 0)
        
        # If both agree, use that sentiment
        if textblob_sentiment == distilbert_sentiment:
            return textblob_sentiment
        
        # If they disagree, use the one with higher confidence
        if distilbert_confidence > textblob_confidence:
            return distilbert_sentiment
        else:
            return textblob_sentiment
    
    def _calculate_escalation_risk(self, textblob_result: Dict, emotion_result: Dict, text: str) -> str:
        """
        Calculate escalation risk based on sentiment and emotions
        
        Args:
            textblob_result: TextBlob analysis results
            emotion_result: Emotion analysis results
            text: Original text
            
        Returns:
            Escalation risk level (low, medium, high)
        """
        risk_score = 0
        
        # Sentiment-based risk
        polarity = textblob_result.get("polarity", 0)
        if polarity < -0.3:
            risk_score += 3
        elif polarity < -0.1:
            risk_score += 1
        
        # Emotion-based risk
        emotions = emotion_result.get("emotions", [])
        high_risk_emotions = ["anger", "fear", "disgust", "sadness"]
        for emotion in emotions:
            if emotion["emotion"] in high_risk_emotions and emotion["confidence"] > 0.5:
                risk_score += 2
        
        # Keyword-based risk
        high_risk_keywords = [
            "terrible", "awful", "horrible", "worst", "disgusted", "furious",
            "angry", "frustrated", "disappointed", "unacceptable", "demand",
            "speak to manager", "cancel", "sue", "complaint", "escalate"
        ]
        
        text_lower = text.lower()
        for keyword in high_risk_keywords:
            if keyword in text_lower:
                risk_score += 1
        
        # Determine risk level
        if risk_score >= 5:
            return "high"
        elif risk_score >= 2:
            return "medium"
        else:
            return "low"
    
    def _generate_recommendations(self, sentiment: str, escalation_risk: str, emotion_result: Dict) -> List[str]:
        """
        Generate recommendations based on sentiment analysis
        
        Args:
            sentiment: Overall sentiment
            escalation_risk: Escalation risk level
            emotion_result: Emotion analysis results
            
        Returns:
            List of recommendations
        """
        recommendations = []
        
        # Sentiment-based recommendations
        if sentiment == "negative":
            recommendations.append("Use empathetic language and active listening")
            recommendations.append("Acknowledge the customer's concerns")
            if escalation_risk == "high":
                recommendations.append("Consider escalating to a senior agent")
                recommendations.append("Offer immediate resolution or compensation")
        
        # Emotion-based recommendations
        emotions = emotion_result.get("emotions", [])
        if emotions:
            top_emotion = emotions[0]["emotion"]
            if top_emotion == "anger":
                recommendations.append("Remain calm and professional")
                recommendations.append("Focus on problem-solving")
            elif top_emotion == "fear":
                recommendations.append("Provide reassurance and clear information")
                recommendations.append("Address concerns directly")
            elif top_emotion == "sadness":
                recommendations.append("Show compassion and understanding")
                recommendations.append("Offer additional support if appropriate")
        
        # Escalation risk recommendations
        if escalation_risk == "high":
            recommendations.append("Document the interaction thoroughly")
            recommendations.append("Follow up within 24 hours")
        elif escalation_risk == "medium":
            recommendations.append("Monitor the conversation closely")
            recommendations.append("Be prepared to escalate if needed")
        
        return list(set(recommendations))  # Remove duplicates
    
    def _preprocess_text(self, text: str) -> str:
        """
        Clean and preprocess text for sentiment analysis
        
        Args:
            text: Raw text to preprocess
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove timestamps and speaker labels
        text = re.sub(r'\d{1,2}:\d{2}:\d{2}', '', text)
        text = re.sub(r'\[Speaker \d+\]', '', text)
        text = re.sub(r'Agent:', '', text)
        text = re.sub(r'Customer:', '', text)
        
        return text.strip()
    
    def analyze_conversation_segments(self, segments: List[Dict]) -> List[Dict[str, Any]]:
        """
        Analyze sentiment for individual conversation segments
        
        Args:
            segments: List of conversation segments with 'text' field
            
        Returns:
            List of sentiment analysis results for each segment
        """
        segment_analyses = []
        
        for segment in segments:
            if 'text' in segment:
                analysis = self.analyze_sentiment(segment['text'])
                segment_analyses.append({
                    "segment": segment,
                    "sentiment": analysis
                })
        
        return segment_analyses

# Global sentiment analyzer instance
@st.cache_resource
def get_sentiment_analyzer() -> SentimentAnalyzer:
    """Get a cached sentiment analyzer instance"""
    return SentimentAnalyzer()

def demo_sentiment_analysis():
    """Demo function for testing sentiment analysis"""
    analyzer = get_sentiment_analyzer()
    
    test_texts = [
        "I'm really frustrated with this insurance claim process. It's been weeks and nothing has been resolved!",
        "Thank you so much for your help today. You've been very understanding and professional.",
        "I need to update my policy information. Can you help me with that?"
    ]
    
    for text in test_texts:
        result = analyzer.analyze_sentiment(text)
        print(f"Text: {text}")
        print(f"Sentiment: {result['overall_sentiment']}")
        print(f"Escalation Risk: {result['escalation_risk']}")
        print(f"Recommendations: {result['recommendations']}")
        print("-" * 50)

if __name__ == "__main__":
    demo_sentiment_analysis()

