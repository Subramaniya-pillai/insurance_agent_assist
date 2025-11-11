"""
Quick Demo Script for Insurance Agent Assist AI
Demonstrates core functionality without Streamlit interface
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.summarizer import get_summarizer
from modules.sentiment import get_sentiment_analyzer
from modules.guidance import get_guidance_system
from modules.claim_flow import get_claim_flow_manager

def main():
    print("Insurance Agent Assist AI - Quick Demo")
    print("=" * 50)
    
    # Sample transcript from a frustrated customer
    sample_transcript = """
    Customer: Hi, I'm calling about my accident claim that I filed two weeks ago. 
    I haven't heard anything back and I'm getting really frustrated. I was rear-ended 
    at the intersection of Main Street and Oak Avenue last Tuesday around 3 PM. 
    The other driver was clearly at fault and admitted it. My 2020 Honda Civic has 
    significant damage to the rear bumper and trunk area. I have the police report 
    number 789 and photos of the damage. This is unacceptable service!
    
    Agent: I'm sorry to hear about your frustration. Let me look into your claim 
    immediately. Can you provide your policy number?
    
    Customer: It's ABC123456. I need this resolved quickly because I need my car for work.
    
    Agent: I understand your concern. Let me access your claim file right now and get you an update.
    """
    
    print("Sample Call Transcript:")
    print("-" * 30)
    print(sample_transcript[:200] + "...")
    print()
    
    # 1. Text Summarization
    print("AI Analysis Results:")
    print("=" * 50)
    
    print("1. GENERATING SUMMARY...")
    try:
        summarizer = get_summarizer()
        summary_result = summarizer.summarize_text(sample_transcript)
        
        print(f"   Summary: {summary_result['summary']}")
        print(f"   Call Type: {summary_result['call_type']}")
        print(f"   Key Points: {summary_result['key_points']}")
        print()
    except Exception as e:
        print(f"   Error in summarization: {e}")
        print()
    
    # 2. Sentiment Analysis
    print("2. ANALYZING SENTIMENT...")
    try:
        sentiment_analyzer = get_sentiment_analyzer()
        sentiment_result = sentiment_analyzer.analyze_sentiment(sample_transcript)
        
        print(f"   Overall Sentiment: {sentiment_result['overall_sentiment']}")
        print(f"   Escalation Risk: {sentiment_result['escalation_risk']}")
        print(f"   Confidence: {sentiment_result['confidence']:.2f}")
        print(f"   Emotions: {[e['emotion'] for e in sentiment_result['emotions'][:2]]}")
        print()
    except Exception as e:
        print(f"   Error in sentiment analysis: {e}")
        print()
    
    # 3. Agent Guidance
    print("3. GENERATING GUIDANCE...")
    try:
        guidance_system = get_guidance_system()
        guidance_result = guidance_system.generate_guidance(
            summary_result.get('summary', ''),
            sentiment_result,
            summary_result.get('call_type', 'general_inquiry')
        )
        
        print(f"   Primary Action: {guidance_result['primary_guidance']['action']}")
        print(f"   Priority: {guidance_result['primary_guidance']['priority']}")
        print(f"   Urgency Score: {guidance_result['urgency_score']}/5")
        print(f"   Action Steps:")
        for i, step in enumerate(guidance_result['primary_guidance']['steps'][:3], 1):
            print(f"     {i}. {step}")
        print()
        
        if guidance_result['escalation_guidance']:
            escalation = guidance_result['escalation_guidance']
            print(f"   ESCALATION ALERT:")
            print(f"      Reason: {escalation['reason']}")
            print(f"      Action: {escalation['recommended_action']}")
            print()
        
        if guidance_result['conversation_prompts']:
            print(f"   Conversation Prompts:")
            for prompt in guidance_result['conversation_prompts'][:2]:
                print(f"      - {prompt}")
            print()
    except Exception as e:
        print(f"   Error in guidance generation: {e}")
        print()
    
    # 4. Claim Information Extraction
    print("4. EXTRACTING CLAIM INFORMATION...")
    try:
        claim_manager = get_claim_flow_manager()
        claim_info = claim_manager.extract_claim_info_from_transcript(sample_transcript)
        
        print(f"   Incident Date: {claim_info.get('incident_date', 'Not detected')}")
        print(f"   Incident Time: {claim_info.get('incident_time', 'Not detected')}")
        print(f"   Location: {claim_info.get('location', 'Not detected')}")
        print(f"   Vehicle Info: {claim_info.get('vehicle_info', {})}")
        print(f"   Damage Description: {claim_info.get('damage_description', 'Not detected')}")
        print(f"   Police Report: {claim_info.get('police_report', 'Not detected')}")
        print()
    except Exception as e:
        print(f"   Error in claim extraction: {e}")
        print()
    
    print("Demo Complete!")
    print("\nTo see the full interactive interface, run:")
    print("   streamlit run app.py")
    print("\nThen open your browser to: http://localhost:8501")

if __name__ == "__main__":
    main()
