"""
Insurance Customer Care AI-powered Agent Assist
Main Streamlit Application
"""

import streamlit as st
import os
import json
import tempfile
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Any
import pandas as pd

# Import our custom modules
from modules.audio_to_text import get_transcriber
from modules.summarizer import get_summarizer
from modules.sentiment import get_sentiment_analyzer
from modules.guidance import get_guidance_system
from modules.claim_flow import get_claim_flow_manager, ClaimData

# Page configuration
st.set_page_config(
    page_title="Insurance Agent Assist AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .sentiment-positive {
        color: #28a745;
        font-weight: bold;
    }
    .sentiment-negative {
        color: #dc3545;
        font-weight: bold;
    }
    .sentiment-neutral {
        color: #ffc107;
        font-weight: bold;
    }
    .escalation-high {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.5rem;
        border-radius: 0.25rem;
        border: 1px solid #f5c6cb;
    }
    .escalation-medium {
        background-color: #fff3cd;
        color: #856404;
        padding: 0.5rem;
        border-radius: 0.25rem;
        border: 1px solid #ffeaa7;
    }
    .escalation-low {
        background-color: #d4edda;
        color: #155724;
        padding: 0.5rem;
        border-radius: 0.25rem;
        border: 1px solid #c3e6cb;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'transcription_result' not in st.session_state:
    st.session_state.transcription_result = None
if 'summary_result' not in st.session_state:
    st.session_state.summary_result = None
if 'sentiment_result' not in st.session_state:
    st.session_state.sentiment_result = None
if 'guidance_result' not in st.session_state:
    st.session_state.guidance_result = None
if 'claim_info' not in st.session_state:
    st.session_state.claim_info = None

def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header"> Insurance Agent Assist AI</h1>', unsafe_allow_html=True)
    st.markdown("### AI-powered assistant for insurance call center agents")
    
    # Sidebar
    with st.sidebar:
        st.header(" Control Panel")
        
        # Model selection
        st.subheader("Model Settings")
        whisper_model = st.selectbox(
            "Whisper Model Size",
            ["tiny", "base", "small", "medium"],
            index=1,
            help="Larger models are more accurate but slower"
        )
        
        summarizer_model = st.selectbox(
            "Summarization Model",
            ["facebook/bart-large-cnn", "t5-small", "facebook/bart-base-cnn"],
            help="Model for text summarization"
        )
        
        # Demo mode toggle
        demo_mode = st.checkbox("Demo Mode", value=True, help="Use sample data for demonstration")
        
        # Clear all data button
        if st.button(" Clear All Data"):
            for key in ['transcription_result', 'summary_result', 'sentiment_result', 'guidance_result', 'claim_info']:
                st.session_state[key] = None
            st.rerun()
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎤 Audio Processing", 
        "📝 Transcript Analysis", 
        "🎯 Agent Guidance", 
        "📋 Claim Management", 
        "📊 Analytics Dashboard"
    ])
    
    with tab1:
        audio_processing_tab(whisper_model, demo_mode)
    
    with tab2:
        transcript_analysis_tab(summarizer_model, demo_mode)
    
    with tab3:
        agent_guidance_tab(demo_mode)
    
    with tab4:
        claim_management_tab(demo_mode)
    
    with tab5:
        analytics_dashboard_tab()

def audio_processing_tab(whisper_model: str, demo_mode: bool):
    """Audio processing and transcription tab"""
    st.header("🎤 Audio Processing & Transcription")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Upload Audio File")
        
        if demo_mode:
            st.info("Demo Mode: Using sample call data")
            if st.button("📁 Load Sample Audio"):
                load_sample_audio()
        else:
            uploaded_file = st.file_uploader(
                "Choose an audio file",
                type=['wav', 'mp3', 'm4a', 'flac', 'ogg'],
                help="Supported formats: WAV, MP3, M4A, FLAC, OGG"
            )
            
            if uploaded_file is not None:
                st.audio(uploaded_file, format='audio/wav')
                
                if st.button("🔄 Transcribe Audio"):
                    with st.spinner("Transcribing audio..."):
                        transcriber = get_transcriber(model_size=whisper_model)
                        result = transcriber.transcribe_uploaded_file(uploaded_file)
                        st.session_state.transcription_result = result
                        st.success("Transcription completed!")
    
    with col2:
        st.subheader("Transcription Results")
        
        if st.session_state.transcription_result:
            result = st.session_state.transcription_result
            
            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                # Display transcription metrics
                col2_1, col2_2, col2_3 = st.columns(3)
                
                with col2_1:
                    st.metric("Duration", f"{result['duration']:.1f}s")
                
                with col2_2:
                    st.metric("Language", result['language'])
                
                with col2_3:
                    st.metric("Confidence", f"{result['confidence']:.2f}")
                
                # Display full transcript
                st.subheader("Full Transcript")
                st.text_area("Transcript", result['full_text'], height=200)
                
                # Display segments
                if result['segments']:
                    st.subheader("Transcript Segments")
                    for i, segment in enumerate(result['segments'][:5]):  # Show first 5 segments
                        st.write(f"**Segment {i+1}** ({segment['start']:.1f}s - {segment['end']:.1f}s):")
                        st.write(segment['text'])
                        st.write("---")
        else:
            st.info("No transcription available. Upload an audio file or use demo mode.")

def transcript_analysis_tab(summarizer_model: str, demo_mode: bool):
    """Transcript analysis tab"""
    st.header("📝 Transcript Analysis")
    
    if not st.session_state.transcription_result:
        st.warning("Please process an audio file first in the Audio Processing tab.")
        return
    
    transcript_text = st.session_state.transcription_result.get('full_text', '')
    
    if not transcript_text:
        st.error("No transcript text available for analysis.")
        return
    
    # Analysis buttons
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📄 Generate Summary"):
            with st.spinner("Generating summary..."):
                summarizer = get_summarizer(model_name=summarizer_model)
                result = summarizer.summarize_text(transcript_text)
                st.session_state.summary_result = result
                st.success("Summary generated!")
    
    with col2:
        if st.button("😊 Analyze Sentiment"):
            with st.spinner("Analyzing sentiment..."):
                analyzer = get_sentiment_analyzer()
                result = analyzer.analyze_sentiment(transcript_text)
                st.session_state.sentiment_result = result
                st.success("Sentiment analysis completed!")
    
    with col3:
        if st.button("🎯 Generate Guidance"):
            if st.session_state.summary_result and st.session_state.sentiment_result:
                with st.spinner("Generating guidance..."):
                    guidance_system = get_guidance_system()
                    result = guidance_system.generate_guidance(
                        st.session_state.summary_result.get('summary', ''),
                        st.session_state.sentiment_result,
                        st.session_state.summary_result.get('call_type', 'general_inquiry')
                    )
                    st.session_state.guidance_result = result
                    st.success("Guidance generated!")
            else:
                st.warning("Please generate summary and sentiment analysis first.")
    
    # Display results
    if st.session_state.summary_result:
        display_summary_results()
    
    if st.session_state.sentiment_result:
        display_sentiment_results()
    
    if st.session_state.guidance_result:
        display_guidance_results()

def agent_guidance_tab(demo_mode: bool):
    """Agent guidance and recommendations tab"""
    st.header("🎯 Agent Guidance & Recommendations")
    
    if not all([st.session_state.summary_result, st.session_state.sentiment_result, st.session_state.guidance_result]):
        st.warning("Please complete transcript analysis first to get guidance recommendations.")
        return
    
    guidance = st.session_state.guidance_result
    
    # Primary guidance
    st.subheader("🎯 Primary Guidance")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown(f"**Action:** {guidance['primary_guidance']['action']}")
        st.markdown(f"**Priority:** {guidance['primary_guidance']['priority'].title()}")
        st.markdown(f"**Reasoning:** {guidance['primary_guidance']['reasoning']}")
    
    with col2:
        urgency_score = guidance['urgency_score']
        urgency_color = "red" if urgency_score >= 4 else "orange" if urgency_score >= 3 else "green"
        st.metric("Urgency Score", f"{urgency_score}/5", delta=None)
    
    # Action steps
    st.subheader("📋 Action Steps")
    for i, step in enumerate(guidance['primary_guidance']['steps'], 1):
        st.markdown(f"{i}. {step}")
    
    # Escalation guidance
    if guidance['escalation_guidance']:
        st.subheader("⚠️ Escalation Guidance")
        escalation = guidance['escalation_guidance']
        
        if escalation['escalate']:
            st.markdown('<div class="escalation-high">', unsafe_allow_html=True)
            st.error(f"**IMMEDIATE ESCALATION REQUIRED**")
            st.write(f"**Reason:** {escalation['reason']}")
            st.write(f"**Recommended Action:** {escalation['recommended_action']}")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="escalation-medium">', unsafe_allow_html=True)
            st.warning(f"**MONITOR CLOSELY**")
            st.write(f"**Reason:** {escalation['reason']}")
            st.write(f"**Recommended Action:** {escalation['recommended_action']}")
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Conversation prompts
    if guidance['conversation_prompts']:
        st.subheader("💬 Suggested Conversation Prompts")
        for prompt in guidance['conversation_prompts']:
            st.markdown(f"• {prompt}")
    
    # Product recommendations
    if guidance['product_recommendations']:
        st.subheader(" Product Recommendations")
        for rec in guidance['product_recommendations']:
            with st.expander(f"💡 {rec['product']}"):
                st.write(f"**Reason:** {rec['reason']}")
                st.write("**Suggestions:**")
                for suggestion in rec['suggestions']:
                    st.write(f"• {suggestion}")

def claim_management_tab(demo_mode: bool):
    """Claim management and processing tab"""
    st.header("📋 Claim Management")
    
    claim_manager = get_claim_flow_manager()
    
    # Check if this is a claim-related call
    if st.session_state.transcription_result:
        transcript = st.session_state.transcription_result.get('full_text', '')
        
        # Extract claim information
        if st.button("🔍 Extract Claim Information"):
            with st.spinner("Extracting claim information..."):
                claim_info = claim_manager.extract_claim_info_from_transcript(transcript)
                st.session_state.claim_info = claim_info
                st.success("Claim information extracted!")
        
        if st.session_state.claim_info:
            display_claim_information()
            
            # Create claim button
            if st.button("📝 Create New Claim"):
                create_new_claim(claim_manager)
    else:
        st.warning("Please process an audio file first to extract claim information.")

def analytics_dashboard_tab():
    """Analytics and reporting dashboard"""
    st.header("📊 Analytics Dashboard")
    
    # Sample analytics data
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Calls Today", "47", "12%")
    
    with col2:
        st.metric("Average Handle Time", "4:32", "-0:15")
    
    with col3:
        st.metric("Customer Satisfaction", "4.2/5", "0.3")
    
    with col4:
        st.metric("Claims Processed", "23", "8%")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Call Types Distribution")
        call_types = ['Claim Inquiry', 'New Policy', 'Complaint', 'Policy Update', 'General']
        values = [35, 20, 15, 10, 20]
        
        fig = px.pie(values=values, names=call_types, title="Call Types")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Sentiment Trends")
        dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
        positive = [20 + i*0.1 + (i%7)*2 for i in range(30)]
        negative = [10 + i*0.05 + (i%5)*1.5 for i in range(30)]
        neutral = [15 + i*0.08 + (i%3)*1.2 for i in range(30)]
        
        df = pd.DataFrame({
            'Date': dates,
            'Positive': positive,
            'Negative': negative,
            'Neutral': neutral
        })
        
        fig = px.line(df, x='Date', y=['Positive', 'Negative', 'Neutral'], 
                     title="Sentiment Trends Over Time")
        st.plotly_chart(fig, use_container_width=True)
    
    # Performance metrics
    st.subheader("Performance Metrics")
    
    metrics_data = {
        'Metric': ['First Call Resolution', 'Average Resolution Time', 'Escalation Rate', 'Customer Satisfaction'],
        'Current': ['78%', '2.3 days', '12%', '4.2/5'],
        'Target': ['85%', '2.0 days', '10%', '4.5/5'],
        'Status': ['Below Target', 'Below Target', 'Above Target', 'Below Target']
    }
    
    df_metrics = pd.DataFrame(metrics_data)
    st.dataframe(df_metrics, use_container_width=True)

def display_summary_results():
    """Display summary analysis results"""
    st.subheader("📄 Summary Analysis")
    
    summary = st.session_state.summary_result
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.write("**Summary:**")
        st.write(summary['summary'])
        
        if summary['key_points']:
            st.write("**Key Points:**")
            for point in summary['key_points']:
                st.write(f"• {point}")
    
    with col2:
        st.metric("Call Type", summary['call_type'].replace('_', ' ').title())
        st.metric("Original Length", f"{summary['original_length']} chars")
        st.metric("Summary Length", f"{summary['summary_length']} chars")

def display_sentiment_results():
    """Display sentiment analysis results"""
    st.subheader("😊 Sentiment Analysis")
    
    sentiment = st.session_state.sentiment_result
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Overall sentiment
        overall_sentiment = sentiment['overall_sentiment']
        sentiment_class = f"sentiment-{overall_sentiment}"
        st.markdown(f"**Overall Sentiment:** <span class='{sentiment_class}'>{overall_sentiment.title()}</span>", 
                   unsafe_allow_html=True)
        
        # Escalation risk
        escalation_risk = sentiment['escalation_risk']
        escalation_class = f"escalation-{escalation_risk}"
        st.markdown(f"**Escalation Risk:** <span class='{escalation_class}'>{escalation_risk.title()}</span>", 
                   unsafe_allow_html=True)
        
        # Emotions
        if sentiment['emotions']:
            st.write("**Detected Emotions:**")
            for emotion in sentiment['emotions'][:3]:
                st.write(f"• {emotion['emotion'].title()} ({emotion['confidence']:.2f})")
    
    with col2:
        st.metric("Confidence", f"{sentiment['confidence']:.2f}")
        st.metric("Polarity", f"{sentiment['polarity']:.2f}")
        st.metric("Subjectivity", f"{sentiment['subjectivity']:.2f}")
    
    # Recommendations
    if sentiment['recommendations']:
        st.write("**Recommendations:**")
        for rec in sentiment['recommendations']:
            st.write(f"• {rec}")

def display_guidance_results():
    """Display guidance results"""
    st.subheader("🎯 Agent Guidance")
    
    guidance = st.session_state.guidance_result
    
    # Display context
    st.write("**Call Context:**")
    context = guidance['context']
    st.write(f"• Customer State: {context['customer_state']}")
    st.write(f"• Key Issues: {', '.join(context['key_issues']) if context['key_issues'] else 'None detected'}")

def display_claim_information():
    """Display extracted claim information"""
    st.subheader("📋 Extracted Claim Information")
    
    claim_info = st.session_state.claim_info
    
    if "error" in claim_info:
        st.error(f"Error extracting claim info: {claim_info['error']}")
        return
    
    # Display extracted fields
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Incident Details:**")
        if claim_info.get('incident_date'):
            st.write(f"• Date: {claim_info['incident_date']}")
        if claim_info.get('incident_time'):
            st.write(f"• Time: {claim_info['incident_time']}")
        if claim_info.get('location'):
            st.write(f"• Location: {claim_info['location']}")
        if claim_info.get('description'):
            st.write(f"• Description: {claim_info['description']}")
    
    with col2:
        st.write("**Vehicle Information:**")
        vehicle_info = claim_info.get('vehicle_info', {})
        for key, value in vehicle_info.items():
            st.write(f"• {key.title()}: {value}")
        
        if claim_info.get('damage_description'):
            st.write(f"• Damage: {claim_info['damage_description']}")
    
    # Confidence scores
    if claim_info.get('confidence_scores'):
        st.write("**Extraction Confidence:**")
        for field, score in claim_info['confidence_scores'].items():
            st.write(f"• {field.replace('_', ' ').title()}: {score:.2f}")

def create_new_claim(claim_manager):
    """Create a new claim from extracted information"""
    claim_info = st.session_state.claim_info
    
    # Generate claim ID
    claim_id = f"CLM{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    # Create claim data object
    claim_data = ClaimData(
        claim_id=claim_id,
        customer_id="CUST123",  # Would be from user input in real app
        incident_date=claim_info.get('incident_date', ''),
        incident_time=claim_info.get('incident_time', ''),
        location=claim_info.get('location', ''),
        description=claim_info.get('description', ''),
        vehicle_info=claim_info.get('vehicle_info', {}),
        damage_description=claim_info.get('damage_description', ''),
        other_party_info=claim_info.get('other_party_info', {}),
        witnesses=claim_info.get('witnesses', []),
        police_report=claim_info.get('police_report', ''),
        photos=[],
        status="created",
        assigned_repair_shop=None,
        estimated_cost=None,
        created_date=datetime.now().isoformat()
    )
    
    # Create claim
    result = claim_manager.create_claim(claim_data)
    
    if result['success']:
        st.success(f"Claim {claim_id} created successfully!")
        
        # Assign repair shop
        assignment = claim_manager.assign_repair_shop(claim_id, "collision")
        if assignment['success']:
            st.info(f"Assigned to repair shop: {assignment['assigned_shop']['name']}")
        
        # Show next steps
        next_steps = claim_manager.generate_next_steps(claim_id)
        st.write("**Next Steps:**")
        for i, step in enumerate(next_steps, 1):
            st.write(f"{i}. {step}")
    else:
        st.error(f"Error creating claim: {result['error']}")

def load_sample_audio():
    """Load sample audio data for demo"""
    sample_transcript = """
    Customer: Hi, I need to file a claim for an accident that happened yesterday around 3 PM. 
    I was rear-ended at the intersection of Main Street and Oak Avenue. The other driver 
    was clearly at fault and admitted it. My 2020 Honda Civic was damaged in the rear bumper 
    and trunk area. I have the police report number 789 and photos of the damage. 
    Can you help me get this started?
    
    Agent: I'm sorry to hear about your accident. I can definitely help you file this claim. 
    Let me get some basic information from you first. Can you provide your policy number 
    and the police report number again?
    
    Customer: My policy number is ABC123456 and the police report is number 789. 
    I'm really concerned about getting this resolved quickly because I need my car for work.
    
    Agent: I understand your concern. Let me create this claim for you right away. 
    I'll make sure we get your vehicle inspected and repaired as quickly as possible.
    """
    
    # Create mock transcription result
    st.session_state.transcription_result = {
        "full_text": sample_transcript,
        "segments": [
            {"start": 0, "end": 15, "text": "Customer: Hi, I need to file a claim for an accident that happened yesterday around 3 PM.", "confidence": 0.95},
            {"start": 15, "end": 25, "text": "I was rear-ended at the intersection of Main Street and Oak Avenue.", "confidence": 0.92},
            {"start": 25, "end": 35, "text": "The other driver was clearly at fault and admitted it.", "confidence": 0.88}
        ],
        "language": "en",
        "duration": 45.2,
        "confidence": 0.92
    }
    
    st.success("Sample audio data loaded!")

if __name__ == "__main__":
    main()
