# Insurance Customer Care AI-powered Agent Assist

An AI-powered assistant for insurance call center agents designed to reduce handle time, improve complaint resolution, and provide real-time insights from customer calls.

##  Project Status

This project is currently in **Demo Mode (Work in Progress)**. Several features rely on sample data for demonstration. Local AI models (Whisper, Transformers) run on CPU by default and may be slower on first run due to model downloads and warmup.

##  Features

### Core Functionalities

- ** Audio Transcription**: Converts speech to text using OpenAI Whisper (local processing)
- ** Intelligent Summarization**: Generates concise summaries using Hugging Face T5/BART models
- ** Sentiment Analysis**: Detects customer mood using TextBlob and DistilBERT
- ** Real-time Guidance**: Provides next best actions and conversation prompts
- ** Claim Flow Management**: Handles accident claims with automated form prefilling
- ** Analytics Dashboard**: Comprehensive reporting and performance metrics

### Key Benefits

- **Reduced Handle Time**: AI-powered insights help agents respond faster
- **Improved Resolution**: Context-aware guidance for better outcomes
- **Enhanced Customer Experience**: Sentiment analysis enables empathetic responses
- **Streamlined Claims**: Automated claim processing and repair shop assignment
- **Data-Driven Insights**: Real-time analytics for performance optimization

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Backend**: Python
- **Speech-to-Text**: OpenAI Whisper (local)
- **NLP/Summarization**: Hugging Face Transformers (T5/BART)
- **Sentiment Analysis**: TextBlob + DistilBERT
- **Database**: SQLite
- **Visualization**: Plotly

##  Installation

### Prerequisites

- Python 3.8 or higher
- 4GB+ RAM (for Whisper models)
- Audio file support (WAV, MP3, M4A, FLAC, OGG)

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Insurance-Agent-Assist
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download Whisper models** (first run will download automatically)
   ```bash
   python -c "import whisper; whisper.load_model('base')"
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

##  Deploying to Streamlit Cloud

You can deploy this app to Streamlit Cloud with a few small additions.

### Required files at repository root

- `app.py`
- `requirements.txt`
- `packages.txt` (to install system dependency `ffmpeg`)

Create `packages.txt` with the following content:

```bash
ffmpeg
```

### Steps

1. Push this repository to GitHub (public or private).
2. In Streamlit Cloud, create a new app and point it to this repo and `app.py` as the entrypoint.
3. Set any required secrets in the Streamlit Cloud UI (App → Settings → Secrets). Access them via `st.secrets[...]` in code.
4. First startup may take longer while models download and caches warm up.

### Notes and limitations on Cloud

- Whisper and Transformers models will download on first use; prefer smaller variants (e.g., Whisper `base`/`small`, T5 `small`) for faster startup on CPU-only environments.
- The bundled SQLite database `claims.db` is suitable for demos but is not persistent on ephemeral containers. For persistence, use a hosted database (e.g., Postgres on Neon/Supabase) and read credentials from `st.secrets`.
- If you upload large audio files, consider size limits and processing time on free tiers.

##  Usage

### Getting Started

1. **Launch the Application**
   - Open your browser to `http://localhost:8501`
   - The app will load with demo mode enabled

2. **Audio Processing**
   - Go to the " Audio Processing" tab
   - Click "Load Sample Audio" for demo data
   - Or upload your own audio file (WAV, MP3, etc.)
   - Click "Transcribe Audio" to process

3. **Transcript Analysis**
   - Navigate to " Transcript Analysis" tab
   - Generate summary, sentiment analysis, and guidance
   - Review key insights and recommendations

4. **Agent Guidance**
   - Check " Agent Guidance" tab for real-time suggestions
   - Follow recommended actions and conversation prompts
   - Monitor escalation risk levels

5. **Claim Management**
   - Use " Claim Management" tab for accident claims
   - Extract claim information from transcripts
   - Create claims and assign repair shops

6. **Analytics Dashboard**
   - View " Analytics Dashboard" for performance metrics
   - Monitor call types, sentiment trends, and KPIs

### Demo Mode

The application includes comprehensive demo data:
- Sample call transcripts with different scenarios
- Pre-configured sentiment analysis results
- Mock guidance recommendations
- Sample claim data and repair shop assignments

##  Project Structure

```
Insurance-Agent-Assist/
├── app.py                          # Main Streamlit application
├── requirements.txt                 # Python dependencies
├── README.md                       # This file
├── modules/                        # Core AI modules
│   ├── audio_to_text.py           # Whisper transcription
│   ├── summarizer.py              # Text summarization
│   ├── sentiment.py               # Sentiment analysis
│   ├── guidance.py                # Agent guidance system
│   ├── claim_flow.py              # Claim processing
│   └── data/                      # Sample data
│       └── sample_scenarios.json  # Test scenarios
└── assets/                        # Static assets
```

##  Configuration

### Model Settings

- **Whisper Model Size**: Choose from tiny, base, small, medium (sidebar)
- **Summarization Model**: Select T5 or BART variants
- **Demo Mode**: Toggle for testing with sample data

### Database

- SQLite database (`claims.db`) created automatically
- Stores claims, repair partners, and processing history
- No additional setup required

##  Sample Scenarios

The application includes several test scenarios:

1. **Accident Claim - Frustrated Customer**: High escalation risk
2. **New Policy Inquiry**: Positive sentiment, low risk
3. **Billing Complaint**: Medium escalation risk
4. **Policy Update**: Standard service request
5. **Emergency Claim**: High urgency, immediate attention needed

##  Key Metrics

- **Average Handle Time**: 4:32 minutes
- **Customer Satisfaction**: 4.2/5 stars
- **First Call Resolution**: 78%
- **Escalation Rate**: 12%
- **Claims Processed Daily**: 23

##  API Reference

### Core Modules

#### AudioTranscriber
```python
transcriber = get_transcriber(model_size="base")
result = transcriber.transcribe_audio_file("audio.wav")
```

#### CallSummarizer
```python
summarizer = get_summarizer(model_name="facebook/bart-large-cnn")
result = summarizer.summarize_text(transcript)
```

#### SentimentAnalyzer
```python
analyzer = get_sentiment_analyzer()
result = analyzer.analyze_sentiment(text)
```

#### AgentGuidanceSystem
```python
guidance = get_guidance_system()
result = guidance.generate_guidance(summary, sentiment, call_type)
```

#### ClaimFlowManager
```python
claim_manager = get_claim_flow_manager()
claim_info = claim_manager.extract_claim_info_from_transcript(transcript)
```

##  Troubleshooting

### Common Issues

1. **Whisper Model Download Fails**
   - Check internet connection
   - Ensure sufficient disk space (1-3GB per model)
   - Try smaller model size (tiny/base)

2. **Memory Issues**
   - Use smaller Whisper models
   - Reduce batch sizes in processing
   - Close other applications

3. **Audio Format Issues**
   - Ensure supported formats: WAV, MP3, M4A, FLAC, OGG
   - Check file size limits (< 100MB recommended)

4. **Model Loading Errors**
   - Restart the application
   - Clear Streamlit cache: `streamlit cache clear`
   - Reinstall transformers: `pip install --upgrade transformers`

## 🔮 Future Enhancements

- **Multi-language Support**: Expand beyond English
- **Real-time Processing**: Live audio streaming
- **Advanced Analytics**: Machine learning insights
- **Integration APIs**: Connect to existing systems
- **Mobile Support**: Responsive design improvements
- **Voice Synthesis**: Text-to-speech responses

##  License

This project is licensed under the MIT License - see the LICENSE file for details.

##  Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

##  Support

For questions or issues:
- Create an issue in the repository
- Check the troubleshooting section
- Review the sample scenarios for guidance

---

**Built with  for insurance professionals**
