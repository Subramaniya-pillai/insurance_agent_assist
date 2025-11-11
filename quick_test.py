"""
Quick test of the AI modules without heavy dependencies
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_basic_functionality():
    print("Insurance Agent Assist AI - Quick Test")
    print("=" * 50)
    
    # Test sample transcript
    sample_text = """
    Customer: Hi, I'm calling about my accident claim. I was rear-ended yesterday 
    at Main Street and Oak Avenue around 3 PM. The other driver was at fault. 
    My 2020 Honda Civic has damage to the rear bumper. I have police report #789. 
    I'm frustrated because I haven't heard back in two weeks!
    
    Agent: I'm sorry to hear about your accident. Let me help you with your claim.
    """
    
    print("Sample Call Transcript:")
    print("-" * 30)
    print(sample_text.strip())
    print()
    
    # Test TextBlob sentiment analysis (lightweight)
    try:
        from textblob import TextBlob
        print("1. SENTIMENT ANALYSIS (TextBlob):")
        blob = TextBlob(sample_text)
        print(f"   Polarity: {blob.sentiment.polarity:.2f}")
        print(f"   Subjectivity: {blob.sentiment.subjectivity:.2f}")
        
        if blob.sentiment.polarity > 0.1:
            sentiment = "Positive"
        elif blob.sentiment.polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
        print(f"   Overall Sentiment: {sentiment}")
        print()
    except Exception as e:
        print(f"   Error: {e}")
        print()
    
    # Test claim extraction (regex-based)
    try:
        import re
        print("2. CLAIM INFORMATION EXTRACTION:")
        
        # Extract date
        date_match = re.search(r'(yesterday|today|\d{1,2}/\d{1,2}/\d{2,4})', sample_text.lower())
        incident_date = date_match.group(1) if date_match else "Not detected"
        print(f"   Incident Date: {incident_date}")
        
        # Extract time
        time_match = re.search(r'(\d{1,2}:\d{2}\s*(?:am|pm)|\d{1,2}\s*(?:am|pm))', sample_text.lower())
        incident_time = time_match.group(1) if time_match else "Not detected"
        print(f"   Incident Time: {incident_time}")
        
        # Extract location
        location_match = re.search(r'(main street.*oak avenue|at\s+([^.!?]{10,50}))', sample_text.lower())
        location = location_match.group(0) if location_match else "Not detected"
        print(f"   Location: {location}")
        
        # Extract vehicle
        vehicle_match = re.search(r'(\d{4})\s+(honda|toyota|ford|chevrolet|bmw)\s+(\w+)', sample_text.lower())
        if vehicle_match:
            vehicle = f"{vehicle_match.group(1)} {vehicle_match.group(2)} {vehicle_match.group(3)}"
            print(f"   Vehicle: {vehicle}")
        else:
            print(f"   Vehicle: Not detected")
        
        # Extract police report
        report_match = re.search(r'(police report|report)\s*#?(\d+)', sample_text.lower())
        police_report = report_match.group(2) if report_match else "Not detected"
        print(f"   Police Report: #{police_report}")
        
        print()
    except Exception as e:
        print(f"   Error: {e}")
        print()
    
    # Test escalation detection
    try:
        print("3. ESCALATION RISK DETECTION:")
        escalation_keywords = ['frustrated', 'angry', 'unacceptable', 'terrible', 'worst', 'manager']
        text_lower = sample_text.lower()
        
        risk_score = 0
        found_keywords = []
        for keyword in escalation_keywords:
            if keyword in text_lower:
                risk_score += 1
                found_keywords.append(keyword)
        
        if risk_score >= 2:
            risk_level = "HIGH"
        elif risk_score >= 1:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        print(f"   Risk Level: {risk_level}")
        print(f"   Found Keywords: {found_keywords}")
        print(f"   Risk Score: {risk_score}")
        print()
    except Exception as e:
        print(f"   Error: {e}")
        print()
    
    # Generate recommendations
    try:
        print("4. AGENT RECOMMENDATIONS:")
        if risk_score >= 2:
            print("   - IMMEDIATE ESCALATION REQUIRED")
            print("   - Use empathetic language")
            print("   - Acknowledge customer frustration")
            print("   - Provide immediate status update")
        elif risk_score >= 1:
            print("   - Monitor conversation closely")
            print("   - Be prepared to escalate")
            print("   - Focus on problem-solving")
        else:
            print("   - Continue with standard service")
            print("   - Maintain professional tone")
        
        print("   - Document the interaction")
        print("   - Follow up within 24 hours")
        print()
    except Exception as e:
        print(f"   Error: {e}")
        print()
    
    print("Test Complete!")
    print("\nThe full Streamlit app should be running at:")
    print("http://localhost:8501")
    print("\nIf not, run: streamlit run app.py")

if __name__ == "__main__":
    test_basic_functionality()






