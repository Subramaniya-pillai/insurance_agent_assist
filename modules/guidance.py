"""
Guidance System Module
Provides real-time suggestions and next best actions for insurance agents
"""

import streamlit as st
from typing import Dict, List, Any, Optional, Tuple
import re
import logging
from datetime import datetime, timedelta

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AgentGuidanceSystem:
    """Provides contextual guidance and next best actions for insurance agents"""
    
    def __init__(self):
        """Initialize the guidance system"""
        self.call_context = {}
        self.guidance_rules = self._initialize_guidance_rules()
        self.escalation_keywords = self._initialize_escalation_keywords()
        self.product_keywords = self._initialize_product_keywords()
    
    def _initialize_guidance_rules(self) -> Dict[str, List[Dict]]:
        """Initialize guidance rules for different scenarios"""
        return {
            "claim_inquiry": [
                {
                    "condition": "new_claim",
                    "action": "Collect claim details",
                    "steps": [
                        "Verify customer identity and policy",
                        "Gather incident details (date, time, location)",
                        "Collect witness information",
                        "Document damage description",
                        "Schedule inspection if needed"
                    ],
                    "priority": "high"
                },
                {
                    "condition": "existing_claim",
                    "action": "Provide claim status update",
                    "steps": [
                        "Access claim file",
                        "Review current status",
                        "Provide timeline updates",
                        "Address any concerns"
                    ],
                    "priority": "medium"
                }
            ],
            "complaint": [
                {
                    "condition": "service_issue",
                    "action": "Resolve service complaint",
                    "steps": [
                        "Listen actively and empathize",
                        "Document complaint details",
                        "Offer immediate resolution",
                        "Follow up within 24 hours"
                    ],
                    "priority": "high"
                },
                {
                    "condition": "billing_issue",
                    "action": "Address billing concerns",
                    "steps": [
                        "Review billing history",
                        "Explain charges clearly",
                        "Offer payment options",
                        "Adjust if appropriate"
                    ],
                    "priority": "high"
                }
            ],
            "new_policy": [
                {
                    "condition": "quote_request",
                    "action": "Provide insurance quote",
                    "steps": [
                        "Collect customer information",
                        "Assess risk factors",
                        "Calculate premium",
                        "Explain coverage options"
                    ],
                    "priority": "medium"
                }
            ],
            "policy_update": [
                {
                    "condition": "address_change",
                    "action": "Update policy information",
                    "steps": [
                        "Verify new address",
                        "Check coverage requirements",
                        "Update policy",
                        "Send confirmation"
                    ],
                    "priority": "medium"
                }
            ]
        }
    
    def _initialize_escalation_keywords(self) -> List[str]:
        """Initialize keywords that indicate escalation is needed"""
        return [
            "manager", "supervisor", "escalate", "complaint", "formal complaint",
            "legal action", "sue", "lawsuit", "attorney", "lawyer", "unacceptable",
            "terrible service", "worst experience", "cancel policy", "switch companies"
        ]
    
    def _initialize_product_keywords(self) -> Dict[str, List[str]]:
        """Initialize keywords for different insurance products"""
        return {
            "auto": ["car", "vehicle", "automobile", "driving", "accident", "collision"],
            "home": ["house", "home", "property", "fire", "theft", "liability"],
            "life": ["life insurance", "death benefit", "beneficiary", "premium"],
            "health": ["health insurance", "medical", "doctor", "hospital", "prescription"]
        }
    
    def generate_guidance(self, 
                         call_summary: str, 
                         sentiment_result: Dict[str, Any], 
                         call_type: str,
                         conversation_history: List[str] = None) -> Dict[str, Any]:
        """
        Generate contextual guidance based on call analysis
        
        Args:
            call_summary: Summary of the call
            sentiment_result: Sentiment analysis results
            call_type: Type of call (claim_inquiry, complaint, etc.)
            conversation_history: Previous conversation turns
            
        Returns:
            Dictionary containing guidance recommendations
        """
        try:
            # Analyze current context
            context = self._analyze_call_context(call_summary, sentiment_result, call_type)
            
            # Generate primary guidance
            primary_guidance = self._get_primary_guidance(context, call_type)
            
            # Generate escalation guidance if needed
            escalation_guidance = self._check_escalation_need(call_summary, sentiment_result)
            
            # Generate product recommendations
            product_recommendations = self._get_product_recommendations(call_summary, call_type)
            
            # Generate conversation prompts
            conversation_prompts = self._get_conversation_prompts(sentiment_result, context)
            
            # Calculate urgency score
            urgency_score = self._calculate_urgency_score(sentiment_result, context)
            
            return {
                "primary_guidance": primary_guidance,
                "escalation_guidance": escalation_guidance,
                "product_recommendations": product_recommendations,
                "conversation_prompts": conversation_prompts,
                "urgency_score": urgency_score,
                "context": context,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error generating guidance: {str(e)}")
            return {
                "primary_guidance": {"action": "Continue conversation", "steps": []},
                "escalation_guidance": None,
                "product_recommendations": [],
                "conversation_prompts": [],
                "urgency_score": 1,
                "context": {},
                "error": str(e)
            }
    
    def _analyze_call_context(self, call_summary: str, sentiment_result: Dict, call_type: str) -> Dict[str, Any]:
        """Analyze the current call context"""
        context = {
            "call_type": call_type,
            "sentiment": sentiment_result.get("overall_sentiment", "neutral"),
            "escalation_risk": sentiment_result.get("escalation_risk", "low"),
            "emotions": [emotion["emotion"] for emotion in sentiment_result.get("emotions", [])],
            "key_issues": [],
            "customer_state": "unknown"
        }
        
        # Extract key issues from summary
        summary_lower = call_summary.lower()
        if "claim" in summary_lower:
            context["key_issues"].append("claim_related")
        if "accident" in summary_lower:
            context["key_issues"].append("accident")
        if "damage" in summary_lower:
            context["key_issues"].append("damage_assessment")
        if "policy" in summary_lower:
            context["key_issues"].append("policy_inquiry")
        if "payment" in summary_lower or "premium" in summary_lower:
            context["key_issues"].append("billing")
        
        # Determine customer state
        if sentiment_result.get("escalation_risk") == "high":
            context["customer_state"] = "distressed"
        elif sentiment_result.get("overall_sentiment") == "negative":
            context["customer_state"] = "concerned"
        elif sentiment_result.get("overall_sentiment") == "positive":
            context["customer_state"] = "satisfied"
        else:
            context["customer_state"] = "neutral"
        
        return context
    
    def _get_primary_guidance(self, context: Dict, call_type: str) -> Dict[str, Any]:
        """Get primary guidance based on context and call type"""
        guidance_rules = self.guidance_rules.get(call_type, [])
        
        # Find the most appropriate guidance rule
        best_guidance = None
        for rule in guidance_rules:
            if self._matches_condition(rule["condition"], context):
                best_guidance = rule
                break
        
        # Default guidance if no specific rule matches
        if not best_guidance:
            best_guidance = {
                "condition": "general",
                "action": "Provide excellent customer service",
                "steps": [
                    "Listen actively to customer concerns",
                    "Provide accurate information",
                    "Document the interaction",
                    "Follow up as needed"
                ],
                "priority": "medium"
            }
        
        return {
            "action": best_guidance["action"],
            "steps": best_guidance["steps"],
            "priority": best_guidance["priority"],
            "reasoning": f"Based on {call_type} call with {context['customer_state']} customer"
        }
    
    def _matches_condition(self, condition: str, context: Dict) -> bool:
        """Check if a condition matches the current context"""
        if condition == "new_claim":
            return "claim_related" in context["key_issues"] and "accident" in context["key_issues"]
        elif condition == "existing_claim":
            return "claim_related" in context["key_issues"] and "accident" not in context["key_issues"]
        elif condition == "service_issue":
            return context["escalation_risk"] in ["medium", "high"]
        elif condition == "billing_issue":
            return "billing" in context["key_issues"]
        elif condition == "quote_request":
            return "policy_inquiry" in context["key_issues"]
        elif condition == "address_change":
            return "policy_inquiry" in context["key_issues"]
        
        return True  # Default match
    
    def _check_escalation_need(self, call_summary: str, sentiment_result: Dict) -> Optional[Dict[str, Any]]:
        """Check if escalation is needed"""
        escalation_risk = sentiment_result.get("escalation_risk", "low")
        
        if escalation_risk == "high":
            return {
                "escalate": True,
                "reason": "High escalation risk detected",
                "urgency": "immediate",
                "recommended_action": "Transfer to supervisor immediately",
                "key_phrases": ["escalation", "manager", "complaint"]
            }
        elif escalation_risk == "medium":
            return {
                "escalate": False,
                "reason": "Medium escalation risk - monitor closely",
                "urgency": "moderate",
                "recommended_action": "Be prepared to escalate if situation worsens",
                "key_phrases": ["concern", "issue", "problem"]
            }
        
        return None
    
    def _get_product_recommendations(self, call_summary: str, call_type: str) -> List[Dict[str, Any]]:
        """Get product recommendations based on call content"""
        recommendations = []
        summary_lower = call_summary.lower()
        
        # Auto insurance recommendations
        if any(keyword in summary_lower for keyword in self.product_keywords["auto"]):
            recommendations.append({
                "product": "Auto Insurance",
                "reason": "Customer mentioned vehicle-related concerns",
                "suggestions": [
                    "Review current auto coverage",
                    "Suggest comprehensive coverage if applicable",
                    "Discuss deductible options"
                ]
            })
        
        # Home insurance recommendations
        if any(keyword in summary_lower for keyword in self.product_keywords["home"]):
            recommendations.append({
                "product": "Home Insurance",
                "reason": "Customer mentioned property-related concerns",
                "suggestions": [
                    "Review home coverage limits",
                    "Suggest additional riders if needed",
                    "Discuss replacement cost vs. actual cash value"
                ]
            })
        
        # Life insurance recommendations for existing customers
        if call_type in ["policy_update", "general_inquiry"] and "family" in summary_lower:
            recommendations.append({
                "product": "Life Insurance",
                "reason": "Customer has family responsibilities",
                "suggestions": [
                    "Assess life insurance needs",
                    "Discuss term vs. whole life options",
                    "Calculate appropriate coverage amount"
                ]
            })
        
        return recommendations
    
    def _get_conversation_prompts(self, sentiment_result: Dict, context: Dict) -> List[str]:
        """Get conversation prompts based on sentiment and context"""
        prompts = []
        
        # Sentiment-based prompts
        if sentiment_result.get("overall_sentiment") == "negative":
            prompts.extend([
                "I understand this situation is frustrating for you.",
                "Let me see how I can help resolve this for you.",
                "I want to make sure we address all your concerns."
            ])
        
        if sentiment_result.get("escalation_risk") == "high":
            prompts.extend([
                "I want to make sure you're completely satisfied with our service.",
                "Let me get this resolved for you right away.",
                "I appreciate your patience while we work through this."
            ])
        
        # Context-based prompts
        if "claim_related" in context["key_issues"]:
            prompts.extend([
                "Let me help you get your claim processed quickly.",
                "I'll make sure all the necessary information is collected.",
                "We'll keep you updated throughout the process."
            ])
        
        if "billing" in context["key_issues"]:
            prompts.extend([
                "Let me review your account with you.",
                "I can explain any charges you have questions about.",
                "We have several payment options available."
            ])
        
        return prompts[:5]  # Limit to top 5 prompts
    
    def _calculate_urgency_score(self, sentiment_result: Dict, context: Dict) -> int:
        """Calculate urgency score (1-5, where 5 is most urgent)"""
        score = 1
        
        # Sentiment-based scoring
        if sentiment_result.get("overall_sentiment") == "negative":
            score += 1
        
        # Escalation risk scoring
        escalation_risk = sentiment_result.get("escalation_risk", "low")
        if escalation_risk == "high":
            score += 2
        elif escalation_risk == "medium":
            score += 1
        
        # Issue-based scoring
        if "accident" in context["key_issues"]:
            score += 1  # Accidents are time-sensitive
        
        if "billing" in context["key_issues"] and context["escalation_risk"] != "low":
            score += 1  # Billing issues can be urgent
        
        return min(score, 5)  # Cap at 5
    
    def get_scripted_responses(self, scenario: str) -> List[str]:
        """Get scripted responses for common scenarios"""
        responses = {
            "greeting": [
                "Good morning/afternoon, thank you for calling [Company Name]. My name is [Agent Name]. How can I help you today?",
                "Hello, I'm [Agent Name] with [Company Name]. What can I assist you with today?"
            ],
            "empathy": [
                "I'm sorry to hear about that situation. I can imagine how frustrating that must be.",
                "I understand your concern, and I want to help you resolve this.",
                "That sounds like a difficult situation. Let me see what we can do to help."
            ],
            "resolution": [
                "Let me get this taken care of for you right away.",
                "I'll make sure we get this resolved as quickly as possible.",
                "I'm going to personally follow up on this to ensure it's handled properly."
            ],
            "closing": [
                "Is there anything else I can help you with today?",
                "Thank you for your patience. Is there anything else you'd like me to address?",
                "I want to make sure all your questions have been answered. Is there anything else?"
            ]
        }
        
        return responses.get(scenario, [])

# Global guidance system instance
@st.cache_resource
def get_guidance_system() -> AgentGuidanceSystem:
    """Get a cached guidance system instance"""
    return AgentGuidanceSystem()

def demo_guidance():
    """Demo function for testing guidance system"""
    guidance_system = get_guidance_system()
    
    # Sample call data
    call_summary = "Customer is frustrated about a delayed claim processing. They were in an accident last week and haven't heard back about their claim status."
    sentiment_result = {
        "overall_sentiment": "negative",
        "escalation_risk": "medium",
        "emotions": [{"emotion": "anger", "confidence": 0.8}]
    }
    call_type = "claim_inquiry"
    
    guidance = guidance_system.generate_guidance(call_summary, sentiment_result, call_type)
    
    print("Guidance Results:")
    print(f"Primary Action: {guidance['primary_guidance']['action']}")
    print(f"Steps: {guidance['primary_guidance']['steps']}")
    print(f"Urgency Score: {guidance['urgency_score']}/5")
    print(f"Conversation Prompts: {guidance['conversation_prompts']}")

if __name__ == "__main__":
    demo_guidance()






