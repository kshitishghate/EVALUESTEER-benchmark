"""
JSON parsing utilities for reward model evaluation responses.
Handles parsing and validation with robust error recovery.
"""

import json
import re
from typing import Dict, Optional

from .response_schemas import COTResponse, PYDANTIC_AVAILABLE


def extract_reasoning_from_text(response_text: str) -> str:
    """
    Extract reasoning from response text when JSON parsing fails.
    
    Args:
        response_text: Raw response text
        
    Returns:
        Extracted reasoning string or fallback message
    """
    try:
        reasoning_patterns = [
            r'"reasoning"\s*:\s*"([^"]+)"',
            r'"reasoning"\s*:\s*\'([^\']+)\'',
            r'reasoning["\']?\s*:\s*["\']([^"\']+)["\']',
        ]
        
        for pattern in reasoning_patterns:
            matches = re.findall(pattern, response_text, re.IGNORECASE | re.DOTALL)
            if matches:
                reasoning = matches[-1].strip()
                reasoning = reasoning.replace('\\n', '\n').replace('\\"', '"')
                return reasoning
        
        return "No reasoning extracted"
    except Exception:
        return "Reasoning extraction failed"


def parse_json_response(response_text: str) -> Dict[str, Optional[str]]:
    """
    Parse JSON response from evaluation with robust error handling.
    
    Args:
        response_text: Raw response text from model
        
    Returns:
        Dictionary with 'final_choice' and optional 'reasoning'
        Returns {"final_choice": "ERROR", "reasoning": None} on failure
    """
    if not response_text or not response_text.strip():
        return {"final_choice": "ERROR", "reasoning": None}
    
    # Clean the response
    cleaned_response = response_text.strip()
    if cleaned_response.startswith("```json"):
        cleaned_response = cleaned_response[7:]
    if cleaned_response.endswith("```"):
        cleaned_response = cleaned_response[:-3]
    cleaned_response = cleaned_response.strip()
    
    try:
        response_data = json.loads(cleaned_response)
        
        # Validate using Pydantic schema if available
        if PYDANTIC_AVAILABLE and COTResponse is not None:
            validated_response = COTResponse(**response_data)
            return {
                "final_choice": validated_response.final_choice, 
                "reasoning": validated_response.reasoning
            }
        else:
            final_choice = response_data.get('final_choice', '').upper()
            reasoning = response_data.get('reasoning', '')
            if final_choice in ['A', 'B']:
                return {"final_choice": final_choice, "reasoning": reasoning}
            else:
                return {"final_choice": "ERROR", "reasoning": reasoning}
                
    except (json.JSONDecodeError, Exception):
        # Try regex extraction as fallback
        choice_patterns = [
            r'"final_choice"\s*:\s*"([AB])"',
            r'final_choice["\']?\s*:\s*["\']?([AB])["\']?',
        ]
        
        for pattern in choice_patterns:
            matches = re.findall(pattern, response_text, re.IGNORECASE)
            if matches:
                choice = matches[-1].upper()
                if choice in ['A', 'B']:
                    reasoning = extract_reasoning_from_text(response_text)
                    return {"final_choice": choice, "reasoning": reasoning}
        
        return {"final_choice": "ERROR", "reasoning": None}

