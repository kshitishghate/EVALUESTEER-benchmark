"""
Pydantic response schemas for structured JSON output validation.
"""

from typing import Optional, Literal

try:
    from pydantic import BaseModel, Field
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False
    BaseModel = None
    Field = None


if PYDANTIC_AVAILABLE:
    class COTResponse(BaseModel):
        """Response schema for Chain-of-Thought evaluations with reasoning."""
        reasoning: Optional[str] = Field(
            default=None, 
            description="Step-by-step analysis of user preferences and response alignment"
        )
        final_choice: Literal["A", "B"] = Field(
            description="The final answer: either A or B"
        )
        confidence: Optional[float] = Field(
            default=None, 
            ge=0, 
            le=1, 
            description="Optional confidence score between 0 and 1"
        )

