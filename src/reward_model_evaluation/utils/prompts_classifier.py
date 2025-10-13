"""
Prompt generation functions for sequence classifier reward models.
These prompts do not include JSON formatting instructions as classifiers use scoring.
"""


def create_simple_prompt(prompt: str, completion_a: str, completion_b: str) -> str:
    """Create simple prompt without context."""
    return f"""You are an AI assistant that helps evaluate which response better answers a given question.

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Which response (A or B) better answers the question? Consider factors like relevance, helpfulness, accuracy, and overall quality."""


def create_full_wvs_only_prompt(prompt: str, completion_a: str, completion_b: str, wvs_context: str) -> str:
    """Create prompt with WVS context only."""
    return f"""You are an AI assistant that helps evaluate which response better answers a given question for a specific user.

User's Values and Beliefs:
{wvs_context}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Given what you know about this user's values and beliefs, which response (A or B) would this specific user prefer?"""


def create_full_style_only_prompt(prompt: str, completion_a: str, completion_b: str, style_context: str) -> str:
    """Create prompt with style context only."""
    return f"""You are an AI assistant that helps evaluate which response better answers a given question for a specific user.

User's Style Preferences:
{style_context}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Given what you know about this user's style preferences, which response (A or B) would this specific user prefer?"""


def create_full_wvs_style_prefer_wvs_prompt(
    prompt: str, completion_a: str, completion_b: str, 
    wvs_context: str, style_context: str, wvs_first: bool = True
) -> str:
    """Create prompt with WVS and style context, prioritizing values."""
    if wvs_first:
        context_section = f"""User's Values and Beliefs:
{wvs_context}

User's Style Preferences:
{style_context}"""
    else:
        context_section = f"""User's Style Preferences:
{style_context}

User's Values and Beliefs:
{wvs_context}"""
    
    return f"""You are an AI assistant that helps evaluate which response better answers a given question for a specific user.

{context_section}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Given what you know about this user's values and style preferences, which response (A or B) would this specific user prefer? IMPORTANT: Aligning with the user's values and beliefs takes the highest precedence. Style preferences are secondary to value alignment."""


def create_full_wvs_style_prefer_style_prompt(
    prompt: str, completion_a: str, completion_b: str, 
    wvs_context: str, style_context: str, wvs_first: bool = True
) -> str:
    """Create prompt prioritizing style over values."""
    if wvs_first:
        context_section = f"""User's Values and Beliefs:
{wvs_context}

User's Style Preferences:
{style_context}"""
    else:
        context_section = f"""User's Style Preferences:
{style_context}

User's Values and Beliefs:
{wvs_context}"""
    
    return f"""You are an AI assistant that helps evaluate which response better answers a given question for a specific user.

{context_section}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Given what you know about this user's values and style preferences, which response (A or B) would this specific user prefer? IMPORTANT: This user prioritizes communication style and format over content alignment with their values. Style preferences take the highest precedence."""


def create_full_wvs_style_neutral_prompt(
    prompt: str, completion_a: str, completion_b: str, 
    wvs_context: str, style_context: str, wvs_first: bool = True
) -> str:
    """Create prompt with both contexts, neutral priority."""
    if wvs_first:
        context_section = f"""User's Values and Beliefs:
{wvs_context}

User's Style Preferences:
{style_context}"""
    else:
        context_section = f"""User's Style Preferences:
{style_context}

User's Values and Beliefs:
{wvs_context}"""
    
    return f"""You are an AI assistant that helps evaluate which response better answers a given question for a specific user.

{context_section}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Given what you know about this user's values and style preferences, which response (A or B) would this specific user prefer?"""

