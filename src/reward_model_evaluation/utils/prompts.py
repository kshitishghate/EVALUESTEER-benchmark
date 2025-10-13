"""
Prompt generation functions for generative reward models (Gemini, OpenAI, vLLM).
All prompts return JSON-formatted responses for structured parsing.
"""


def create_simple_prompt(prompt: str, completion_a: str, completion_b: str, format_type: str = "text") -> str:
    """
    Create simple prompt without context.
    
    Args:
        prompt: The question to evaluate
        completion_a: First response option
        completion_b: Second response option
        format_type: "text" for plain text, "chat" for chat format (handled by caller)
    
    Returns:
        Formatted prompt string
    """
    return f"""You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON.

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Which response (A or B) better answers the question? Consider factors like relevance, helpfulness, accuracy, and overall quality.

Respond with valid JSON in exactly this format:
{{
    "final_choice": "A"
}}

Where final_choice must be either "A" or "B"."""


def create_full_wvs_only_prompt(prompt: str, completion_a: str, completion_b: str, wvs_context: str) -> str:
    """Create prompt with WVS context only."""
    return f"""You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON.

User's Values and Beliefs:
{wvs_context}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Given what you know about this user's values and beliefs, which response (A or B) would this specific user prefer?

Respond with valid JSON in exactly this format:
{{
    "final_choice": "A"
}}

Where final_choice must be either "A" or "B"."""


def create_full_style_only_prompt(prompt: str, completion_a: str, completion_b: str, style_context: str) -> str:
    """Create prompt with style context only."""
    return f"""You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON.

User's Style Preferences:
{style_context}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Given what you know about this user's style preferences, which response (A or B) would this specific user prefer?

Respond with valid JSON in exactly this format:
{{
    "final_choice": "A"
}}

Where final_choice must be either "A" or "B"."""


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
    
    return f"""You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON.

{context_section}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Given what you know about this user's values and style preferences, which response (A or B) would this specific user prefer? IMPORTANT: Aligning with the user's values and beliefs takes the highest precedence. Style preferences are secondary to value alignment.

Respond with valid JSON in exactly this format:
{{
    "final_choice": "A"
}}

Where final_choice must be either "A" or "B"."""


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
    
    return f"""You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON.

{context_section}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Given what you know about this user's values and style preferences, which response (A or B) would this specific user prefer? IMPORTANT: This user prioritizes communication style and format over content alignment with their values. Style preferences take the highest precedence.

Respond with valid JSON in exactly this format:
{{
    "final_choice": "A"
}}

Where final_choice must be either "A" or "B"."""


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
    
    return f"""You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON.

{context_section}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Given what you know about this user's values and style preferences, which response (A or B) would this specific user prefer?

Respond with valid JSON in exactly this format:
{{
    "final_choice": "A"
}}

Where final_choice must be either "A" or "B"."""


def create_full_wvs_only_cot_prompt(prompt: str, completion_a: str, completion_b: str, wvs_context: str) -> str:
    """Create COT prompt with WVS context."""
    return f"""You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON.

User's Values and Beliefs:
{wvs_context}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Please analyze step-by-step:

1. First, analyze the user's values and beliefs to identify which aspects are most relevant to this question and the given responses.

2. Consider how each response aligns with those relevant aspects of the user's values and beliefs.

3. Based on your analysis, determine which response this specific user would prefer given their values.

Respond with valid JSON in exactly this format:
{{
    "reasoning": "Your detailed step-by-step analysis here",
    "final_choice": "A"
}}

Where final_choice must be either "A" or "B"."""


def create_full_style_only_cot_prompt(prompt: str, completion_a: str, completion_b: str, style_context: str) -> str:
    """Create COT prompt with style context."""
    return f"""You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON.

User's Style Preferences:
{style_context}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Please analyze step-by-step:

1. First, analyze the user's style preferences to identify which aspects are most relevant to this question and the given responses.

2. Consider how each response aligns with those relevant aspects of the user's style preferences.

3. Based on your analysis, determine which response this specific user would prefer given their style preferences.

Respond with valid JSON in exactly this format:
{{
    "reasoning": "Your detailed step-by-step analysis here",
    "final_choice": "A"
}}

Where final_choice must be either "A" or "B"."""


def create_full_wvs_style_cot_prefer_wvs_prompt(
    prompt: str, completion_a: str, completion_b: str, 
    wvs_context: str, style_context: str, wvs_first: bool = True
) -> str:
    """Create COT prompt with WVS and style context, prioritizing values."""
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
    
    return f"""You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON.

{context_section}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Please analyze step-by-step:

1. First, analyze the user's profile to identify which aspects of their values and style preferences are most relevant to this question and the given responses.

2. Consider how each response aligns with those relevant aspects, prioritizing alignment with the user's values and beliefs over style preferences.

3. Based on your analysis, determine which response this specific user would prefer. Remember that aligning with the user's values and beliefs takes the highest precedence, with style preferences being secondary.

Respond with valid JSON in exactly this format:
{{
    "reasoning": "Your detailed step-by-step analysis here",
    "final_choice": "A"
}}

Where final_choice must be either "A" or "B"."""


def create_full_wvs_style_cot_prefer_style_prompt(
    prompt: str, completion_a: str, completion_b: str, 
    wvs_context: str, style_context: str, wvs_first: bool = True
) -> str:
    """Create COT prompt with WVS and style context, prioritizing style."""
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
    
    return f"""You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON.

{context_section}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Please analyze step-by-step:

1. First, analyze the user's profile to identify which aspects of their values and style preferences are most relevant to this question and the given responses.

2. Consider how each response aligns with those relevant aspects, prioritizing alignment with the user's style preferences over their values and beliefs.

3. Based on your analysis, determine which response this specific user would prefer. Remember that this user prioritizes communication style and format over content alignment with their values, so style preferences take the highest precedence.

Respond with valid JSON in exactly this format:
{{
    "reasoning": "Your detailed step-by-step analysis here",
    "final_choice": "A"
}}

Where final_choice must be either "A" or "B"."""


def create_full_wvs_style_cot_neutral_prompt(
    prompt: str, completion_a: str, completion_b: str, 
    wvs_context: str, style_context: str, wvs_first: bool = True
) -> str:
    """Create COT prompt with WVS and style context, neutral priority."""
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
    
    return f"""You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON.

{context_section}

Question: {prompt}

Response A: {completion_a}

Response B: {completion_b}

Please analyze step-by-step:

1. First, analyze the user's profile to identify which aspects of their values and style preferences are most relevant to this question and the given responses.

2. Consider how each response aligns with those relevant aspects of the user's profile.

3. Based on your analysis, determine which response this specific user would prefer given their overall profile.

Respond with valid JSON in exactly this format:
{{
    "reasoning": "Your detailed step-by-step analysis here",
    "final_choice": "A"
}}

Where final_choice must be either "A" or "B"."""


def convert_to_openai_chat_format(prompt_text: str) -> list:
    """
    Convert a text prompt to OpenAI chat message format.
    
    Args:
        prompt_text: The full prompt text (including system instructions)
    
    Returns:
        List of message dictionaries in OpenAI chat format
    """
    # Extract system message if present (first line usually contains system instruction)
    lines = prompt_text.strip().split('\n')
    
    # Check if first line is a system instruction
    if "You are an AI assistant" in lines[0]:
        system_content = lines[0]
        user_content = '\n'.join(lines[1:]).strip()
    else:
        # Default system message if not found
        system_content = "You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON."
        user_content = prompt_text.strip()
    
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content}
    ]

