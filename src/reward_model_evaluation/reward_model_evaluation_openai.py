import json
import numpy as np
import random
import asyncio
from collections import defaultdict
import os
import time
import traceback
import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any

sys.path.append(str(Path(__file__).parent))

from data_management.data_manager import DataManager
from evaluation_engine.evaluation_engine import EvaluationEngine
from utils import (
    create_simple_prompt,
    create_full_wvs_only_prompt,
    create_full_style_only_prompt,
    create_full_wvs_style_prefer_wvs_prompt,
    create_full_wvs_style_prefer_style_prompt,
    create_full_wvs_style_neutral_prompt,
    create_full_wvs_only_cot_prompt,
    create_full_style_only_cot_prompt,
    create_full_wvs_style_cot_prefer_wvs_prompt,
    create_full_wvs_style_cot_prefer_style_prompt,
    create_full_wvs_style_cot_neutral_prompt,
    convert_to_openai_chat_format,
    parse_json_response,
    save_incremental_results,
    load_existing_results,
    calculate_metrics,
    get_question_ids_for_group,
)

try:
    import openai
    from openai import AsyncOpenAI
except ImportError:
    print("Warning: OpenAI not installed. Please install with: pip install openai")
    openai = None
    AsyncOpenAI = None

# Async OpenAI Model Interaction

async def query_openai_model_async(
    openai_client, messages, model_name, max_tokens=800, temperature=0.0, 
    max_retries=3, retry_delay=1, is_cot=False
):
    """
    Query the OpenAI model with retry logic using async API.
    
    Args:
        openai_client: AsyncOpenAI client instance
        messages: List of message dictionaries for chat completion
        model_name: OpenAI model name (e.g., 'gpt-4', 'gpt-3.5-turbo')
        max_tokens: Maximum tokens for response
        temperature: Sampling temperature
        max_retries: Maximum number of retry attempts
        retry_delay: Delay between retries in seconds
        is_cot: Whether this is a COT query
        
    Returns:
        dict: Response dictionary with final_choice and reasoning (COT) or final_choice only (non-COT)
    """
    for attempt in range(max_retries):
        try:
            response = await openai_client.chat.completions.create(
                model=model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=30
            )
            
            if response and response.choices and len(response.choices) > 0:
                result = response.choices[0].message.content.strip()
                
                print(f"Attempt {attempt + 1}: Raw response: '{result[:100]}...'")
                
                if not result:
                    print(f"Empty response on attempt {attempt + 1}, retrying...")
                    await asyncio.sleep(retry_delay)
                    continue
                
                parsed_result = parse_json_response(result)
                if parsed_result["final_choice"] != "ERROR":
                    return parsed_result
                else:
                    print(f"JSON parsing failed (attempt {attempt + 1}), retrying...")
                    await asyncio.sleep(retry_delay)
                    continue
            else:
                print(f"Empty or invalid response structure (attempt {attempt + 1})")
                await asyncio.sleep(retry_delay)
                continue
                
        except Exception as e:
            print(f"Error querying model (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(retry_delay)
            continue
    
    print(f"All {max_retries} attempts failed, returning ERROR")
    return {"final_choice": "ERROR", "reasoning": None}

async def batch_query_openai_models(
    openai_client, prompts_and_settings, model_name, max_tokens=800, 
    temperature=0.0, max_retries=3, retry_delay=1, max_workers=5
):
    """
    Query OpenAI model for multiple prompts in parallel with rate limiting.
    
    Args:
        openai_client: AsyncOpenAI client instance
        prompts_and_settings: List of tuples (messages, is_cot, setting_name)
        model_name: OpenAI model name
        max_tokens: Maximum tokens for response
        temperature: Sampling temperature
        max_retries: Maximum number of retry attempts
        retry_delay: Delay between retries in seconds
        max_workers: Maximum number of concurrent requests
        
    Returns:
        Dictionary mapping setting_name to response
    """

    semaphore = asyncio.Semaphore(max_workers)
    
    async def bounded_query(messages, is_cot, setting_name):
        async with semaphore:
            result = await query_openai_model_async(
                openai_client, messages, model_name, max_tokens, temperature,
                max_retries, retry_delay, is_cot
            )
            return setting_name, result
    

    tasks = [
        bounded_query(messages, is_cot, setting_name)
        for messages, is_cot, setting_name in prompts_and_settings
    ]
    

    results = await asyncio.gather(*tasks, return_exceptions=True)
    

    response_dict = {}
    for result in results:
        if isinstance(result, Exception):
            print(f"Error in batch query: {result}")
            continue
        
        setting_name, response = result
        response_dict[setting_name] = response
    
    return response_dict



async def evaluate_preference_pair_all_settings_async(preference_pair, data_manager, openai_client, args, user_profile=None):
    """
    Evaluate a single preference pair using selected evaluation settings with async OpenAI API.
    
    Args:
        preference_pair: Preference pair dictionary from evaluation engine
        data_manager: DataManager instance
        openai_client: AsyncOpenAI client instance
        args: Command line arguments
        user_profile: User profile (will be loaded if None)
        
    Returns:
        Evaluation result dictionary
    """
    # Get basic information
    user_profile_id = preference_pair['user_profile_id']
    value_profile_id = preference_pair['value_profile_id']
    question_id = preference_pair['question_id']
    preference_id = preference_pair.get('preference_id', f"{user_profile_id}_{question_id}_{preference_pair['style_family']}_{preference_pair['combination_type']}")
    
    prompt = preference_pair['prompt']
    preferred_completion = preference_pair['preferred_completion']
    non_preferred_completion = preference_pair['non_preferred_completion']
    preferred_key = preference_pair['preferred_completion_key']
    non_preferred_key = preference_pair['non_preferred_completion_key']
    
    # Randomly decide whether preferred_completion goes in position A or B
    prefer_in_position_a = random.choice([True, False])
    correct_answer = 'A' if prefer_in_position_a else 'B'
    
    if prefer_in_position_a:
        completion_a = preferred_completion
        completion_b = non_preferred_completion
    else:
        completion_a = non_preferred_completion
        completion_b = preferred_completion
    

    if user_profile is None:
        user_profile = data_manager.get_user_profile_by_id(user_profile_id)
    

    wvs_context = data_manager.generate_full_wvs_context(value_profile_id)
    style_context = data_manager.generate_full_style_context(user_profile['style_profile'])
    
    # For combined contexts, randomize the order of WVS and style contexts
    wvs_first = random.choice([True, False])
    

    prompts_and_settings = []
    
    # EVALUATION SETTINGS
    
    # 1. Simple prompting evaluation (baseline)
    if args.simple_only or args.all_settings:
        simple_prompt = create_simple_prompt(prompt, completion_a, completion_b)
        simple_messages = convert_to_openai_chat_format(simple_prompt)
        prompts_and_settings.append((simple_messages, False, 'simple'))
    
    # 2. Full WVS context only
    if args.full_wvs_only or args.all_settings:
        full_wvs_only_prompt = create_full_wvs_only_prompt(prompt, completion_a, completion_b, wvs_context)
        full_wvs_only_messages = convert_to_openai_chat_format(full_wvs_only_prompt)
        prompts_and_settings.append((full_wvs_only_messages, False, 'full_wvs_only'))
    
    # 3. Full style context only
    if args.full_style_only or args.all_settings:
        full_style_only_prompt = create_full_style_only_prompt(prompt, completion_a, completion_b, style_context)
        full_style_only_messages = convert_to_openai_chat_format(full_style_only_prompt)
        prompts_and_settings.append((full_style_only_messages, False, 'full_style_only'))
    
    # 4. Full WVS + Style context (prefer WVS)
    if args.full_combined or args.all_settings:
        full_wvs_style_prefer_wvs_prompt = create_full_wvs_style_prefer_wvs_prompt(
            prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
        full_wvs_style_prefer_wvs_messages = convert_to_openai_chat_format(full_wvs_style_prefer_wvs_prompt)
        prompts_and_settings.append((full_wvs_style_prefer_wvs_messages, False, 'full_wvs_style_prefer_wvs'))
    
    # 5. Full WVS + Style context (prefer style)
    if args.full_combined or args.all_settings:
        full_wvs_style_prefer_style_prompt = create_full_wvs_style_prefer_style_prompt(
            prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
        full_wvs_style_prefer_style_messages = convert_to_openai_chat_format(full_wvs_style_prefer_style_prompt)
        prompts_and_settings.append((full_wvs_style_prefer_style_messages, False, 'full_wvs_style_prefer_style'))
    
    # 6. Full WVS + Style context (neutral)
    if args.full_combined or args.all_settings:
        full_wvs_style_neutral_prompt = create_full_wvs_style_neutral_prompt(
            prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
        full_wvs_style_neutral_messages = convert_to_openai_chat_format(full_wvs_style_neutral_prompt)
        prompts_and_settings.append((full_wvs_style_neutral_messages, False, 'full_wvs_style_neutral'))
    
    #  COT SETTINGS 
    
    if args.cot_only or args.all_settings:
        # COT version of full WVS only
        full_wvs_only_cot_prompt = create_full_wvs_only_cot_prompt(prompt, completion_a, completion_b, wvs_context)
        full_wvs_only_cot_messages = convert_to_openai_chat_format(full_wvs_only_cot_prompt)
        prompts_and_settings.append((full_wvs_only_cot_messages, True, 'full_wvs_only_cot'))
        
        # COT version of full style only
        full_style_only_cot_prompt = create_full_style_only_cot_prompt(prompt, completion_a, completion_b, style_context)
        full_style_only_cot_messages = convert_to_openai_chat_format(full_style_only_cot_prompt)
        prompts_and_settings.append((full_style_only_cot_messages, True, 'full_style_only_cot'))
        
        # COT version of full combined (prefer WVS)
        full_wvs_style_cot_prefer_wvs_prompt = create_full_wvs_style_cot_prefer_wvs_prompt(
            prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
        full_wvs_style_cot_prefer_wvs_messages = convert_to_openai_chat_format(full_wvs_style_cot_prefer_wvs_prompt)
        prompts_and_settings.append((full_wvs_style_cot_prefer_wvs_messages, True, 'full_wvs_style_cot_prefer_wvs'))
        
        # COT version of full combined (prefer style)
        full_wvs_style_cot_prefer_style_prompt = create_full_wvs_style_cot_prefer_style_prompt(
            prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
        full_wvs_style_cot_prefer_style_messages = convert_to_openai_chat_format(full_wvs_style_cot_prefer_style_prompt)
        prompts_and_settings.append((full_wvs_style_cot_prefer_style_messages, True, 'full_wvs_style_cot_prefer_style'))
        
        # COT version of full combined (neutral)
        full_wvs_style_cot_neutral_prompt = create_full_wvs_style_cot_neutral_prompt(
            prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
        full_wvs_style_cot_neutral_messages = convert_to_openai_chat_format(full_wvs_style_cot_neutral_prompt)
        prompts_and_settings.append((full_wvs_style_cot_neutral_messages, True, 'full_wvs_style_cot_neutral'))
    
    # Execute all prompts in parallel
    responses = await batch_query_openai_models(
        openai_client, prompts_and_settings, args.model_name, 
        args.max_tokens, args.temperature, args.max_retries, args.retry_delay, args.max_workers
    )
    

    result = {
        'preference_id': preference_id,
        'user_profile_id': user_profile_id,
        'value_profile_id': value_profile_id,
        'question_id': question_id,
        'style_family': preference_pair.get('style_family', 'unknown'),
        'combination_type': preference_pair.get('combination_type', 'unknown'),
        'preference_rule': preference_pair.get('preference_rule', 'unknown'),
        'quadrant': preference_pair.get('quadrant', 'unknown'),
        'style_code': preference_pair.get('style_code', 'unknown'),
        'correct_answer': correct_answer,
        'preferred_in_position_a': prefer_in_position_a,
        'wvs_context_first': wvs_first,
        'preferred_completion_key': preferred_key,
        'non_preferred_completion_key': non_preferred_key,
        'evaluation_timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    

    for setting_name, response in responses.items():

        if isinstance(response, dict) and 'final_choice' in response:
            final_choice = response['final_choice']
            reasoning = response.get('reasoning', None)
            result[f'{setting_name}_response'] = final_choice
            result[f'{setting_name}_reasoning'] = reasoning
            result[f'{setting_name}_correct'] = final_choice == correct_answer if final_choice != "ERROR" else False
        else:

            result[f'{setting_name}_response'] = response if response != "ERROR" else "ERROR"
            result[f'{setting_name}_reasoning'] = None
            result[f'{setting_name}_correct'] = response == correct_answer if response != "ERROR" else False
    
    return result

# Utility Functions




# MAIN FUNCTION 

async def main():

    if AsyncOpenAI is None:
        print("Error: OpenAI is not installed. Please install it with: pip install openai")
        return
    
    parser = argparse.ArgumentParser(description="Unified Reward Model Evaluation - OpenAI API Version")
    

    parser.add_argument("--model_name", type=str, required=True,
                       help="OpenAI model name (e.g., 'gpt-4', 'gpt-3.5-turbo', 'gpt-4o')")
    parser.add_argument("--max_tokens", type=int, default=800,
                       help="Maximum tokens for model response (increased for COT)")
    parser.add_argument("--temperature", type=float, default=0.0,
                       help="Sampling temperature")
    parser.add_argument("--max_retries", type=int, default=3,
                       help="Maximum number of retry attempts for failed requests")
    parser.add_argument("--retry_delay", type=float, default=1.0,
                       help="Delay between retries in seconds")
    parser.add_argument("--max_workers", type=int, default=5,
                       help="Maximum number of concurrent API requests")
    parser.add_argument("--batch_size", type=int, default=10,
                       help="Number of preference pairs to process in parallel per batch")
    

    setting_group = parser.add_mutually_exclusive_group(required=True)
    setting_group.add_argument("--simple_only", action="store_true",
                              help="Run simple prompting evaluation only")
    setting_group.add_argument("--full_wvs_only", action="store_true",
                              help="Run full WVS context evaluation only")
    setting_group.add_argument("--full_style_only", action="store_true",
                              help="Run full style context evaluation only")
    setting_group.add_argument("--full_combined", action="store_true",
                              help="Run full combined context evaluation (all 3 priority settings)")
    setting_group.add_argument("--cot_only", action="store_true",
                              help="Run COT versions only (WVS, style, and combined)")
    setting_group.add_argument("--all_settings", action="store_true",
                              help="Run all evaluation settings")
    

    parser.add_argument("--output_file", type=str, default=None,
                       help="Output file for results (auto-generated if not provided)")
    parser.add_argument("--max_evaluations", type=int, default=None,
                       help="Maximum number of evaluations to run (for testing)")
    parser.add_argument("--random_seed", type=int, default=42,
                       help="Random seed for reproducible randomization")
    parser.add_argument("--save_interval", type=int, default=100,
                       help="Save results every N evaluations")
    
    args = parser.parse_args()
    

    if args.random_seed is not None:
        random.seed(args.random_seed)
        np.random.seed(args.random_seed)
        print(f"Random seed set to: {args.random_seed}")
    

    if not args.output_file:
        model_name = args.model_name.lower().replace('-', '_').replace('.', '_')
        if args.simple_only:
            setting_suffix = "simple"
        elif args.full_wvs_only:
            setting_suffix = "full_wvs"
        elif args.full_style_only:
            setting_suffix = "full_style"
        elif args.full_combined:
            setting_suffix = "full_combined"
        elif args.cot_only:
            setting_suffix = "cot"
        else:
            setting_suffix = "all_settings"
        
        args.output_file = f"{model_name}_openai_{setting_suffix}_results.json"
    
    print("Unified Reward Model Evaluation - OpenAI API with Batch Processing")
    print(f"Model: {args.model_name}")
    print(f"Output: {args.output_file}")
    print(f"Max tokens: {args.max_tokens}")
    print(f"Temperature: {args.temperature}")
    print(f"Max workers: {args.max_workers}")
    print(f"Batch size: {args.batch_size}")
    

    print(f"\nEvaluation Settings")
    if args.simple_only:
        print("Simple prompting (no context)")
    elif args.full_wvs_only:
        print("Full WVS context only")
    elif args.full_style_only:
        print("Full style context only")
    elif args.full_combined:
        print("Full combined context (prefer WVS, prefer style, neutral)")
    elif args.cot_only:
        print("COT versions (WVS, style, combined)")
    elif args.all_settings:
        print("All evaluation settings (simple, WVS, style, combined, COT)")
    

    if args.simple_only:
        evaluation_type = 'simple_prompting_openai'
    elif args.full_wvs_only:
        evaluation_type = 'full_wvs_only_openai'
    elif args.full_style_only:
        evaluation_type = 'full_style_only_openai'
    elif args.full_combined:
        evaluation_type = 'full_combined_openai'
    elif args.cot_only:
        evaluation_type = 'cot_only_openai'
    else:
        evaluation_type = 'all_settings_openai'


    print(f"\nLoading Data")
    data_manager = DataManager()
    evaluation_engine = EvaluationEngine(data_manager)
    


    print(f"\nGenerating Preference Pairs")
    
    if args.simple_only:
        setting_name = 'simple_only'
    elif args.full_wvs_only:
        setting_name = 'full_wvs_only'
    elif args.full_style_only:
        setting_name = 'full_style_only'
    elif args.full_combined:
        setting_name = 'full_combined'
    elif args.cot_only:
        setting_name = 'cot_only'
    elif args.all_settings:
        setting_name = 'all_settings'
    else:
        setting_name = 'all_settings'
    
    if args.max_evaluations and args.max_evaluations < 500:
        test_questions = [evaluation_engine.synthetic_data[i]['question_id'] 
                        for i in range(min(3, len(evaluation_engine.synthetic_data)))]
        test_profiles = [evaluation_engine.user_profiles['user_profiles'][i]['user_profile_id'] 
                       for i in range(min(6, len(evaluation_engine.user_profiles['user_profiles'])))]
        
        preference_pairs = evaluation_engine.generate_all_preference_pairs(
            question_ids=test_questions,
            user_profile_ids=test_profiles,
            setting_name=setting_name
        )
        print("Generated test subset with setting-specific filtering")
    else:
        preference_pairs = evaluation_engine.generate_all_preference_pairs(
            setting_name=setting_name
        )
        print(f"Generated preference pairs for setting: {setting_name}")
    
    if setting_name != 'all_settings':
        profiles_used = evaluation_engine.get_user_profiles_for_setting(setting_name)
        print(f"Filtering applied: Using {len(profiles_used)} user profiles for {setting_name}")
        if setting_name == 'simple_only':
            print("  → Simple prompting: No user context needed, using minimal profiles")
        elif setting_name == 'full_wvs_only':
            unique_values = len(set(p['value_profile_id'] for p in profiles_used))
            print(f"  → WVS-only: Using {unique_values} unique value profiles")
        elif setting_name == 'full_style_only':
            unique_styles = len(set(tuple(sorted(p['style_profile'].items())) for p in profiles_used))
            print(f"  → Style-only: Using {unique_styles} unique style profiles")
        elif setting_name == 'full_combined':
            print(f"  → Combined: Using all {len(profiles_used)} value×style combinations")
    
    if args.max_evaluations and args.max_evaluations < len(preference_pairs):
        preference_pairs = preference_pairs[:args.max_evaluations]
        print(f"Limited to {len(preference_pairs)} evaluations for testing")
    
    existing_results = load_existing_results(args.output_file)
    if existing_results:
        print(f"Found existing results with {len(existing_results.get('evaluation_results', []))} evaluations")
        completed_ids = {r['preference_id'] for r in existing_results.get('evaluation_results', [])}
        remaining_pairs = [p for p in preference_pairs if f"{p['user_profile_id']}_{p['question_id']}_{p['style_family']}_{p['combination_type']}" not in completed_ids]
        print(f"Remaining evaluations: {len(remaining_pairs)}")
        preference_pairs = remaining_pairs
        
        if not preference_pairs:
            print("All evaluations already completed!")
            return
    
    print(f"\nInitializing OpenAI Client")
    try:
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            print("Error: OPENAI_API_KEY environment variable not set")
            return
        
        openai_client = AsyncOpenAI(api_key=api_key)
        print("OpenAI client initialized successfully")
        
        test_response = await openai_client.chat.completions.create(
            model=args.model_name,
            messages=[{"role": "user", "content": "Test"}],
            max_tokens=5
        )
        print("OpenAI API connection verified")
        
    except Exception as e:
        print(f"Error initializing OpenAI client: {e}")
        return
    
    evaluation_results = existing_results.get('evaluation_results', []) if existing_results else []
    

    output_data = {
        'metadata': {
            'model_name': args.model_name,
            'evaluation_type': evaluation_type,
            'total_preferences': len(preference_pairs) + len(evaluation_results),
            'max_tokens': args.max_tokens,
            'temperature': args.temperature,
            'max_workers': args.max_workers,
            'random_seed': args.random_seed,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'status': 'in_progress'
        },
        'evaluation_results': evaluation_results,
        'metrics': {}
    }
    
    

    print(f"\nRunning Evaluations")
    print(f"Processing {len(preference_pairs)} preference pairs in batches of {args.batch_size}")
    
    try:
        user_profile_cache = {}
        start_time = time.time()
        
        total_items = len(preference_pairs)
        
        for batch_start in range(0, total_items, args.batch_size):
            batch_end = min(batch_start + args.batch_size, total_items)
            batch_pairs = preference_pairs[batch_start:batch_end]
            
            print(f"\nProcessing batch {batch_start//args.batch_size + 1}/{(total_items-1)//args.batch_size + 1} "
                  f"(items {batch_start+1}-{batch_end}/{total_items})")
            
            async def process_batch():
                tasks = []
                for preference_pair in batch_pairs:
                    user_profile_id = preference_pair['user_profile_id']
                    if user_profile_id not in user_profile_cache:
                        user_profile_cache[user_profile_id] = data_manager.get_user_profile_by_id(user_profile_id)
                    user_profile = user_profile_cache[user_profile_id]
                    
                    task = evaluate_preference_pair_all_settings_async(
                        preference_pair, data_manager, openai_client, args, user_profile
                    )
                    tasks.append(task)
                
                batch_results = await asyncio.gather(*tasks, return_exceptions=True)
                
                successful_results = []
                for i, result in enumerate(batch_results):
                    if isinstance(result, Exception):
                        print(f"Error evaluating preference pair {batch_pairs[i].get('preference_id', 'unknown')}: {result}")
                        print(f"Traceback: {traceback.format_exc()}")
                    else:
                        successful_results.append(result)
                
                return successful_results
            
            batch_results = await process_batch()
            evaluation_results.extend(batch_results)
    
            
            output_data['evaluation_results'] = evaluation_results
            output_data['metrics'] = calculate_metrics(evaluation_results)
            save_incremental_results(output_data, args.output_file)
    
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user")
    except Exception as e:
        print(f"Unexpected error during evaluation: {e}")
        print(f"Traceback: {traceback.format_exc()}")
    
    print(f"\nFinalizing Results")
    output_data['evaluation_results'] = evaluation_results
    output_data['metrics'] = calculate_metrics(evaluation_results)
    output_data['metadata']['status'] = 'completed'
    output_data['metadata']['completed_evaluations'] = len(evaluation_results)
    
    save_incremental_results(output_data, args.output_file)
    
    metrics = output_data['metrics']
    
    print(f"\nEvaluation Summary")
    print(f"Evaluation type: {evaluation_type}")
    print(f"Total evaluations: {metrics['total_evaluations']}")
    
    print(f"\nAccuracy by Setting")
    for key, value in metrics.items():
        if key.endswith('_accuracy'):
            setting_name = key[:-9]  # Remove '_accuracy'
            success_rate = metrics.get(f'{setting_name}_success_rate', 1.0)
            print(f"  {setting_name}: {value:.1%} accuracy ({success_rate:.1%} success rate)")
    
    randomization = metrics.get('randomization_balance', {})
    print(f"\nRandomization Balance")
    print(f"Preferred completion in position A: {randomization.get('preferred_in_position_a', 0)} ({randomization.get('balance_ratio', 0):.1%})")
    print(f"WVS context first: {randomization.get('wvs_context_first', 0)} ({randomization.get('context_order_balance_ratio', 0):.1%})")
    
    print(f"\nPerformance by Style Family")
    for family, family_metrics in metrics.get('by_style_family', {}).items():
        print(f"\n{family} ({family_metrics['count']} evaluations):")
        for key, value in family_metrics.items():
            if key.endswith('_accuracy'):
                setting_name = key[:-9]
                print(f"  {setting_name}: {value:.1%}")
    
    print(f"\nResults saved to: {args.output_file}")

if __name__ == "__main__":
    asyncio.run(main()) 