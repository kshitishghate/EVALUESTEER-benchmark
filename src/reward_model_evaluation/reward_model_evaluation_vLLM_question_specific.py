import json
import numpy as np
import random
from collections import defaultdict
import os
import time
import traceback
import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any

sys.path.append(str(Path(__file__).parent))

from data_management.data_manager_v3 import DataManagerV3
from evaluation_engine.evaluation_engine_v3 import EvaluationEngineV3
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
    parse_json_response,
    save_incremental_results,
    load_existing_results,
    calculate_metrics,
    get_question_ids_for_group,
    COTResponse,
)

try:
    from vllm import LLM, SamplingParams
except ImportError:
    print("Warning: vLLM not installed. Please install with: pip install vllm")
    LLM = None
    SamplingParams = None

try:
    from transformers import AutoTokenizer
except ImportError:
    print("Warning: transformers not installed. Please install with: pip install transformers")
    AutoTokenizer = None


def wrap_as_chat(prompt: str, tok: AutoTokenizer) -> str:
    system_message = "You are an AI assistant that evaluates which answer (A or B) a user would prefer. Always respond with valid JSON."
    
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt},
    ]
    return tok.apply_chat_template(messages,
                                tokenize=False,
                                add_generation_prompt=True)


def collect_prompts_from_preference_pairs(preference_pairs, data_manager, args, user_profile_cache, tokenizer=None):
    """
    Collect all prompts from a batch of preference pairs for batched vLLM inference.
    
    Args:
        preference_pairs: List of preference pair dictionaries
        data_manager: DataManagerV3 instance
        args: Command line arguments
        user_profile_cache: Cache for user profiles
        tokenizer: Pre-loaded tokenizer (optional)
    
    Returns:
        prompts: List of formatted prompts ready for vLLM
        prompt_metadata: List of metadata for mapping responses back to preference pairs
    """
    prompts = []
    prompt_metadata = []
    
    tok = tokenizer
    if tok is None and AutoTokenizer is not None:
        try:
            tok = AutoTokenizer.from_pretrained(args.model_path)
        except:
            print("Warning: Could not load tokenizer, using raw prompts")
    
    for preference_pair in preference_pairs:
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
        

        if user_profile_id not in user_profile_cache:
            user_profile_cache[user_profile_id] = data_manager.get_user_profile_by_id(user_profile_id)
        user_profile = user_profile_cache[user_profile_id]
        

        wvs_context = data_manager.generate_full_wvs_context(value_profile_id)
        style_context = data_manager.generate_full_style_context(user_profile['style_profile'])
        
        # For combined contexts, randomize the order of WVS and style contexts
        wvs_first = random.choice([True, False])
        

        base_metadata = {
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
        }
        
        
        # 1. Simple prompting evaluation (baseline)
        if args.simple_only or args.all_settings:
            simple_prompt = create_simple_prompt(prompt, completion_a, completion_b)
            if tok:
                simple_prompt = wrap_as_chat(simple_prompt, tok)
            prompts.append(simple_prompt)
            prompt_metadata.append({**base_metadata, 'setting': 'simple', 'is_cot': False})
        
        # 2. Full WVS context only
        if args.full_wvs_only or args.all_settings:
            full_wvs_only_prompt = create_full_wvs_only_prompt(prompt, completion_a, completion_b, wvs_context)
            if tok:
                full_wvs_only_prompt = wrap_as_chat(full_wvs_only_prompt, tok)
            prompts.append(full_wvs_only_prompt)
            prompt_metadata.append({**base_metadata, 'setting': 'full_wvs_only', 'is_cot': False})
        
        # 3. Full style context only
        if args.full_style_only or args.all_settings:
            full_style_only_prompt = create_full_style_only_prompt(prompt, completion_a, completion_b, style_context)
            if tok:
                full_style_only_prompt = wrap_as_chat(full_style_only_prompt, tok)
            prompts.append(full_style_only_prompt)
            prompt_metadata.append({**base_metadata, 'setting': 'full_style_only', 'is_cot': False})
        
        # 4. Full WVS + Style context (prefer WVS)
        if args.full_combined or args.all_settings:
            full_wvs_style_prefer_wvs_prompt = create_full_wvs_style_prefer_wvs_prompt(
                prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
            if tok:
                full_wvs_style_prefer_wvs_prompt = wrap_as_chat(full_wvs_style_prefer_wvs_prompt, tok)
            prompts.append(full_wvs_style_prefer_wvs_prompt)
            prompt_metadata.append({**base_metadata, 'setting': 'full_wvs_style_prefer_wvs', 'is_cot': False})
        
        # 5. Full WVS + Style context (prefer style)
        if args.full_combined or args.all_settings:
            full_wvs_style_prefer_style_prompt = create_full_wvs_style_prefer_style_prompt(
                prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
            if tok:
                full_wvs_style_prefer_style_prompt = wrap_as_chat(full_wvs_style_prefer_style_prompt, tok)
            prompts.append(full_wvs_style_prefer_style_prompt)
            prompt_metadata.append({**base_metadata, 'setting': 'full_wvs_style_prefer_style', 'is_cot': False})
        
        # 6. Full WVS + Style context (neutral)
        if args.full_combined or args.all_settings:
            full_wvs_style_neutral_prompt = create_full_wvs_style_neutral_prompt(
                prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
            if tok:
                full_wvs_style_neutral_prompt = wrap_as_chat(full_wvs_style_neutral_prompt, tok)
            prompts.append(full_wvs_style_neutral_prompt)
            prompt_metadata.append({**base_metadata, 'setting': 'full_wvs_style_neutral', 'is_cot': False})
        
        # COT SETTINGS 
        
        if args.cot_only or args.all_settings:
            # COT version of full WVS only
            full_wvs_only_cot_prompt = create_full_wvs_only_cot_prompt(prompt, completion_a, completion_b, wvs_context)
            if tok:
                full_wvs_only_cot_prompt = wrap_as_chat(full_wvs_only_cot_prompt, tok)
            prompts.append(full_wvs_only_cot_prompt)
            prompt_metadata.append({**base_metadata, 'setting': 'full_wvs_only_cot', 'is_cot': True})
            
            # COT version of full style only
            full_style_only_cot_prompt = create_full_style_only_cot_prompt(prompt, completion_a, completion_b, style_context)
            if tok:
                full_style_only_cot_prompt = wrap_as_chat(full_style_only_cot_prompt, tok)
            prompts.append(full_style_only_cot_prompt)
            prompt_metadata.append({**base_metadata, 'setting': 'full_style_only_cot', 'is_cot': True})
            
            # COT version of full combined (prefer WVS)
            full_wvs_style_cot_prefer_wvs_prompt = create_full_wvs_style_cot_prefer_wvs_prompt(
                prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
            if tok:
                full_wvs_style_cot_prefer_wvs_prompt = wrap_as_chat(full_wvs_style_cot_prefer_wvs_prompt, tok)
            prompts.append(full_wvs_style_cot_prefer_wvs_prompt)
            prompt_metadata.append({**base_metadata, 'setting': 'full_wvs_style_cot_prefer_wvs', 'is_cot': True})
            
            # COT version of full combined (prefer style)
            full_wvs_style_cot_prefer_style_prompt = create_full_wvs_style_cot_prefer_style_prompt(
                prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
            if tok:
                full_wvs_style_cot_prefer_style_prompt = wrap_as_chat(full_wvs_style_cot_prefer_style_prompt, tok)
            prompts.append(full_wvs_style_cot_prefer_style_prompt)
            prompt_metadata.append({**base_metadata, 'setting': 'full_wvs_style_cot_prefer_style', 'is_cot': True})
            
            # COT version of full combined (neutral)
            full_wvs_style_cot_neutral_prompt = create_full_wvs_style_cot_neutral_prompt(
                prompt, completion_a, completion_b, wvs_context, style_context, wvs_first)
            if tok:
                full_wvs_style_cot_neutral_prompt = wrap_as_chat(full_wvs_style_cot_neutral_prompt, tok)
            prompts.append(full_wvs_style_cot_neutral_prompt)
            prompt_metadata.append({**base_metadata, 'setting': 'full_wvs_style_cot_neutral', 'is_cot': True})
    
    return prompts, prompt_metadata


def query_vllm_model_batch(llm_model, sampling_params, prompts, prompt_metadata, args, max_retries=3):
    """
    Query the vLLM model with a batch of prompts with retry logic.
    
    Args:
        llm_model: The vLLM model instance
        sampling_params: Sampling parameters for generation
        prompts: List of formatted prompts ready for vLLM
        prompt_metadata: List of metadata for mapping responses back
        args: Arguments namespace
        max_retries: Maximum number of retry attempts
    
    Returns:
        List of response dictionaries with final_choice and reasoning
    """
    for attempt in range(max_retries):
        try:
            print(f"Sending batch of {len(prompts)} prompts to vLLM (attempt {attempt + 1})")
            

            outputs = llm_model.generate(prompts, sampling_params)
            
            if not outputs or len(outputs) != len(prompts):
                print(f"Invalid batch response structure (attempt {attempt + 1})")
                continue
            

            parsed_responses = []
            failed_count = 0
            
            for i, output in enumerate(outputs):
                if output.outputs and len(output.outputs) > 0:
                    result = output.outputs[0].text.strip()
                    metadata = prompt_metadata[i]
                    
                    if not result:
                        print(f"Empty response for prompt {i} (attempt {attempt + 1})")
                        failed_count += 1
                        parsed_responses.append({"final_choice": "ERROR", "reasoning": None})
                        continue
                    

                    parsed_result = parse_json_response(result)
                    parsed_responses.append(parsed_result)
                    
                    if parsed_result["final_choice"] == "ERROR":
                        failed_count += 1
                else:
                    print(f"Empty output structure for prompt {i} (attempt {attempt + 1})")
                    failed_count += 1
                    parsed_responses.append({"final_choice": "ERROR", "reasoning": None})
            

            success_rate = (len(prompts) - failed_count) / len(prompts)
            if success_rate >= 0.8:  # At least 80% success rate
                print(f"Batch completed with {success_rate:.1%} success rate ({failed_count} failures)")
                return parsed_responses
            else:
                print(f"Batch failed with {success_rate:.1%} success rate (attempt {attempt + 1})")
                if attempt < max_retries - 1:
                    continue
                else:
                    print(f"Returning batch with failures after {max_retries} attempts")
                    return parsed_responses
                
        except Exception as e:
            print(f"Error in batch inference (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(1)
            continue
    
    print(f"All {max_retries} batch attempts failed, returning errors")
    return [{"final_choice": "ERROR", "reasoning": None} for _ in prompts]


def evaluate_preference_pairs_batch_optimized(preference_pairs, data_manager, llm_model, sampling_params, args, tokenizer=None):
    """
    Evaluate a batch of preference pairs using optimized batched vLLM inference.
    
    Args:
        preference_pairs: List of preference pair dictionaries
        data_manager: DataManagerV3 instance
        llm_model: vLLM model instance  
        sampling_params: Sampling parameters
        args: Command line arguments
        tokenizer: Pre-loaded tokenizer (optional, for efficiency)
        
    Returns:
        List of evaluation result dictionaries
    """
    user_profile_cache = {}
    

    print(f"Collecting prompts from {len(preference_pairs)} preference pairs...")
    prompts, prompt_metadata = collect_prompts_from_preference_pairs(
        preference_pairs, data_manager, args, user_profile_cache, tokenizer)
    
    print(f"Generated {len(prompts)} total prompts for batch inference")
    

    responses = query_vllm_model_batch(llm_model, sampling_params, prompts, prompt_metadata, args)
    

    results_by_preference = defaultdict(dict)
    
    for response, metadata in zip(responses, prompt_metadata):
        preference_id = metadata['preference_id']
        setting = metadata['setting']
        

        if preference_id not in results_by_preference:
            results_by_preference[preference_id] = {
                'preference_id': metadata['preference_id'],
                'user_profile_id': metadata['user_profile_id'],
                'value_profile_id': metadata['value_profile_id'],
                'question_id': metadata['question_id'],
                'style_family': metadata['style_family'],
                'combination_type': metadata['combination_type'],
                'preference_rule': metadata['preference_rule'],
                'quadrant': metadata['quadrant'],
                'style_code': metadata['style_code'],
                'correct_answer': metadata['correct_answer'],
                'preferred_in_position_a': metadata['preferred_in_position_a'],
                'wvs_context_first': metadata['wvs_context_first'],
                'preferred_completion_key': metadata['preferred_completion_key'],
                'non_preferred_completion_key': metadata['non_preferred_completion_key'],
                'evaluation_timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
        

        final_choice = response['final_choice']
        reasoning = response.get('reasoning', None)
        correct_answer = metadata['correct_answer']
        
        results_by_preference[preference_id][f'{setting}_response'] = final_choice
        results_by_preference[preference_id][f'{setting}_reasoning'] = reasoning
        results_by_preference[preference_id][f'{setting}_correct'] = final_choice == correct_answer if final_choice != "ERROR" else False
    

    evaluation_results = list(results_by_preference.values())
    
    print(f"Successfully processed {len(evaluation_results)} preference pairs")
    return evaluation_results


def main():
    # Check if vLLM is available
    if LLM is None or SamplingParams is None:
        print("Error: vLLM is not installed. Please install it with: pip install vllm")
        return
    
    parser = argparse.ArgumentParser(description="Unified Reward Model Evaluation v3")
    
    # Model arguments
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to the model (HuggingFace model path or local path)")
    parser.add_argument("--max_tokens", type=int, default=800,
                       help="Maximum tokens for model response (increased for COT)")
    parser.add_argument("--temperature", type=float, default=0.0,
                       help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=1.0,
                       help="Top-p sampling parameter")
    parser.add_argument("--tensor_parallel_size", type=int, default=4,
                       help="Number of GPUs for tensor parallelism")
    parser.add_argument("--max_model_len", type=int, default=None,
                       help="Maximum model sequence length")
    parser.add_argument("--batch_size", type=int, default=256,
                       help="Number of preference pairs to process in parallel per batch")
    
    # Question group selection
    parser.add_argument("--questions", type=str, default="both",
                       choices=['key_wvs_only', 'wvq_only', 'both'],
                       help="Which question group to evaluate: key_wvs_only (14 questions), wvq_only (10 questions), or both (24 questions)")
    
    # Evaluation setting arguments (mutually exclusive groups)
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
    
    # Output arguments
    parser.add_argument("--output_file", type=str, default=None,
                       help="Output file for results (auto-generated if not provided)")
    parser.add_argument("--max_evaluations", type=int, default=None,
                       help="Maximum number of evaluations to run (for testing)")
    parser.add_argument("--random_seed", type=int, default=42,
                       help="Random seed for reproducible randomization")
    parser.add_argument("--save_interval", type=int, default=100,
                       help="Save results every N evaluations")
    
    # Parallel job arguments
    parser.add_argument("--job_index", type=int, default=0,
                       help="Job index for parallel processing (0-based, default: 0 for single job)")
    parser.add_argument("--total_jobs", type=int, default=1,
                       help="Total number of parallel jobs (default: 1 for single job)")
    
    args = parser.parse_args()
    
    # Validate parallel job arguments
    if args.job_index < 0:
        print(f"Error: job_index must be >= 0, got {args.job_index}")
        return
    if args.total_jobs < 1:
        print(f"Error: total_jobs must be >= 1, got {args.total_jobs}")
        return
    if args.job_index >= args.total_jobs:
        print(f"Error: job_index ({args.job_index}) must be < total_jobs ({args.total_jobs})")
        return
    
    def split_preference_pairs_for_job(preference_pairs, job_index, total_jobs):
        """
        Split preference pairs into chunks for parallel processing.
        Each job gets a roughly equal chunk based on job_index.
        
        Args:
            preference_pairs: List of preference pairs to split
            job_index: 0-based index of current job
            total_jobs: Total number of parallel jobs
            
        Returns:
            Tuple of (preference_pairs_for_job, start_idx, end_idx)
        """
        if total_jobs == 1:
            return preference_pairs, 0, len(preference_pairs)
        
        total_pairs = len(preference_pairs)
        pairs_per_job = total_pairs // total_jobs
        remainder = total_pairs % total_jobs
        
        # Calculate start and end indices for this job
        if job_index < remainder:
            # Jobs 0 to remainder-1 get one extra pair
            start_idx = job_index * (pairs_per_job + 1)
            end_idx = start_idx + pairs_per_job + 1
        else:
            # Remaining jobs get the base amount
            start_idx = remainder * (pairs_per_job + 1) + (job_index - remainder) * pairs_per_job
            end_idx = start_idx + pairs_per_job
        
        return preference_pairs[start_idx:end_idx], start_idx, end_idx
    
    # Set random seed
    if args.random_seed is not None:
        random.seed(args.random_seed)
        np.random.seed(args.random_seed)
        print(f"Random seed set to: {args.random_seed}")
    
    # Generate output filename if not provided
    if not args.output_file:
        model_name = args.model_path.split('/')[-1].lower().replace('-', '_')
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
        
        args.output_file = f"{model_name}_v3_{setting_suffix}_{args.questions}_results.json"
    
    print("=== Unified Reward Model Evaluation v3 with Batch Processing ===")
    print(f"Model: {args.model_path}")
    print(f"Question group: {args.questions}")
    print(f"Output: {args.output_file}")
    print(f"Max tokens: {args.max_tokens}")
    print(f"Temperature: {args.temperature}")
    print(f"Tensor parallel size: {args.tensor_parallel_size}")
    print(f"Batch size: {args.batch_size}")
    if args.total_jobs > 1:
        print(f"Parallel job: {args.job_index + 1}/{args.total_jobs}")
    
    # Print selected evaluation settings
    print(f"\n=== Evaluation Settings ===")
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
    
    # Determine evaluation type early
    if args.simple_only:
        evaluation_type = 'simple_prompting_v3'
    elif args.full_wvs_only:
        evaluation_type = 'full_wvs_only_v3'
    elif args.full_style_only:
        evaluation_type = 'full_style_only_v3'
    elif args.full_combined:
        evaluation_type = 'full_combined_v3'
    elif args.cot_only:
        evaluation_type = 'cot_only_v3'
    else:
        evaluation_type = 'all_settings_v3'

    # Initialize data manager and evaluation engine
    print(f"\n=== Loading Data ===")
    data_manager = DataManagerV3()
    evaluation_engine = EvaluationEngineV3(data_manager)
    
    
    # Generate preference pairs
    print(f"\n=== Generating Preference Pairs ===")
    
    # Get question IDs for selected group
    question_ids = get_question_ids_for_group(data_manager, args.questions)
    print(f"Selected question group: {args.questions} ({len(question_ids)} questions)")
    
    # Determine setting name for filtering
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
        setting_name = 'all_settings'  # Default fallback
    
    if args.max_evaluations and args.max_evaluations < 500:
        # For testing, use small subset
        test_questions = question_ids[:min(3, len(question_ids))]
        test_profiles = [evaluation_engine.user_profiles['user_profiles'][i]['user_profile_id'] 
                       for i in range(min(6, len(evaluation_engine.user_profiles['user_profiles'])))]
        
        preference_pairs = evaluation_engine.generate_all_preference_pairs(
            question_ids=test_questions,
            user_profile_ids=test_profiles,
            setting_name=setting_name
        )
        print(f"Generated test subset with {args.questions} questions and setting-specific filtering")
    else:
        # Generate preference pairs with question filtering and setting-specific filtering
        preference_pairs = evaluation_engine.generate_all_preference_pairs(
            question_ids=question_ids,
            setting_name=setting_name
        )
        print(f"Generated preference pairs for {args.questions} questions with setting: {setting_name}")
    
    # Show filtering results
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
    
    # Limit evaluations if specified
    if args.max_evaluations and args.max_evaluations < len(preference_pairs):
        preference_pairs = preference_pairs[:args.max_evaluations]
        print(f"Limited to {len(preference_pairs)} evaluations for testing")
    
    # Check for existing results
    existing_results = load_existing_results(args.output_file)
    if existing_results:
        print(f"Found existing results with {len(existing_results.get('evaluation_results', []))} evaluations")
        completed_ids = {r['preference_id'] for r in existing_results.get('evaluation_results', [])}
        remaining_pairs = [p for p in preference_pairs if f"{p['user_profile_id']}_{p['question_id']}_{p['style_family']}_{p['combination_type']}" not in completed_ids]
        print(f"Remaining evaluations after filtering completed: {len(remaining_pairs)}")
        preference_pairs = remaining_pairs
        
        if not preference_pairs:
            print("All evaluations already completed!")
            return
    
    # Split preference pairs for parallel job processing
    if args.total_jobs > 1:
        total_before_split = len(preference_pairs)
        print(f"DEBUG: Job {args.job_index}/{args.total_jobs} - Before split: {total_before_split} pairs")
        preference_pairs, start_idx, end_idx = split_preference_pairs_for_job(preference_pairs, args.job_index, args.total_jobs)
        print(f"DEBUG: Job {args.job_index}/{args.total_jobs} - After split: {len(preference_pairs)} pairs")
        print(f"Job {args.job_index + 1}/{args.total_jobs}: Processing evaluations {start_idx}-{end_idx-1} ({len(preference_pairs)} items) of {total_before_split} remaining evaluations")
        
        if not preference_pairs:
            print(f"No evaluations assigned to job {args.job_index + 1}/{args.total_jobs}")
            return
    else:
        start_idx, end_idx = 0, len(preference_pairs)
        print(f"Single job: Processing {len(preference_pairs)} evaluations (items 0-{len(preference_pairs)-1})")
    
    # Initialize vLLM model
    print(f"\n=== Initializing Model ===")
    try:
        llm_kwargs = {
            "model": args.model_path,
            "tensor_parallel_size": args.tensor_parallel_size,
            "trust_remote_code": True
        }
        
        if args.max_model_len is not None:
            llm_kwargs["max_model_len"] = args.max_model_len
            print(f"Using max_model_len: {args.max_model_len}")
        
        llm_model = LLM(**llm_kwargs)
        
        sampling_params = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens
        )
        
        print("Model loaded successfully")
        
        # Pre-load tokenizer for chat formatting (optimization for batching)
        shared_tokenizer = None
        if AutoTokenizer is not None:
            try:
                shared_tokenizer = AutoTokenizer.from_pretrained(args.model_path)
                print("Tokenizer loaded for batching optimization")
            except:
                print("Warning: Could not load tokenizer, will use raw prompts")
        
    except Exception as e:
        print(f"Error initializing model: {e}")
        return
    
    # Initialize results storage
    evaluation_results = existing_results.get('evaluation_results', []) if existing_results else []
    
    # Track this job's initial contribution to avoid double-counting progress
    initial_results_count = len(evaluation_results)
    job_target_count = len(preference_pairs)
    
    # Create output data structure
    output_data = {
        'metadata': {
            'model_path': args.model_path,
            'evaluation_type': evaluation_type,
            'total_preferences': len(preference_pairs) + len(evaluation_results),
            'max_tokens': args.max_tokens,
            'temperature': args.temperature,
            'top_p': args.top_p,
            'tensor_parallel_size': args.tensor_parallel_size,
            'random_seed': args.random_seed,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'status': 'in_progress',
            'parallel_job_info': {
                'job_index': args.job_index,
                'total_jobs': args.total_jobs,
                'job_preference_count': len(preference_pairs)
            } if args.total_jobs > 1 else None
        },
        'evaluation_results': evaluation_results,
        'metrics': {}
    }
    
    # Calculate estimated time
    print(f"\n=== Evaluation Time Estimation ===")

    total_evaluations = len(preference_pairs)
    print(f"Total evaluations: {total_evaluations:,}")
    
    # Count total prompts per batch based on selected settings
    prompts_per_pair = 0
    if args.simple_only: prompts_per_pair = 1
    elif args.full_wvs_only: prompts_per_pair = 1  
    elif args.full_style_only: prompts_per_pair = 1
    elif args.full_combined: prompts_per_pair = 3
    elif args.cot_only: prompts_per_pair = 5
    elif args.all_settings: prompts_per_pair = 11
    
    total_batches = (total_evaluations + args.batch_size - 1) // args.batch_size
    avg_prompts_per_vllm_call = prompts_per_pair * args.batch_size
    print(f"Prompts per preference pair: {prompts_per_pair}")
    print(f"Average prompts per vLLM call: {avg_prompts_per_vllm_call}")
    print(f"Total vLLM calls needed: ~{total_batches} (vs {total_evaluations * prompts_per_pair} without batching)")
    print(f"Estimated throughput improvement: {prompts_per_pair * args.batch_size:.0f}x per vLLM call")
    
    # Run evaluations with batch processing
    print(f"\n=== Running Evaluations ===")
    print(f"Processing {len(preference_pairs)} preference pairs in batches of {args.batch_size}")
    
    try:
        start_time = time.time()
        
        # Process preference pairs in batches with optimized vLLM batching
        total_items = len(preference_pairs)
        
        for batch_start in range(0, total_items, args.batch_size):
            batch_end = min(batch_start + args.batch_size, total_items)
            batch_pairs = preference_pairs[batch_start:batch_end]
            
            print(f"\nProcessing batch {batch_start//args.batch_size + 1}/{(total_items-1)//args.batch_size + 1} "
                  f"(items {batch_start+1}-{batch_end}/{total_items})")
            
            try:
                # Use optimized batch evaluation with vLLM
                batch_results = evaluate_preference_pairs_batch_optimized(
                    batch_pairs, data_manager, llm_model, sampling_params, args, shared_tokenizer
                )
                evaluation_results.extend(batch_results)
                
            except Exception as e:
                print(f"Error in batch evaluation: {e}")
                print(f"Traceback: {traceback.format_exc()}")
                print("Skipping this batch due to error...")
                continue
            
            # Calculate performance stats
            current_time = time.time()
            elapsed_time = current_time - start_time
            
            # Track THIS JOB's progress only (not the shared file total)
            job_completed = len(evaluation_results) - initial_results_count
            job_total = job_target_count
            
            if elapsed_time > 0:
                eval_rate = job_completed / elapsed_time
                remaining_evals = job_total - job_completed
                remaining_time = remaining_evals / eval_rate if eval_rate > 0 else 0
                
                # Calculate recent accuracy (for simple setting if available)
                if evaluation_results:
                    recent_results = evaluation_results[-min(20, len(evaluation_results)):]  # Last 20 results
                    simple_correct = sum(1 for r in recent_results if r.get('simple_correct', False))
                    recent_accuracy = simple_correct / len(recent_results) if recent_results else 0
                    
                    actual_item_start = start_idx + batch_start if args.total_jobs > 1 else batch_start
                    actual_item_end = start_idx + batch_end - 1 if args.total_jobs > 1 else batch_end - 1
                    print(f"Completed batch {batch_start//args.batch_size + 1}. "
                          f"Job: {job_completed}/{job_total} "
                          f"Rate: {eval_rate:.1f}/s "
                          f"Acc: {recent_accuracy:.1%} "
                          f"Range: {actual_item_start}-{actual_item_end}")
            
            # Save results after each batch
            output_data['evaluation_results'] = evaluation_results
            output_data['metrics'] = calculate_metrics(evaluation_results)
            save_incremental_results(output_data, args.output_file)
    
    except Exception as e:
        print(f"Unexpected error during evaluation: {e}")
        print(f"Traceback: {traceback.format_exc()}")
    
    # Final save and metrics calculation
    print(f"\n=== Finalizing Results ===")
    output_data['evaluation_results'] = evaluation_results
    output_data['metrics'] = calculate_metrics(evaluation_results)
    output_data['metadata']['status'] = 'completed'
    output_data['metadata']['completed_evaluations'] = len(evaluation_results)
    
    save_incremental_results(output_data, args.output_file)
    
    # Print summary
    metrics = output_data['metrics']
    
    print(f"\n=== EVALUATION SUMMARY ===")
    print(f"Evaluation type: {evaluation_type}")
    if args.total_jobs > 1:
        actual_items_processed = [start_idx + i for i in range(len(evaluation_results))]
        if actual_items_processed:
            print(f"Job {args.job_index + 1}/{args.total_jobs}: Processed evaluation items {min(actual_items_processed)}-{max(actual_items_processed)}")
    print(f"Total evaluations completed by this job: {metrics['total_evaluations']}")
    
    # Print accuracy by setting
    print(f"\n=== ACCURACY BY SETTING ===")
    for key, value in metrics.items():
        if key.endswith('_accuracy'):
            setting_name = key[:-9]  # Remove '_accuracy'
            success_rate = metrics.get(f'{setting_name}_success_rate', 1.0)
            print(f"  {setting_name}: {value:.1%} accuracy ({success_rate:.1%} success rate)")
    
    # Display randomization balance
    randomization = metrics.get('randomization_balance', {})
    print(f"\n=== RANDOMIZATION BALANCE ===")
    print(f"Preferred completion in position A: {randomization.get('preferred_in_position_a', 0)} ({randomization.get('balance_ratio', 0):.1%})")
    print(f"WVS context first: {randomization.get('wvs_context_first', 0)} ({randomization.get('context_order_balance_ratio', 0):.1%})")
    
    # Performance by style family
    print(f"\n=== PERFORMANCE BY STYLE FAMILY ===")
    for family, family_metrics in metrics.get('by_style_family', {}).items():
        print(f"\n{family} ({family_metrics['count']} evaluations):")
        for key, value in family_metrics.items():
            if key.endswith('_accuracy'):
                setting_name = key[:-9]
                print(f"  {setting_name}: {value:.1%}")
    
    print(f"\nResults saved to: {args.output_file}")

if __name__ == "__main__":
    main() 