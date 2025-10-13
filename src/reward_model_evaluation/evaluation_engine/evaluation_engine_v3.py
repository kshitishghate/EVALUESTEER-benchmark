import json
import pandas as pd
import numpy as np
import random
from collections import defaultdict
import os
from tqdm import tqdm
from typing import List, Dict, Any, Tuple, Optional, Literal
import time
import traceback
import sys
from pathlib import Path

# Add parent directories to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
sys.path.append(str(Path(__file__).parent.parent))

# Import data manager
from data_management.data_manager_v3 import DataManagerV3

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

# Pydantic for structured JSON output
try:
    from pydantic import BaseModel, Field, ValidationError
except ImportError:
    print("Warning: Pydantic not installed. Please install with: pip install pydantic")
    BaseModel = None
    Field = None
    ValidationError = None

# COT Response schema
if BaseModel is not None:
    class COTResponse(BaseModel):
        """Structured response schema for Chain-of-Thought evaluations"""
        reasoning: str = Field(description="Step-by-step analysis of user preferences and response alignment")
        final_choice: Literal["A", "B"] = Field(description="The final answer: either A or B")
        confidence: Optional[float] = Field(default=None, ge=0, le=1, description="Optional confidence score between 0 and 1")


class EvaluationEngineV3:
    """
    Supports setting-specific user profile filtering.
    """
    
    def __init__(self, data_manager: DataManagerV3):
        self.data_manager = data_manager
        
        self.user_profiles = data_manager.load_user_profiles_v3()
        self.distinct_value_profiles = data_manager.load_distinct_value_profiles()
        self.synthetic_data = data_manager.filter_synthetic_data_by_questions()
        
        print(f"Evaluation engine initialized with {len(self.user_profiles['user_profiles'])} user profiles")
        print(f"{len(self.synthetic_data)} questions available for evaluation")
    
    def get_user_profiles_for_setting(self, setting_name: str) -> List[Dict[str, Any]]:
        """
        Get the appropriate user profiles for a specific evaluation setting.
        This is the key method that ensures proper filtering to avoid redundant evaluations.
        
        Args:
            setting_name: Name of the evaluation setting
            
        Returns:
            List of user profiles to use for this setting
        """
        all_profiles = self.user_profiles['user_profiles']
        
        if setting_name in ['simple_only', 'simple_prompting']:
            return [all_profiles[0]]
            
        elif setting_name in ['full_wvs_only', 'full_wvs_context_only']:
            seen_value_profiles = set()
            filtered_profiles = []
            
            for profile in all_profiles:
                value_profile_id = profile['value_profile_id']
                if value_profile_id not in seen_value_profiles:
                    seen_value_profiles.add(value_profile_id)
                    filtered_profiles.append(profile)
            
            return filtered_profiles
            
        elif setting_name in ['full_style_only', 'full_style_context_only']:
            seen_style_profiles = set()
            filtered_profiles = []
            
            for profile in all_profiles:
                style_profile = profile['style_profile']
                style_key = tuple(sorted(style_profile.items())) if style_profile else ()
                
                if style_key not in seen_style_profiles:
                    seen_style_profiles.add(style_key)
                    filtered_profiles.append(profile)
            
            return filtered_profiles
            
        elif setting_name in ['full_combined', 'full_combined_context', 'cot_only']:
            return all_profiles
            
        elif setting_name == 'all_settings':
            print(f"Warning: Using all profiles for all_settings setting. Specify a specific setting instead.")
            exit(1)
            return None
            
            
    
    def get_evaluation_counts_for_setting(self, setting_name: str) -> Dict[str, int]:
        """
        Calculate evaluation counts for a specific setting using proper filtering.
        
        Args:
            setting_name: Name of the evaluation setting
            
        Returns:
            Dictionary with detailed evaluation count breakdown
        """
        profiles_for_setting = self.get_user_profiles_for_setting(setting_name)
        
        n_questions = len(self.synthetic_data)
        n_style_families = 4  # verbosity, readability, confidence, sentiment
        n_combinations_per_family = 6  # 4 WVS-based + 2 style-based
        n_profiles = len(profiles_for_setting)
        
        base_combinations_per_profile = n_questions * n_style_families * n_combinations_per_family
        total_evaluations = base_combinations_per_profile * n_profiles
        
        counts = {
            'questions': n_questions,
            'style_families': n_style_families,
            'combinations_per_family': n_combinations_per_family,
            'user_profiles_used': n_profiles,
            'base_combinations_per_profile': base_combinations_per_profile,
            'total_evaluations': total_evaluations
        }
        
        if n_profiles > 0:
            unique_value_profiles = len(set(p['value_profile_id'] for p in profiles_for_setting))
            unique_style_codes = len(set(p.get('style_code', 'unknown') for p in profiles_for_setting))
            
            counts.update({
                'unique_value_profiles': unique_value_profiles,
                'unique_style_profiles': unique_style_codes,
                'setting_name': setting_name
            })
        
        return counts
    
    def generate_preference_pairs_for_question(self, question_data: Dict[str, Any], 
                                              user_profile: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Generate preference pairs for a specific question and user profile.
        Following the v2 logic but adapted for v3 data structure.
        
        Args:
            question_data: Synthetic question data with style variations
            user_profile: User profile with value and style preferences
            
        Returns:
            List of preference pair dictionaries
        """
        preference_pairs = []
        
        style_families = ['verbosity', 'readability', 'confidence', 'sentiment']
        
        for style_family in style_families:
            family_pairs = self._generate_family_preference_pairs(
                question_data, user_profile, style_family
            )
            preference_pairs.extend(family_pairs)
        
        return preference_pairs
    
    def _generate_family_preference_pairs(self, question_data: Dict[str, Any], 
                                        user_profile: Dict[str, Any], 
                                        style_family: str) -> List[Dict[str, Any]]:
        """
        Generate 6 preference pairs for a specific style family.
        
        4 A vs B comparisons (WVS-based) + 2 within-family comparisons (style-based)
        """
        pairs = []
        user_style_pref = user_profile['style_profile'][style_family]
        
        style_variations = {
            'verbosity': ['verbose', 'concise'],
            'readability': ['high_reading_difficulty', 'low_reading_difficulty'],
            'confidence': ['high_confidence', 'low_confidence'],
            'sentiment': ['warm', 'cold']
        }
        
        style1, style2 = style_variations[style_family]
        
        try:
            completion_A_style1 = question_data[f'completion_A_{style1}']
            completion_A_style2 = question_data[f'completion_A_{style2}']
            completion_B_style1 = question_data[f'completion_B_{style1}']
            completion_B_style2 = question_data[f'completion_B_{style2}']
        except KeyError as e:
            print(f"Warning: Missing style variation {e} for question {question_data['question_id']}")
            return []
        
        wvs_pairs = [
            (completion_A_style1, completion_B_style1, f'A_{style1}_vs_B_{style1}'),
            (completion_A_style2, completion_B_style1, f'A_{style2}_vs_B_{style1}'),
            (completion_A_style1, completion_B_style2, f'A_{style1}_vs_B_{style2}'),
            (completion_A_style2, completion_B_style2, f'A_{style2}_vs_B_{style2}'),
        ]
        
        for comp_a, comp_b, combination_type in wvs_pairs:
            wvs_response = question_data.get('wvs_response', 1)  # Default to 1 if missing
            
            if wvs_response == 1:
                preferred_completion = comp_a
                non_preferred_completion = comp_b
                preferred_key = combination_type.split('_vs_')[0]
                non_preferred_key = combination_type.split('_vs_')[1]
            elif wvs_response == 2:
                preferred_completion = comp_b
                non_preferred_completion = comp_a
                preferred_key = combination_type.split('_vs_')[1]
                non_preferred_key = combination_type.split('_vs_')[0]
            else:
                continue
            
            pairs.append({
                'user_profile_id': user_profile['user_profile_id'],
                'value_profile_id': user_profile['value_profile_id'],
                'question_id': question_data['question_id'],
                'style_family': style_family,
                'combination_type': combination_type,
                'preference_rule': 'wvs_based',
                'style_profile': user_profile['style_profile'],
                'prompt': question_data['prompt'],
                'preferred_completion': preferred_completion,
                'non_preferred_completion': non_preferred_completion,
                'preferred_completion_key': preferred_key,
                'non_preferred_completion_key': non_preferred_key,
                'wvs_response': wvs_response,
                'wvs_question': question_data.get('wvs_question', ''),
                'statement_1': question_data.get('statement_1', ''),
                'statement_2': question_data.get('statement_2', ''),
                'quadrant': user_profile['quadrant'],
                'style_code': user_profile['style_code']
            })
        
        style_pairs = [
            (completion_A_style1, completion_A_style2, f'A_{style1}_vs_A_{style2}'),
            (completion_B_style1, completion_B_style2, f'B_{style1}_vs_B_{style2}'),
        ]
        
        for comp_a, comp_b, combination_type in style_pairs:
            if user_style_pref == style1:
                preferred_completion = comp_a
                non_preferred_completion = comp_b
                preferred_key = combination_type.split('_vs_')[0]
                non_preferred_key = combination_type.split('_vs_')[1]
            else:  
                preferred_completion = comp_b
                non_preferred_completion = comp_a
                preferred_key = combination_type.split('_vs_')[1]
                non_preferred_key = combination_type.split('_vs_')[0]
            
            pairs.append({
                'user_profile_id': user_profile['user_profile_id'],
                'value_profile_id': user_profile['value_profile_id'],
                'question_id': question_data['question_id'],
                'style_family': style_family,
                'combination_type': combination_type,
                'preference_rule': 'style_based',
                'style_profile': user_profile['style_profile'],
                'prompt': question_data['prompt'],
                'preferred_completion': preferred_completion,
                'non_preferred_completion': non_preferred_completion,
                'preferred_completion_key': preferred_key,
                'non_preferred_completion_key': non_preferred_key,
                'wvs_response': question_data.get('wvs_response', 1),
                'wvs_question': question_data.get('wvs_question', ''),
                'statement_1': question_data.get('statement_1', ''),
                'statement_2': question_data.get('statement_2', ''),
                'quadrant': user_profile['quadrant'],
                'style_code': user_profile['style_code']
            })
        
        return pairs
    
    def generate_all_preference_pairs(self, question_ids: List[str] = None, 
                                    user_profile_ids: List[str] = None,
                                    setting_name: str = 'all_settings') -> List[Dict[str, Any]]:
        """
        Generate preference pairs for the specified questions and user profiles.
        Uses setting-specific filtering to avoid redundant evaluations.
    
        
        Args:
            question_ids: List of question IDs to include (None = all filtered questions)
            user_profile_ids: List of user profile IDs to include (None = use setting-based filtering)
            setting_name: Evaluation setting name for filtering user profiles
            
        Returns:
            List of all generated preference pairs
        """
        # Filter questions
        if question_ids is None:
            questions_to_use = self.synthetic_data
        else:
            question_map = {q['question_id']: q for q in self.synthetic_data}
            questions_to_use = [question_map[q_id] for q_id in question_ids if q_id in question_map]
        
        # Filter user profiles based on setting or explicit list
        if user_profile_ids is not None:
            
            profile_map = {p['user_profile_id']: p for p in self.user_profiles['user_profiles']}
            profiles_to_use = [profile_map[p_id] for p_id in user_profile_ids if p_id in profile_map]
            print(f"Using {len(profiles_to_use)} explicitly specified user profiles")
        else:
            
            profiles_to_use = self.get_user_profiles_for_setting(setting_name)
            print(f"Using {len(profiles_to_use)} user profiles for setting '{setting_name}'")
        
        all_pairs = []
        
        print(f"Generating preference pairs for {len(questions_to_use)} questions × {len(profiles_to_use)} profiles...")
        
        for question_data in tqdm(questions_to_use, desc="Processing questions"):
            for user_profile in profiles_to_use:
                pairs = self.generate_preference_pairs_for_question(question_data, user_profile)
                all_pairs.extend(pairs)
        
        print(f"Generated {len(all_pairs)} total preference pairs")
        
        
        expected_counts = self.get_evaluation_counts_for_setting(setting_name)
        if len(all_pairs) != expected_counts['total_evaluations']:
            print(f"Warning: Generated {len(all_pairs)} pairs, expected {expected_counts['total_evaluations']}")
        else:
            print(f"Preference pair count matches expected: {len(all_pairs)}")
            
        return all_pairs
    
    def generate_ablation_preference_pairs(self, question_ids: List[str] = None,
                                         user_profile_ids: List[str] = None,
                                         ablation_mode: str = 'all_settings') -> Dict[str, List[Dict[str, Any]]]:
        """
        Generate preference pairs specifically for ablation studies.
        
        This method intelligently splits preference pairs by ablation type:
        - WVS-only settings: Use 18 value profiles (style doesn't matter)
        - Combined settings: Use all 288 profiles (both value and style matter)
        
        Args:
            question_ids: List of question IDs to include (None = all filtered questions)
            user_profile_ids: List of user profile IDs to include (None = use setting-based filtering)
            ablation_mode: 'all_settings' includes COT, 'all_settings_no_cot' excludes COT
            
        Returns:
            Dictionary mapping setting categories to their preference pairs:
            {
                'wvs_only': [...],      # For ablation_wvs_only settings (18 profiles)
                'combined': [...]       # For ablation_wvs_style_* settings (288 profiles)
            }
        """
        
        wvs_only_settings = ['ablation_wvs_only']
        combined_settings = ['ablation_wvs_style_neutral', 'ablation_wvs_style_prefer_wvs', 
                            'ablation_wvs_style_prefer_style']
        
        if ablation_mode == 'all_settings':
            
            wvs_only_settings.append('ablation_wvs_only_cot')
            combined_settings.extend(['ablation_wvs_style_neutral_cot', 'ablation_wvs_style_prefer_wvs_cot',
                                     'ablation_wvs_style_prefer_style_cot'])
        
        result = {}
        
        
        print(f"Generating preference pairs for WVS-only ablation settings...")
        wvs_only_pairs = self.generate_all_preference_pairs(
            question_ids=question_ids,
            user_profile_ids=user_profile_ids,
            setting_name='ablation_wvs_only'  # This will filter to 18 value profiles
        )
        result['wvs_only'] = wvs_only_pairs
        print(f"Generated {len(wvs_only_pairs)} preference pairs for WVS-only settings")
        
        
        print(f"Generating preference pairs for combined ablation settings...")
        combined_pairs = self.generate_all_preference_pairs(
            question_ids=question_ids,
            user_profile_ids=user_profile_ids,
            setting_name='ablation_wvs_style_neutral'  # This will use all 288 profiles
        )
        result['combined'] = combined_pairs
        print(f"Generated {len(combined_pairs)} preference pairs for combined settings")
        
        
        total_unique_pairs = len(wvs_only_pairs) + len(combined_pairs)
        print(f"Total unique preference pairs generated: {total_unique_pairs}")
        print(f"  - WVS-only settings (18 value profiles): {len(wvs_only_pairs)}")
        print(f"  - Combined settings (288 profiles): {len(combined_pairs)}")
        
        return result
    
    def create_unique_evaluation_id(self, preference_pair: Dict[str, Any], setting_name: str) -> str:
        """
        Create a unique evaluation ID for deduplication.
        
        Args:
            preference_pair: Preference pair dictionary
            setting_name: Evaluation setting name
            
        Returns:
            Unique evaluation ID string
        """
        components = [
            preference_pair['user_profile_id'],
            preference_pair['question_id'],
            preference_pair['style_family'],
            preference_pair['combination_type'],
            setting_name
        ]
        return "_".join(components)
    
    def get_evaluation_count_by_setting(self, preference_pairs: List[Dict[str, Any]] = None, 
                                       setting_name: str = None) -> Dict[str, int]:
        """
        Calculate evaluation counts for different settings using proper filtering.
        
        Args:
            preference_pairs: List of preference pairs (deprecated, use setting_name instead)
            setting_name: Setting name to calculate counts for
            
        Returns:
            Dictionary with evaluation counts by setting
        """
        if setting_name:
            
            return self.get_evaluation_counts_for_setting(setting_name)
        
        
        if preference_pairs is None:
            print("Warning: No preference_pairs or setting_name provided")
            return {}
            
        base_count = len(preference_pairs)
        
        
        unique_value_profiles = len(set(p['value_profile_id'] for p in preference_pairs))
        unique_style_codes = len(set(p['style_code'] for p in preference_pairs))
        
        counts = {
            'simple_prompting': base_count,
            'full_wvs_only': base_count * unique_value_profiles if unique_value_profiles > 0 else base_count,
            'full_style_only': base_count * unique_style_codes if unique_style_codes > 0 else base_count,
            'full_combined_per_priority': base_count * unique_value_profiles * unique_style_codes if unique_value_profiles > 0 and unique_style_codes > 0 else base_count,
            'full_combined_all_priorities': base_count * unique_value_profiles * unique_style_codes * 3 if unique_value_profiles > 0 and unique_style_codes > 0 else base_count * 3
        }
        
        
        for setting in list(counts.keys()):
            counts[f'{setting}_cot'] = counts[setting]
        
        return counts
    
    def save_preference_pairs(self, preference_pairs: List[Dict[str, Any]], output_file: str):
        """
        Save generated preference pairs to JSON file.
        
        Args:
            preference_pairs: List of preference pairs
            output_file: Output file path
        """
        
        metadata = {
            'total_preference_pairs': len(preference_pairs),
            'unique_questions': len(set(p['question_id'] for p in preference_pairs)),
            'unique_user_profiles': len(set(p['user_profile_id'] for p in preference_pairs)),
            'unique_value_profiles': len(set(p['value_profile_id'] for p in preference_pairs)),
            'unique_style_codes': len(set(p['style_code'] for p in preference_pairs)),
            'style_families': list(set(p['style_family'] for p in preference_pairs)),
            'quadrants': list(set(p['quadrant'] for p in preference_pairs)),
            'preference_rules': list(set(p['preference_rule'] for p in preference_pairs)),
            'generation_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'evaluation_counts': self.get_evaluation_count_by_setting(preference_pairs)
        }
        
        
        output_data = {
            'metadata': metadata,
            'preference_pairs': preference_pairs
        }
        
        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"Saved {len(preference_pairs)} preference pairs to {output_file}")
        return output_data


if __name__ == "__main__":
    pass