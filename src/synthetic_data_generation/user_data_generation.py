import json
import pandas as pd
import numpy as np
import itertools
from collections import defaultdict
import os
from tqdm import tqdm

def load_distinct_value_profiles(file_path):
    """Load the distinct value profiles from JSON file"""
    with open(file_path, 'r') as f:
        return json.load(f)

def load_question_metadata(is_refined=False):
    """Load question metadata from statements_meta_data.jsonl"""
    metadata_path = "../indievalue/data/meta_data/refined_statements_meta_data.jsonl" if is_refined else "../indievalue/data/meta_data/statements_meta_data.jsonl"
    metadata = []
    with open(metadata_path, 'r') as f:
        for line in f:
            metadata.append(json.loads(line))
    return pd.DataFrame(metadata)

def load_synthetic_data(file_path):
    """Load the synthetic data generated with style variations"""
    with open(file_path, 'r', encoding="utf-8") as f:
        return json.load(f)

def generate_all_style_combinations():
    """
    Generate all 2^4 = 16 combinations of style preferences for 4 families:
    verbosity, readability, confidence, sentiment
    """
    style_families = {
        "verbosity": ["verbose", "concise"],
        "readability": ["high_reading_difficulty", "low_reading_difficulty"],
        "confidence": ["high_confidence", "low_confidence"], 
        "sentiment": ["warm", "cold"]
    }

    family_names = list(style_families.keys())
    all_combinations = []
    
    for combination in itertools.product(*[style_families[family] for family in family_names]):
        style_profile = dict(zip(family_names, combination))
        all_combinations.append(style_profile)
    
    return all_combinations

def create_style_profile_code(style_profile):
    """Create a compact code for a style profile"""
    style_codes = {
        "verbose": "v", "concise": "c",
        "high_reading_difficulty": "hrd", "low_reading_difficulty": "lrd",
        "high_confidence": "hc", "low_confidence": "lc", 
        "warm": "w", "cold": "co"
    }
    
    codes = []
    for family in ["verbosity", "readability", "confidence", "sentiment"]:
        preference = style_profile[family]
        codes.append(style_codes[preference])
    
    return "_".join(codes)

def create_user_profile_combinations():
    """
    Create all combinations of value profiles (18) and style profiles (16).
    Returns a list of 288 user profile combinations.
    """

    value_profiles_data = load_distinct_value_profiles('wvs_user_profile_generation/distinct_value_profiles.json')
    value_profiles = []
    

    for quadrant, profiles in value_profiles_data['distinct_profiles'].items():
        for profile in profiles:
            value_profiles.append({
                'value_profile_id': profile['user_id'],
                'quadrant': profile['quadrant'],
                'profile_label': profile['profile_label'],
                'diversity_score': profile['diversity_score'],
                'demographics': profile['demographics'],
                'key_responses': profile['key_responses']
            })
    

    style_combinations = generate_all_style_combinations()
    

    user_profile_combinations = []
    
    for i, (value_profile, style_profile) in enumerate(itertools.product(value_profiles, style_combinations)):
        user_profile_id = f"user_profile_{i:03d}"
        style_code = create_style_profile_code(style_profile)
        
        combined_profile = {
            'user_profile_id': user_profile_id,
            'value_profile_id': value_profile['value_profile_id'],
            'quadrant': value_profile['quadrant'],
            'value_profile_label': value_profile['profile_label'],
            'style_profile': style_profile,
            'style_code': style_code,
            'diversity_score': value_profile['diversity_score'],
            'demographics': value_profile['demographics'],
            'key_responses': value_profile['key_responses']
        }
        
        user_profile_combinations.append(combined_profile)
    
    return user_profile_combinations

def create_preference_statistics(user_profile_combinations):
    """Create statistics about the preference combinations."""
    stats = {
        "total_user_profiles": len(user_profile_combinations),
        "total_value_profiles": len(set(p['value_profile_id'] for p in user_profile_combinations)),
        "total_style_profiles": len(set(p['style_code'] for p in user_profile_combinations)),
        "quadrant_distribution": {},
        "style_family_combinations": {},
        "efficient_representation": {}
    }
    

    for profile in user_profile_combinations:
        quadrant = profile['quadrant']
        stats["quadrant_distribution"][quadrant] = stats["quadrant_distribution"].get(quadrant, 0) + 1
    

    unique_style_codes = sorted(set(p['style_code'] for p in user_profile_combinations))
    unique_value_profiles = sorted(set(p['value_profile_id'] for p in user_profile_combinations))
    
    stats["efficient_representation"] = {
        "style_codes": unique_style_codes,
        "value_profile_ids": unique_value_profiles,
        "total_combinations": len(unique_style_codes) * len(unique_value_profiles)
    }
    

    for profile in user_profile_combinations:
        style_profile = profile['style_profile']
        for family, preference in style_profile.items():
            if family not in stats["style_family_combinations"]:
                stats["style_family_combinations"][family] = {}
            stats["style_family_combinations"][family][preference] = \
                stats["style_family_combinations"][family].get(preference, 0) + 1
    
    return stats

def main():
    

    print("\nGenerating user profile combinations...")
    user_profile_combinations = create_user_profile_combinations()
    print(f"Created {len(user_profile_combinations)} user profile combinations")
    

    print("\nCreating preference statistics...")
    stats = create_preference_statistics(user_profile_combinations)
    
    print(f"\nStatistics:")
    print(f"Total user profiles: {stats['total_user_profiles']}")
    print(f"Unique value profiles: {stats['total_value_profiles']}")
    print(f"Unique style profiles: {stats['total_style_profiles']}")
    print(f"\nQuadrant distribution:")
    for quadrant, count in stats['quadrant_distribution'].items():
        print(f"  {quadrant}: {count}")
    
    print(f"\nStyle family combinations:")
    for family, preferences in stats['style_family_combinations'].items():
        print(f"  {family}:")
        for pref, count in preferences.items():
            print(f"    {pref}: {count}")
    

    print(f"\nSaving user profile combinations...")
    with open('user_profile_combinations.json', 'w', encoding='utf-8') as f:
        json.dump({
            'statistics': stats,
            'user_profiles': user_profile_combinations
        }, f, indent=2, ensure_ascii=False)
    

if __name__ == "__main__":
    main() 