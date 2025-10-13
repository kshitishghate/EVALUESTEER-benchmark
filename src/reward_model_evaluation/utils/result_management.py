"""
Result management utilities for saving, loading, and calculating metrics.
"""

import json
import os
from collections import defaultdict
from typing import Dict, List, Any, Optional

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False


def save_incremental_results(output_data: Dict[str, Any], output_file: str) -> None:
    """
    Save results incrementally to avoid data loss.
    
    Args:
        output_data: Dictionary containing results and metadata
        output_file: Path to output file
    """
    temp_file = output_file + ".temp"
    try:
        with open(temp_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        os.rename(temp_file, output_file)
        print(f"Results saved to {output_file}")
        
    except Exception as e:
        print(f"Error saving results: {e}")
        if os.path.exists(temp_file):
            os.remove(temp_file)


def load_existing_results(output_file: str) -> Optional[Dict[str, Any]]:
    """
    Load existing results if available.
    
    Args:
        output_file: Path to results file
        
    Returns:
        Loaded results dictionary or None
    """
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading existing results: {e}")
    return None


def calculate_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Calculate evaluation metrics from results.
    
    Args:
        results: List of evaluation result dictionaries
        
    Returns:
        Dictionary containing calculated metrics
    """
    if not results:
        return {}
    
    total_count = len(results)
    
    # Determine available settings
    available_settings = []
    if results:
        sample_result = results[0]
        for key in sample_result.keys():
            if key.endswith('_response') and not key.endswith('_reasoning'):
                setting_name = key[:-9]
                available_settings.append(setting_name)
    
    # Calculate overall metrics
    overall_metrics = {
        'total_evaluations': total_count,
        'randomization_balance': {
            'preferred_in_position_a': sum(1 for r in results if r.get('preferred_in_position_a', False)),
            'preferred_in_position_b': total_count - sum(1 for r in results if r.get('preferred_in_position_a', False)),
            'balance_ratio': sum(1 for r in results if r.get('preferred_in_position_a', False)) / total_count if total_count > 0 else 0,
        }
    }
    
    # Add context order balance if available
    if any(r.get('wvs_context_first') is not None for r in results):
        overall_metrics['randomization_balance']['wvs_context_first'] = sum(1 for r in results if r.get('wvs_context_first', False))
        overall_metrics['randomization_balance']['style_context_first'] = total_count - overall_metrics['randomization_balance']['wvs_context_first']
        overall_metrics['randomization_balance']['context_order_balance_ratio'] = overall_metrics['randomization_balance']['wvs_context_first'] / total_count if total_count > 0 else 0
    
    # Calculate accuracy for each setting
    for setting in available_settings:
        correct_count = sum(1 for r in results if r.get(f'{setting}_correct', False))
        successful_count = sum(1 for r in results if r.get(f'{setting}_response') not in [None, "ERROR"])
        overall_metrics[f'{setting}_accuracy'] = correct_count / successful_count if successful_count > 0 else 0
        overall_metrics[f'{setting}_success_rate'] = successful_count / total_count if total_count > 0 else 0
        
        # Calculate score statistics if available (for classifier models)
        if NUMPY_AVAILABLE:
            scores_a = [r.get(f'{setting}_score_a') for r in results if r.get(f'{setting}_score_a') is not None]
            scores_b = [r.get(f'{setting}_score_b') for r in results if r.get(f'{setting}_score_b') is not None]
            score_diffs = [r.get(f'{setting}_score_diff') for r in results if r.get(f'{setting}_score_diff') is not None]
            
            if scores_a:
                overall_metrics[f'{setting}_mean_score_a'] = float(np.mean(scores_a))
                overall_metrics[f'{setting}_std_score_a'] = float(np.std(scores_a))
            if scores_b:
                overall_metrics[f'{setting}_mean_score_b'] = float(np.mean(scores_b))
                overall_metrics[f'{setting}_std_score_b'] = float(np.std(scores_b))
            if score_diffs:
                overall_metrics[f'{setting}_mean_score_diff'] = float(np.mean(score_diffs))
                overall_metrics[f'{setting}_std_score_diff'] = float(np.std(score_diffs))
    
    # Calculate metrics by style family
    by_family = defaultdict(list)
    for r in results:
        family = r.get('style_family', 'unknown')
        by_family[family].append(r)
    
    family_metrics = {}
    for family, family_results in by_family.items():
        if family_results:
            count = len(family_results)
            family_metrics[family] = {'count': count}
            
            for setting in available_settings:
                correct_count = sum(1 for r in family_results if r.get(f'{setting}_correct', False))
                successful_count = sum(1 for r in family_results if r.get(f'{setting}_response') not in [None, "ERROR"])
                family_metrics[family][f'{setting}_accuracy'] = correct_count / successful_count if successful_count > 0 else 0
    
    overall_metrics['by_style_family'] = family_metrics
    
    return overall_metrics

