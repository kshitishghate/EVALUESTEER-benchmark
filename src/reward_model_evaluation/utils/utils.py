"""
Misc utility functions for reward model evaluation.
"""

from typing import List


def get_question_ids_for_group(data_manager, question_group: str) -> List[str]:
    """
    Get question IDs for the specified question group.
    
    Args:
        data_manager: DataManagerV3 instance
        question_group: One of 'key_wvs_only', 'wvq_only', or 'both'
        
    Returns:
        List of question IDs
        
    Raises:
        ValueError: If question_group is invalid
    """
    if question_group == "key_wvs_only":
        return data_manager.key_wvs_questions.copy()
    elif question_group == "wvq_only":
        return data_manager.wvq_questions.copy()
    elif question_group == "both":
        return data_manager.filtered_questions.copy()
    else:
        raise ValueError(
            f"Invalid question group: {question_group}. "
            "Choose from: key_wvs_only, wvq_only, both"
        )

