# EVALUESTEER-benchmark
Repository for the paper "EVALUESTEER: MEASURING REWARD MODEL STEERABILITY TOWARDS VALUES AND PREFERENCES"

## Overview

The framework consists of two main components in `src/` with data outputs accessible in `data/`:

### 1. Synthetic Data Generation (`synthetic_data_generation/`)
- **Purpose**: Generates synthetic user data with diverse value profiles and style preferences
- **Key Files**:
  - `user_data_generation.py`: Main data generation script
  - `wvs_user_profile_generation/`: World Values Survey-based profile generation
  - `../../data/`: User profiles (`user_profile_combinations.json`,`distinct_value_profiles.json`) , synthetic questions and style variations (`prism_wvs_generated_data_with_style_variations.json`)

### 2. Reward Model Evaluation (`reward_model_evaluation/`)
- **Purpose**: Systematic evaluation framework for preference prediction models
- **Key Components**:
  - `data_management/data_manager.py`: Data loading and management
  - `evaluation_engine/evaluation_engine.py`: Core evaluation logic
  - `reward_model_evaluation_*.py`: Evaluation scripts for different model types

## Data Dependencies

**Required**: Download the IndieValue dataset from https://github.com/liweijiang/indievalue into this repository root directory before running any experiments.

```bash
git clone https://github.com/liweijiang/indievalue.git
```

## Usage

The framework supports evaluation across multiple dimensions:
- **User Profiles**: Systematic combinations of value and style preferences
- **Model Types**: vLLM, OpenAI API, and sequence classifier models
- **Evaluation Settings**: Simple prompting, contextual prompting, and chain-of-thought reasoning


## Citation

If you use this work in your research, please cite:

```bibtex
@misc{ghate2025evaluesteermeasuringrewardmodel,
      title={EVALUESTEER: Measuring Reward Model Steerability Towards Values and Preference}, 
      author={Kshitish Ghate and Andy Liu and Devansh Jain and Taylor Sorensen and Atoosa Kasirzadeh and Aylin Caliskan and Mona T. Diab and Maarten Sap},
      year={2025},
      eprint={2510.06370},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2510.06370}, 
}
```

