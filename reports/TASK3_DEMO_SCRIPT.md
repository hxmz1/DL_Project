# TASK 3 - 5 to 10 Minute Demo

Part 1: Pipeline Execution (2-3 min)
cd C:\Users\Asus\Desktop\DL_Project

# 1. Show config
type configs\params.yaml

# 2. Show raw data
dir data\raw\

# 3. Run pipeline (ONE COMMAND)
python -m src.pipeline.run_pipeline

# 4. Show outputs
dir reports\
type reports\pipeline_summary.json

Part 2: Controlled Quality Test Failure (2-3 min)
# 5. Run all tests
python -m pytest -q

# 6. Show corrupted fixture
type tests\fixtures\kaggle_corrupted.csv

# 7. Run the deliberately failing test
python -m pytest -q tests\test_data_quality.py -k "corrupted"

# 8. Show validation catches it programmatically
python -c "
import pandas as pd
from src.validation.data_quality import validate_kaggle_dataframe
df = pd.read_csv('tests/fixtures/kaggle_corrupted.csv')
config = {'kaggle': {'required_columns': ['ID','Resume_str','Resume_html','Category']}, 'validation': {'warn_on_missing_value_rate': 0.02, 'critical_missing_value_rate': 0.20}}
result = validate_kaggle_dataframe(df, config)
print('Status:', result['status'])
print('Errors:', result['errors'])
"
Part 3: DVC + Fusion Architecture (3-4 min)
# 9. DVC reproducibility
dvc repro
dvc status

# 10. Show exploratory alignment report (NOT ground truth)
type reports\multimodal_alignment_report.md

# 11. Show fusion architecture proposal
type reports\fusion_architecture_proposal.md

# 12. Show fusion strategy recommendation
type reports\fusion_strategy_recommendation.md
