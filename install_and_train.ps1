$ErrorActionPreference = "Stop"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python generate_dataset.py --rows 20000 --output data/activity_health_dataset.csv
python train.py --input data/activity_health_dataset.csv --output models
python -m pytest
