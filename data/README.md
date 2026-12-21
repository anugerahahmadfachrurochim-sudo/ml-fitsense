# Datasets

| File | Status | Purpose |
| --- | --- | --- |
| `activity_health_dataset.csv` | **Valid** (20,000 rows, 49 columns, no nulls or duplicates) | Training set for the six models. Checked by `src.data.data_schema.validate_dataset`. |
| `legacy/activity_dataset.csv` | Legacy, **invalid** for the current schema | Predates the 52-feature observation schema. Kept for reference only; do not train on it. |

Regenerate the bootstrap dataset:

```powershell
python generate_dataset.py --rows 20000 --output data/activity_health_dataset.csv
```

Build a dataset from real app exports (the mobile "Export data" bundles):

```powershell
python build_dataset_from_export.py <export-folder-or-json> --output data/real_dataset.csv
```

Every row the export builder writes contains only values that were actually
recorded; missing features are reported instead of invented.
