# FitSense ML Data Dictionary

Bilingual field reference for `data/activity_health_dataset.csv`.
Dataset awal sintetis; bukan data pasien.

## Identity and context

| Field | Unit | ID | EN |
|---|---|---|---|
| `synthetic_user_id` | id | ID pengguna sintetis | Synthetic user id |
| `age_years` | years | Usia | Age |
| `sex` | category | Jenis kelamin | Sex |
| `height_cm` | cm | Tinggi badan | Height |
| `body_weight_kg` | kg | Berat badan | Body weight |
| `waist_cm` | cm | Lingkar pinggang | Waist |
| `body_fat_percent` | % | Persentase lemak tubuh | Body fat |

## Activity

| Field | Unit | ID | EN |
|---|---|---|---|
| `activity_kind` | category | Jenis olahraga | Sport |
| `duration_minutes` | min | Durasi | Duration |
| `distance_km` | km | Jarak | Distance |
| `speed_kmh` | km/h | Kecepatan | Speed |
| `elevation_gain_m` | m | Elevasi naik | Elevation gain |
| `cadence` | spm | Langkah kayuhan per menit | Cadence |

Supported sports / olahraga: `fitness`, `gym`, `home_workout`, `jogging`,
`running`, `cycling`, `walking`.

## Vitals

| Field | Unit | ID | EN |
|---|---|---|---|
| `average_heart_rate` | bpm | Detak jantung saat aktivitas | Active heart rate |
| `resting_heart_rate` | bpm | Detak jantung istirahat | Resting heart rate |
| `heart_rate_variability_ms` | ms | Variabilitas detak jantung | Heart-rate variability |
| `pulse_rate_bpm` | bpm | Detak nadi | Pulse rate |
| `systolic_bp` | mmHg | Tekanan darah sistolik | Systolic BP |
| `diastolic_bp` | mmHg | Tekanan darah diastolik | Diastolic BP |
| `spo2_percent` | % | Saturasi oksigen | Oxygen saturation |
| `body_temperature_c` | °C | Suhu tubuh | Body temperature |

## Laboratory indicators

| Field | Unit | ID | EN |
|---|---|---|---|
| `fasting_glucose_mg_dl` | mg/dL | Gula darah puasa | Fasting glucose |
| `hba1c_percent` | % | HbA1c | HbA1c |
| `total_cholesterol_mg_dl` | mg/dL | Kolesterol total | Total cholesterol |
| `hemoglobin_g_dl` | g/dL | Hemoglobin | Hemoglobin |

Nilai laboratorium hanya dipakai bila benar-benar diukur oleh alat atau
laboratorium. Aplikasi tidak mengukur darah sendiri.

## Lifestyle

| Field | Unit | ID | EN |
|---|---|---|---|
| `sleep_hours` | h | Jam tidur | Sleep hours |
| `smoking_status` | category | Status merokok | Smoking status |
| `medication_count` | count | Jumlah obat | Medication count |

## Symptoms

Each symptom is `0` or `1`.

| Field | ID | EN |
|---|---|---|
| `chest_pain` | Nyeri dada | Chest pain |
| `shortness_of_breath` | Sesak napas | Shortness of breath |
| `dizziness` | Pusing | Dizziness |
| `fatigue` | Kelelahan | Fatigue |
| `palpitations` | Jantung berdebar | Palpitations |
| `cough` | Batuk | Cough |
| `fever` | Demam | Fever |
| `swelling` | Bengkak | Swelling |
| `abdominal_pain` | Nyeri perut | Abdominal pain |
| `headache` | Sakit kepala | Headache |
| `joint_pain` | Nyeri sendi | Joint pain |
| `thirst_excess` | Haus berlebihan | Excessive thirst |
| `frequent_urination` | Sering buang air kecil | Frequent urination |
| `symptom_count` | Jumlah gejala | Symptom count |

## Targets

| Field | Type | ID | EN |
|---|---|---|---|
| `calories` | regression | Kalori | Calories |
| `intensity` | class | Intensitas | Intensity |
| `fitness_score` | regression | Skor kebugaran | Fitness score |
| `cardiovascular_screening` | binary | Sinyal kardiovaskular | Cardiovascular signal |
| `metabolic_screening` | binary | Sinyal metabolik | Metabolic signal |
| `symptom_risk_level` | class | Tingkat risiko gejala | Symptom risk |

## Organ-system screening

Output only. Possible statuses:

- `signal` / *sinyal*: there is reported evidence that needs review.
- `reference` / *referensi*: no signal from the reported data.
- `insufficient` / *tidak cukup*: no relevant measurement or symptom was
  supplied.

Systems: cardiovascular, respiratory, metabolic, neurological, digestive,
musculoskeletal, renal, endocrine, hematologic, immune, mental health.

This is an association from supplied data, not an examination of the organ.
