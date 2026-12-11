"""Bilingual (Indonesian/English) message catalog for ML results.

Keys are locale-neutral and stable so backend and mobile can reuse them.
Missing keys fall back to the key itself, which is explicit but never a
silently wrong translation.
"""

SUPPORTED_LOCALES = ("id", "en")

MESSAGES = {
    "id": {
        # Core
        "screening_only": "Hasil ini hanya skrining edukasional, bukan diagnosis.",
        "insufficient_data": "Data belum cukup untuk membuat prediksi yang andal.",
        "consult": "Konsultasikan hasil dengan tenaga kesehatan.",
        "high_risk": "Ditemukan indikator yang perlu ditinjau lebih lanjut.",
        "normal_range": "Indikator berada dalam rentang referensi umum.",
        "not_measured": "Belum diukur",
        "emergency": "Segera hubungi layanan darurat bila gejala berat atau memburuk.",
        # BMI
        "bmi_underweight": "Berat badan kurang",
        "bmi_ideal": "Berat badan ideal",
        "bmi_overweight": "Berat badan berlebih",
        "bmi_obese": "Obesitas",
        "bmi_unknown": "Belum ada data",
        # Blood pressure
        "bp_hypotension": "Tekanan darah rendah",
        "bp_normal": "Normal",
        "bp_elevated": "Sedikit tinggi",
        "bp_stage_1": "Hipertensi tahap 1",
        "bp_stage_2": "Hipertensi tahap 2",
        "bp_crisis": "Krisis hipertensi",
        "bp_unknown": "Belum ada data",
        # Heart rate / pulse
        "hr_low": "Denyut rendah",
        "hr_normal": "Normal",
        "hr_elevated": "Meningkat",
        "hr_high": "Tinggi",
        "hr_unknown": "Belum ada data",
        # Glucose
        "glucose_low": "Gula darah rendah",
        "glucose_normal": "Normal",
        "glucose_prediabetes": "Prediabetes",
        "glucose_high": "Tinggi",
        "glucose_very_high": "Sangat tinggi",
        "glucose_unknown": "Belum ada data",
        # HbA1c
        "hba1c_normal": "Normal",
        "hba1c_prediabetes": "Prediabetes",
        "hba1c_high": "Tinggi",
        "hba1c_very_high": "Sangat tinggi",
        # Oxygen
        "spo2_critical": "Kritis",
        "spo2_low": "Rendah",
        "spo2_borderline": "Batas bawah",
        "spo2_normal": "Normal",
        "spo2_unknown": "Belum ada data",
        # Temperature
        "temp_low": "Suhu rendah",
        "temp_normal": "Normal",
        "temp_fever": "Demam",
        "temp_high_fever": "Demam tinggi",
        "temp_critical": "Kritis",
        "temp_unknown": "Belum ada data",
        # Cholesterol
        "cholesterol_desirable": "Ideal",
        "cholesterol_borderline": "Batas tinggi",
        "cholesterol_high": "Tinggi",
        # Hemoglobin
        "hemoglobin_low": "Rendah",
        "hemoglobin_normal": "Normal",
        "hemoglobin_high": "Tinggi",
        # Organ systems
        "system_cardiovascular": "Kardiovaskular",
        "system_respiratory": "Pernapasan",
        "system_nervous": "Saraf",
        "system_digestive": "Pencernaan",
        "system_musculoskeletal": "Muskuloskeletal",
        "system_skin": "Kulit",
        "system_urinary": "Urinaria",
        "system_endocrine": "Endokrin",
        "system_immune": "Imun",
        "system_mental": "Kesehatan mental",
        "system_eyes_ears": "Mata & telinga",
        "system_reproductive": "Reproduksi",
        # Explanations
        "explanation_bmi_reference_bands": "BMI dihitung dari tinggi dan berat badan dengan rentang referensi WHO.",
        "explanation_vital_reference_bands": "Tanda vital dibandingkan dengan rentang referensi umum.",
        "explanation_symptom_system_mapping": "Gejala dipetakan ke sistem tubuh yang terkait.",
        "explanation_deterministic_rules": "Hasil berasal dari aturan deterministik yang dapat ditelusuri.",
        # Limitations
        "limitation_screening_not_diagnosis": "Ini skrining, bukan diagnosis medis.",
        "limitation_organ_systems_inferred": "Sistem organ disimpulkan dari data yang Anda berikan, bukan pemeriksaan langsung.",
        "limitation_user_supplied_data": "Kualitas hasil bergantung pada data yang dimasukkan.",
        "limitation_ml_not_validated_medical": "Model ML medis belum divalidasi secara independen.",
        "limitation_stale_data": "Data sudah lama dan mungkin tidak mewakili kondisi saat ini.",
        # Safety flags
        "safety_emergency_red_flag": "Terdapat tanda bahaya yang memerlukan bantuan darurat.",
        "safety_urgent_consultation": "Disarankan konsultasi segera dengan tenaga kesehatan.",
        "safety_mental_health_support": "Pertimbangkan dukungan kesehatan mental profesional.",
    },
    "en": {
        # Core
        "screening_only": "This result is educational screening, not a diagnosis.",
        "insufficient_data": "There is not enough data for a reliable prediction.",
        "consult": "Discuss these results with a qualified healthcare professional.",
        "high_risk": "Indicators were found that need further review.",
        "normal_range": "The indicator is within a general reference range.",
        "not_measured": "Not measured",
        "emergency": "Seek emergency help now if symptoms are severe or worsening.",
        # BMI
        "bmi_underweight": "Underweight",
        "bmi_ideal": "Healthy weight",
        "bmi_overweight": "Overweight",
        "bmi_obese": "Obese",
        "bmi_unknown": "No data yet",
        # Blood pressure
        "bp_hypotension": "Low blood pressure",
        "bp_normal": "Normal",
        "bp_elevated": "Elevated",
        "bp_stage_1": "Hypertension stage 1",
        "bp_stage_2": "Hypertension stage 2",
        "bp_crisis": "Hypertensive crisis",
        "bp_unknown": "No data yet",
        # Heart rate / pulse
        "hr_low": "Low heart rate",
        "hr_normal": "Normal",
        "hr_elevated": "Elevated",
        "hr_high": "High",
        "hr_unknown": "No data yet",
        # Glucose
        "glucose_low": "Low blood glucose",
        "glucose_normal": "Normal",
        "glucose_prediabetes": "Prediabetes",
        "glucose_high": "High",
        "glucose_very_high": "Very high",
        "glucose_unknown": "No data yet",
        # HbA1c
        "hba1c_normal": "Normal",
        "hba1c_prediabetes": "Prediabetes",
        "hba1c_high": "High",
        "hba1c_very_high": "Very high",
        # Oxygen
        "spo2_critical": "Critical",
        "spo2_low": "Low",
        "spo2_borderline": "Borderline",
        "spo2_normal": "Normal",
        "spo2_unknown": "No data yet",
        # Temperature
        "temp_low": "Low temperature",
        "temp_normal": "Normal",
        "temp_fever": "Fever",
        "temp_high_fever": "High fever",
        "temp_critical": "Critical",
        "temp_unknown": "No data yet",
        # Cholesterol
        "cholesterol_desirable": "Desirable",
        "cholesterol_borderline": "Borderline high",
        "cholesterol_high": "High",
        # Hemoglobin
        "hemoglobin_low": "Low",
        "hemoglobin_normal": "Normal",
        "hemoglobin_high": "High",
        # Organ systems
        "system_cardiovascular": "Cardiovascular",
        "system_respiratory": "Respiratory",
        "system_nervous": "Nervous",
        "system_digestive": "Digestive",
        "system_musculoskeletal": "Musculoskeletal",
        "system_skin": "Skin",
        "system_urinary": "Urinary",
        "system_endocrine": "Endocrine",
        "system_immune": "Immune",
        "system_mental": "Mental health",
        "system_eyes_ears": "Eyes & ears",
        "system_reproductive": "Reproductive",
        # Explanations
        "explanation_bmi_reference_bands": "BMI is derived from height and weight using WHO reference bands.",
        "explanation_vital_reference_bands": "Vital signs are compared against general reference ranges.",
        "explanation_symptom_system_mapping": "Symptoms are mapped to the related body systems.",
        "explanation_deterministic_rules": "The result comes from traceable deterministic rules.",
        # Limitations
        "limitation_screening_not_diagnosis": "This is screening, not a medical diagnosis.",
        "limitation_organ_systems_inferred": "Organ systems are inferred from the data you provided, not directly examined.",
        "limitation_user_supplied_data": "Result quality depends on the data entered.",
        "limitation_ml_not_validated_medical": "Medical ML models have not been independently validated.",
        "limitation_stale_data": "The data is old and may not reflect the current condition.",
        # Safety flags
        "safety_emergency_red_flag": "A danger sign is present that needs emergency help.",
        "safety_urgent_consultation": "Prompt consultation with a healthcare professional is advised.",
        "safety_mental_health_support": "Consider professional mental-health support.",
    },
}


def message(key: str, locale: str = "id") -> str:
    language = locale if locale in MESSAGES else "id"
    return MESSAGES[language].get(key, key)


def message_catalog(locale: str = "id") -> dict:
    """Return a copy of one locale's catalog for API/mobile consumption."""
    language = locale if locale in MESSAGES else "id"
    return dict(MESSAGES[language])
