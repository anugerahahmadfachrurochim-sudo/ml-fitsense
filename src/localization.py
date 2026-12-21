"""Bilingual message catalog for ML responses and mobile/backend contracts."""

from .config import DEFAULT_LOCALE, SUPPORTED_LOCALES

MESSAGES = {
    "id": {
        "screening_only": "Hasil ini hanya skrining edukasional, bukan diagnosis.",
        "insufficient_data": "Data belum cukup untuk membuat prediksi yang andal.",
        "consult": "Konsultasikan hasil dengan tenaga kesehatan.",
        "emergency": "Segera hubungi layanan darurat bila gejala berat atau memburuk.",
        "high_risk": "Ditemukan indikator yang perlu ditinjau lebih lanjut.",
        "normal_range": "Indikator berada dalam rentang referensi umum.",
        "organ_inferred": "Sistem organ disimpulkan dari data yang Anda laporkan, bukan pemeriksaan langsung.",
        "not_medical_device": "Aplikasi ini bukan alat medis dan tidak menggantikan pemeriksaan dokter.",
        "rec_intensity_high": "Intensitas tinggi. Cukupi hidrasi, hentikan bila nyeri dada atau sesak, dan lakukan pendinginan.",
        "rec_intensity_moderate": "Intensitas sedang. Pertahankan ritme dan tambah durasi secara bertahap.",
        "rec_intensity_low": "Intensitas ringan. Tingkatkan durasi perlahan sesuai kemampuan.",
        "rec_recovery": "Prioritaskan tidur, rehidrasi, dan hari pemulihan setelah sesi berat.",
        "rec_cardio": "Pantau tekanan darah dan detak jantung; konsultasi bila menetap tinggi.",
        "rec_metabolic": "Periksa gula darah dan HbA1c dengan tenaga kesehatan bila berulang tinggi.",
        "rec_symptoms": "Gejala yang Anda laporkan perlu ditinjau tenaga kesehatan.",
        "rec_sleep": "Tidur kurang dari 7 jam dapat menurunkan performa dan pemulihan.",
        "rec_medical_review": "Jadwalkan pemeriksaan medis untuk validasi hasil skrining ini.",
        "rec_gym_recovery": "Beri jeda antar set dan istirahatkan kelompok otot yang sama minimal 48 jam.",
        "rec_fitness_mix": "Campur kekuatan dan kardio, lalu berhenti bila sesak napas atau nyeri dada.",
        "bmi_underweight": "Berat badan kurang",
        "bmi_ideal": "Berat badan ideal",
        "bmi_overweight": "Berat badan berlebih",
        "bmi_obese": "Obesitas",
        "risk_low": "Rendah",
        "risk_moderate": "Sedang",
        "risk_high": "Tinggi",
        "intensity_low": "Ringan",
        "intensity_moderate": "Sedang",
        "intensity_high": "Tinggi",
        "status_signal": "Ada sinyal yang perlu ditinjau",
        "status_reference": "Tidak ada sinyal dari data yang dilaporkan",
        "status_insufficient": "Data belum cukup",
    },
    "en": {
        "screening_only": "This result is educational screening, not a diagnosis.",
        "insufficient_data": "There is not enough data for a reliable prediction.",
        "consult": "Discuss these results with a qualified healthcare professional.",
        "emergency": "Seek emergency help if symptoms are severe or worsening.",
        "high_risk": "Indicators were found that need further review.",
        "normal_range": "The indicator is within a general reference range.",
        "organ_inferred": "Organ systems are inferred from the data you reported, not directly examined.",
        "not_medical_device": "This app is not a medical device and does not replace a professional examination.",
        "rec_intensity_high": "High intensity. Hydrate, stop on chest pain or breathlessness, and cool down.",
        "rec_intensity_moderate": "Moderate intensity. Keep the rhythm and increase duration gradually.",
        "rec_intensity_low": "Light intensity. Increase duration slowly as tolerated.",
        "rec_recovery": "Prioritize sleep, rehydration, and a recovery day after hard sessions.",
        "rec_cardio": "Monitor blood pressure and heart rate; seek care if persistently high.",
        "rec_metabolic": "Have glucose and HbA1c checked by a clinician if repeatedly high.",
        "rec_symptoms": "The symptoms you reported should be reviewed by a clinician.",
        "rec_sleep": "Sleeping under 7 hours can reduce performance and recovery.",
        "rec_medical_review": "Schedule a medical review to validate this screening result.",
        "rec_gym_recovery": "Rest between sets and give the same muscle group at least 48 hours to recover.",
        "rec_fitness_mix": "Mix strength and cardio, and stop if you feel breathless or chest pain.",
        "bmi_underweight": "Underweight",
        "bmi_ideal": "Healthy weight",
        "bmi_overweight": "Overweight",
        "bmi_obese": "Obese",
        "risk_low": "Low",
        "risk_moderate": "Moderate",
        "risk_high": "High",
        "intensity_low": "Light",
        "intensity_moderate": "Moderate",
        "intensity_high": "Vigorous",
        "status_signal": "Signal needs review",
        "status_reference": "No signal from reported data",
        "status_insufficient": "Insufficient data",
    },
}

assert set(MESSAGES) == set(SUPPORTED_LOCALES)


def normalize_locale(locale: str | None) -> str:
    if not locale:
        return DEFAULT_LOCALE
    code = locale.strip().lower().replace("_", "-").split("-")[0]
    return code if code in SUPPORTED_LOCALES else DEFAULT_LOCALE


def message(key: str, locale: str = DEFAULT_LOCALE) -> str:
    catalog = MESSAGES[normalize_locale(locale)]
    return catalog.get(key, key)


def bilingual(key: str) -> dict[str, str]:
    """Return the same message in both supported languages."""
    return {locale: message(key, locale) for locale in SUPPORTED_LOCALES}
