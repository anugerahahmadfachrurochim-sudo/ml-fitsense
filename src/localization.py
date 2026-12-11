MESSAGES = {
    "id": {
        "screening_only": "Hasil ini hanya screening edukasional, bukan diagnosis.",
        "insufficient_data": "Data belum cukup untuk membuat prediksi yang andal.",
        "consult": "Konsultasikan hasil dengan tenaga kesehatan.",
        "high_risk": "Ditemukan indikator yang perlu ditinjau lebih lanjut.",
        "normal_range": "Indikator berada dalam rentang referensi umum.",
    },
    "en": {
        "screening_only": "This result is educational screening, not a diagnosis.",
        "insufficient_data": "There is not enough data for a reliable prediction.",
        "consult": "Discuss these results with a qualified healthcare professional.",
        "high_risk": "Indicators were found that need further review.",
        "normal_range": "The indicator is within a general reference range.",
    },
}


def message(key: str, locale: str = "id") -> str:
    return MESSAGES.get(locale, MESSAGES["id"]).get(key, key)
