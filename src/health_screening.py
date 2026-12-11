from dataclasses import dataclass
from .localization import message


@dataclass(frozen=True)
class HealthScreening:
    bmi: float
    bmi_category: str
    ideal_weight_min_kg: float
    ideal_weight_max_kg: float
    cardiovascular_flag: bool
    metabolic_flag: bool
    symptom_risk: str
    organ_systems: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self, locale: str = "id") -> dict:
        return {
            "bmi": round(self.bmi, 2),
            "bmiCategory": self.bmi_category,
            "idealWeightKg": {
                "min": round(self.ideal_weight_min_kg, 1),
                "max": round(self.ideal_weight_max_kg, 1),
            },
            "cardiovascularFlag": self.cardiovascular_flag,
            "metabolicFlag": self.metabolic_flag,
            "symptomRisk": self.symptom_risk,
            "organSystemsReviewed": list(self.organ_systems),
            "warnings": [message("screening_only", locale), *self.warnings],
        }


def screen_health(activity: dict, locale: str = "id") -> HealthScreening:
    height_m = float(activity["height_cm"]) / 100
    weight = float(activity["body_weight_kg"])
    bmi = weight / (height_m * height_m)
    category = "underweight" if bmi < 18.5 else "overweight" if bmi >= 25 else "reference"
    return HealthScreening(
        bmi=bmi,
        bmi_category=category,
        ideal_weight_min_kg=18.5 * height_m * height_m,
        ideal_weight_max_kg=24.9 * height_m * height_m,
        cardiovascular_flag=(
            float(activity["systolic_bp"]) >= 140
            or float(activity["diastolic_bp"]) >= 90
            or float(activity["resting_heart_rate"]) >= 100
        ),
        metabolic_flag=(
            float(activity["fasting_glucose_mg_dl"]) >= 126
            or float(activity["hba1c_percent"]) >= 6.5
        ),
        symptom_risk=str(activity.get("symptom_risk_level", "unknown")),
        organ_systems=(
            "cardiovascular", "respiratory", "metabolic", "neurological",
            "digestive", "musculoskeletal", "renal", "endocrine",
        ),
        warnings=(message("consult", locale),),
    )
