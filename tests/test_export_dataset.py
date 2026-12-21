from build_dataset_from_export import export_rows, profile_fields


def test_profile_fields_map_an_exported_profile():
    fields = profile_fields(
        {
            "heightCm": 170,
            "weightKg": 65,
            "gender": "male",
            "birthDate": "2000-01-01",
        }
    )

    assert fields["height_cm"] == 170
    assert fields["body_weight_kg"] == 65
    assert fields["sex"] == "male"
    assert fields["age_years"] >= 0


def test_export_rows_only_keep_recorded_values():
    export = {
        "sections": {
            "profile": {"heightCm": 170, "weightKg": 65, "gender": "female"},
            "activity": {
                "activities": [
                    {
                        "kind": "running",
                        "durationMinutes": 30,
                        "calories": 250,
                        "averageHeartRate": 150,
                        "startedAt": "2026-12-20T08:00:00Z",
                    },
                    {"kind": "walking", "durationMinutes": 10},
                ]
            },
            "serverData": {
                "health_summary": {
                    "data": {"averageHeartRate": 78, "restingHeartRate": 60}
                },
                "body_metrics": {
                    "data": [
                        {"weightKg": 64.5, "measuredAt": "2026-12-20T07:00:00Z"}
                    ]
                },
            },
        }
    }

    rows = export_rows(export)

    assert len(rows) == 4
    assert rows[0]["activity_kind"] == "running"
    assert rows[0]["height_cm"] == 170
    assert "calories" not in rows[1]  # not invented for a row that had none
    assert rows[2]["average_heart_rate"] == 78
    assert rows[3]["body_weight_kg"] == 64.5
