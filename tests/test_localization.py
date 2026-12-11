from src.config import SUPPORTED_LOCALES
from src.localization import bilingual, message, normalize_locale


def test_messages_are_available_in_indonesian_and_english():
    assert message("screening_only", "id") != message("screening_only", "en")
    assert bilingual("consult").keys() == set(SUPPORTED_LOCALES)


def test_locale_tags_are_normalized():
    assert normalize_locale("en-US") == "en"
    assert normalize_locale("id_ID") == "id"
    assert normalize_locale("fr") == "id"
    assert normalize_locale(None) == "id"


def test_every_catalog_entry_is_translated_in_both_locales():
    from src.localization import MESSAGES

    for key in MESSAGES["id"]:
        assert key in MESSAGES["en"], f"missing English translation for {key}"
        assert MESSAGES["id"][key] != MESSAGES["en"][key], (
            f"untranslated key {key}"
        )
