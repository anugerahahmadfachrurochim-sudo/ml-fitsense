from src.localization import message


def test_messages_are_available_in_indonesian_and_english():
    assert message("screening_only", "id") != message("screening_only", "en")
