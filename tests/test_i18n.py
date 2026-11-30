"""Unit tests for ``src.i18n``."""

from __future__ import annotations

import string

import pytest

from src.i18n import DEFAULT_LANGUAGE, LANGUAGES, TRANSLATIONS, translate


def _placeholders(template: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


def test_every_language_has_translations():
    assert set(TRANSLATIONS) == set(LANGUAGES)
    assert DEFAULT_LANGUAGE == "en"


@pytest.mark.parametrize("language", sorted(LANGUAGES))
def test_languages_have_the_same_keys_and_placeholders(language):
    english = TRANSLATIONS["en"]
    assert set(TRANSLATIONS[language]) == set(english)
    for key, template in TRANSLATIONS[language].items():
        assert _placeholders(template) == _placeholders(english[key]), key


def test_translate_formats_arguments():
    assert translate("en", "saved_results", count=3) == "Saved results: 3"
    assert translate("he", "saved_results", count=3) == "תוצאות שמורות: 3"


def test_unknown_language_falls_back_to_english():
    assert translate("xx", "start_over") == "Start over"
