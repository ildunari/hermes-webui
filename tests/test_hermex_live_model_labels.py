"""Regression coverage for model labels consumed by native Hermex clients."""

from api import config


def test_live_model_entries_keep_stable_provider_ids_and_friendly_labels():
    entries = config._format_live_model_entries(
        "openai-codex",
        ["gpt-daybreak-blue-latest", "gpt-5.6-sol"],
    )

    assert entries == [
        {
            "id": "@openai-codex:gpt-daybreak-blue-latest",
            "label": "Daybreak Blue",
            "supports_fast_tier": True,
        },
        {
            "id": "@openai-codex:gpt-5.6-sol",
            "label": "GPT 5.6 Sol",
            "supports_fast_tier": True,
        },
    ]


def test_gemini_effort_routes_keep_their_wire_id_but_hide_the_effort_suffix():
    entries = config._format_live_model_entries(
        "vibeproxy",
        [
            "gemini-3.1-pro-low",
            "gemini-3.6-flash-high",
            "gemini-3.7-flash-high",
        ],
    )

    assert entries == [
        {
            "id": "@vibeproxy:gemini-3.1-pro-low",
            "label": "Gemini 3.1 Pro",
        },
        {
            "id": "@vibeproxy:gemini-3.6-flash-high",
            "label": "Gemini 3.6 Flash",
        },
        {
            "id": "@vibeproxy:gemini-3.7-flash-high",
            "label": "Gemini 3.7 Flash",
        },
    ]


def test_display_only_alias_cleanup_does_not_hide_unrelated_latest_tokens():
    assert config._prettify_model_label("gpt-daybreak-blue-latest") == "Daybreak Blue"
    assert config._prettify_model_label("vendor-latest") == "Vendor Latest"


def test_live_model_entries_preserve_ollama_size_labels():
    assert config._format_live_model_entries("ollama", ["qwen3:8b"]) == [
        {"id": "qwen3:8b", "label": "Qwen3 (8B)"}
    ]
