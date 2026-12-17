import pytest

from openai_harmony import (
    ChannelConfig,
    Conversation,
    Message,
    ReasoningEffort,
    Role,
    SystemContent,
)


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"model_identity": None, "knowledge_cutoff": None},
        {"reasoning_effort": None, "channel_config": None},
        {"model_identity": "Example model", "knowledge_cutoff": "2025-02"},
        {
            "reasoning_effort": ReasoningEffort.HIGH,
            "channel_config": ChannelConfig.require_channels(["final"]),
        },
    ],
)
def test_system_content_survives_conversation_json_round_trip(fields):
    content = SystemContent(**fields)
    original = Conversation.from_messages(
        [Message.from_role_and_content(Role.SYSTEM, content)]
    )

    serialized = original.to_dict()["messages"][0]["content"][0]
    for key, value in fields.items():
        if value is None:
            assert key not in serialized

    restored = Conversation.from_json(original.to_json())
    assert restored.messages[0].content[0] == content
    assert restored.to_dict() == original.to_dict()


@pytest.mark.parametrize("fields", [{}, {"knowledge_cutoff": None}])
def test_system_content_from_dict_preserves_missing_metadata(fields):
    content = SystemContent.from_dict({"type": "system_content", **fields})

    assert content.model_identity is None
    assert content.knowledge_cutoff is None
    assert content.reasoning_effort is None
    assert content.channel_config is None
