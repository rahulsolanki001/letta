import pytest

from letta.errors import LettaInvalidArgumentError
from letta.helpers.message_helper import convert_message_creates_to_messages, resolve_tool_return_images, translate_openai_content_to_letta
from letta.schemas.letta_message_content import Base64Image, ImageContent, TextContent, UrlImage
from letta.schemas.message import MessageCreate


@pytest.mark.asyncio
async def test_convert_message_creates_to_messages_rejects_file_image_urls():
    message = MessageCreate(
        role="user",
        content=[
            TextContent(text="describe this image"),
            ImageContent(source=UrlImage(url="file:///etc/hostname")),
        ],
    )

    with pytest.raises(LettaInvalidArgumentError, match="Unsupported image URL scheme 'file'"):
        await convert_message_creates_to_messages(
            [message],
            agent_id="agent-test",
            timezone="UTC",
            run_id="run-test",
            wrap_user_message=False,
            wrap_system_message=False,
        )


@pytest.mark.asyncio
async def test_resolve_tool_return_images_rejects_file_image_urls():
    with pytest.raises(LettaInvalidArgumentError, match="Unsupported image URL scheme 'file'"):
        await resolve_tool_return_images([ImageContent(source=UrlImage(url="file:///etc/passwd"))])


@pytest.mark.asyncio
async def test_convert_message_creates_to_messages_keeps_data_urls_supported():
    message = MessageCreate(
        role="user",
        content=[ImageContent(source=UrlImage(url="data:image/png;base64,dGVzdA=="))],
    )

    converted_messages = await convert_message_creates_to_messages(
        [message],
        agent_id="agent-test",
        timezone="UTC",
        run_id="run-test",
        wrap_user_message=False,
        wrap_system_message=False,
    )

    image_source = converted_messages[0].content[0].source
    assert isinstance(image_source, Base64Image)
    assert image_source.media_type == "image/png"
    assert image_source.data == "dGVzdA=="


def test_translate_openai_content_to_letta_passes_through_string():
    assert translate_openai_content_to_letta("hello world") == "hello world"


def test_translate_openai_content_to_letta_passes_through_text_blocks():
    content = [{"type": "text", "text": "describe this image"}]
    assert translate_openai_content_to_letta(content) == content


def test_translate_openai_content_to_letta_converts_data_url_image():
    content = [
        {"type": "text", "text": "what is in this image?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,dGVzdA=="}},
    ]

    translated = translate_openai_content_to_letta(content)

    assert translated == [
        {"type": "text", "text": "what is in this image?"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "dGVzdA=="}},
    ]

    # The translated content should now validate cleanly against MessageCreate (the original
    # 422 reported in the issue was a Pydantic validation error on the raw "image_url" block).
    message = MessageCreate(role="user", content=translated)
    assert isinstance(message.content[1], ImageContent)
    assert isinstance(message.content[1].source, Base64Image)
    assert message.content[1].source.media_type == "image/png"
    assert message.content[1].source.data == "dGVzdA=="


def test_translate_openai_content_to_letta_converts_remote_url_image():
    content = [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}]

    translated = translate_openai_content_to_letta(content)

    assert translated == [{"type": "image", "source": {"type": "url", "url": "https://example.com/cat.png"}}]

    message = MessageCreate(role="user", content=translated)
    assert isinstance(message.content[0], ImageContent)
    assert isinstance(message.content[0].source, UrlImage)
    assert message.content[0].source.url == "https://example.com/cat.png"


def test_translate_openai_content_to_letta_rejects_unsupported_url_scheme():
    content = [{"type": "image_url", "image_url": {"url": "file:///etc/hostname"}}]

    with pytest.raises(LettaInvalidArgumentError, match="Unsupported image URL scheme 'file'"):
        translate_openai_content_to_letta(content)
