from typing_extensions import TypedDict
from agents import function_tool


class Query(TypedDict):
    text: str

@function_tool
async def audio_transcription(query: Query) -> None:
    """
    Text embedding using Qwen3-Embedding-0.6B.

    Use for text audio transcription.
    This function returns nothing. Just call it once and stop.
    """
    print("CALL -> audio_transcription")

@function_tool
async def description(query: Query) -> None:
    """
    Text embedding using Qwen3-Embedding-0.6B.

    Use for text description of scene + movie name.
    This function returns nothing. Just call it once and stop.
    """
    print("="*8)
    print(query)
    print("CALL → description")
    print("="*8)


@function_tool
async def video(query: Query) -> None:
    """
    Text encoder from Qwen3-VL-2B for visual content queries.

    Use for scene description.
    This function returns nothing. Just call it once and stop.
    """
    print("="*8)
    print(query)
    print("CALL → video")
    print("="*8)


@function_tool
async def video_audio(query: Query) -> None:
    """
    Multimodal encoder from Nemotron Omni (audio + video).

    Use for audio description and video description.
    This function returns nothing. Just call it once and stop.
    """
    print("="*8)
    print(query)
    print("CALL → video_audio")
    print("="*8)
