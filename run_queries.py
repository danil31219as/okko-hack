"""
Test queries for VideoEmbeddingRouter agent.
"""
import asyncio
from pathlib import Path

from agents import Agent, Runner, RunConfig, OpenAIProvider, set_tracing_disabled
from agents.exceptions import MaxTurnsExceeded
from openai import AsyncOpenAI

from tools import (
    audio_transcription,
    description,
    video,
    video_audio,
)

# Массив тестовых запросов с ожидаемым результатом
test_queries = [
    # ============ audio_transcription tests ============
    # Диалоги, цитаты, разговорная речь - то что люди ГОВОРЯТ
    {
        "query": "Find where someone says hello how are you",
        "expected_tool": "audio_transcription",
        "expected_normalized": "hello how are you",
    },
    {
        "query": "В каком видео говорят привет как дела?",
        "expected_tool": "audio_transcription",
        "expected_normalized": "hello how are you",
    },
    {
        "query": "Show me where they say we need to leave immediately",
        "expected_tool": "audio_transcription",
        "expected_normalized": "we need to leave immediately",
    },
    {
        "query": "Найди момент где говорят я люблю тебя",
        "expected_tool": "audio_transcription",
        "expected_normalized": "I love you",
    },
    {
        "query": "Где в фильме говорят добро пожаловать?",
        "expected_tool": "audio_transcription",
        "expected_normalized": "welcome",
    },
    {
        "query": "Find the scene where someone says goodbye everyone",
        "expected_tool": "audio_transcription",
        "expected_normalized": "goodbye everyone",
    },

    # ============ video tests ============
    # Визуальное описание сцен, объектов, действий
    {
        "query": "Show me a video with a red car driving fast",
        "expected_tool": "video",
        "expected_normalized": "red car driving fast",
    },
    {
        "query": "Найди видео где собака бежит по парку",
        "expected_tool": "video",
        "expected_normalized": "dog running in the park",
    },
    {
        "query": "Which video has a person wearing a blue jacket?",
        "expected_tool": "video",
        "expected_normalized": "person wearing a blue jacket",
    },
    {
        "query": "В каком видео человек открывает дверь?",
        "expected_tool": "video",
        "expected_normalized": "person opening door",
    },
    {
        "query": "What video shows a dark forest at night with fog?",
        "expected_tool": "video",
        "expected_normalized": "dark forest at night with fog",
    },
    {
        "query": "Какой фильм показывает сцену на пляже на закате?",
        "expected_tool": "video",
        "expected_normalized": "beach scene at sunset",
    },
    {
        "query": "Найди видео где горы покрыты снегом",
        "expected_tool": "video",
        "expected_normalized": "mountains covered with snow",
    },
    {
        "query": "Покажи где старый замок в тумане",
        "expected_tool": "video",
        "expected_normalized": "old castle in the fog",
    },
    {
        "query": "Где кошка прыгает на стол?",
        "expected_tool": "video",
        "expected_normalized": "cat jumping on table",
    },

    # ============ video_audio tests ============
    # Звуки: пение, стрельба, взрывы, музыка, крики, звуки животных
    {
        "query": "Find where someone is singing",
        "expected_tool": "video_audio",
        "expected_normalized": "person singing",
    },
    {
        "query": "Найди где кто-то поёт",
        "expected_tool": "video_audio",
        "expected_normalized": "person singing",
    },
    {
        "query": "Где слышен звук стрельбы?",
        "expected_tool": "video_audio",
        "expected_normalized": "gunshot sound",
    },
    {
        "query": "Show me video with explosion sounds",
        "expected_tool": "video_audio",
        "expected_normalized": "explosion sound",
    },
    {
        "query": "Где слышен лай собаки?",
        "expected_tool": "video_audio",
        "expected_normalized": "dog barking",
    },
    {
        "query": "Find a video with loud explosion and fire on screen",
        "expected_tool": "video_audio",
        "expected_normalized": "loud explosion and fire on screen",
    },
    {
        "query": "Найди видео где играет весёлая музыка и люди танцуют",
        "expected_tool": "video_audio",
        "expected_normalized": "cheerful music playing and people dancing",
    },
    {
        "query": "Где громкий крик и человек убегает?",
        "expected_tool": "video_audio",
        "expected_normalized": "loud scream and person running away",
    },
    {
        "query": "Show me video with dramatic music and sunset view",
        "expected_tool": "video_audio",
        "expected_normalized": "dramatic music and sunset view",
    },
    {
        "query": "Where is there a scene with people talking in a crowded restaurant?",
        "expected_tool": "video_audio",
        "expected_normalized": "people talking in crowded restaurant",
    },
    {
        "query": "Найди где играет громкая музыка",
        "expected_tool": "video_audio",
        "expected_normalized": "loud music playing",
    },
    {
        "query": "Где слышен звук дождя?",
        "expected_tool": "video_audio",
        "expected_normalized": "rain sound",
    },

    # ============ Typo correction tests ============
    {
        "query": "Whaat videoo shows a dog runing on the beeach?",
        "expected_tool": "video",
        "expected_normalized": "dog running on the beach",
    },
    {
        "query": "Найди видио где кта скачет",
        "expected_tool": "video",
        "expected_normalized": "cat jumping",
    },
]


# OpenRouter client
client = AsyncOpenAI(
    api_key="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",
    base_url="https://openrouter.ai/api/v1",
)

openrouter_provider = OpenAIProvider(
    openai_client=client,
    use_responses=False,
)

set_tracing_disabled(True)


def load_prompt():
    return Path(__file__).parent.joinpath("system_prompt.md").read_text()


agent = Agent(
    name="VideoEmbeddingRouter",
    instructions=load_prompt(),
    model="qwen/qwen3-0.6b",
    tools=[
        audio_transcription,
        description,
        video,
        video_audio,
    ],
)


async def run():
    """Проходит по всем тестовым запросам и вызывает агента."""
    run_config = RunConfig(model_provider=openrouter_provider)

    for i, test in enumerate(test_queries, 1):
        print("=" * 60)
        print(f"Test {i}/{len(test_queries)}")
        print(f"Query: {test['query']}")
        print(f"Expected tool: {test['expected_tool']}")
        print(f"Expected normalized: {test['expected_normalized']}")
        print("-" * 40)

        try:
            result = await Runner.run(agent, test["query"], run_config=run_config, max_turns=1)
            print(f"Result: {result.final_output}")
        except MaxTurnsExceeded:
            print("Tool called successfully")
        
        print("=" * 60)
        print()


if __name__ == "__main__":
    asyncio.run(run())
