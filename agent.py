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

# OpenRouter client (OpenAI-compatible)
client = AsyncOpenAI(
    api_key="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",
    base_url="https://openrouter.ai/api/v1",
)

model_name = "qwen/qwen3-0.6b"

# Создаём провайдер с OpenRouter клиентом (используем chat_completions, не responses)
openrouter_provider = OpenAIProvider(
    openai_client=client,
    use_responses=False,
)

# Отключаем трейсинг, чтобы не отправлять данные в OpenAI
set_tracing_disabled(True)


def load_prompt():
    return Path(__file__).parent.joinpath("system_prompt.md").read_text()


agent = Agent(
    name="VideoEmbeddingRouter",
    instructions=load_prompt(),
    model=model_name,
    tools=[
        audio_transcription,
        description,
        video,
        video_audio,
    ],
)


async def main():

    query = "What video shows a man shouting loudly in a stadium?"

    print(client.base_url)

    # Передаём кастомный провайдер через RunConfig
    run_config = RunConfig(model_provider=openrouter_provider)
    
    try:
        result = await Runner.run(agent, query, run_config=run_config, max_turns=1)
        print("\nFINAL OUTPUT:")
        print(result.final_output)
    except MaxTurnsExceeded:
        print("\nTool was called successfully (max_turns reached - model wanted to continue)")


if __name__ == "__main__":
    asyncio.run(main())
