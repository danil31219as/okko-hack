"""Paraphrase questions via local LLM for video search query rewriting."""

import asyncio
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI
from tqdm import tqdm

SYSTEM_PROMPT = """You are an assistant in working with the video search database. Each video in the database is stored as an English transcription of the speech on the video. Rephrase the user's query so that it is better suited for finding relevant videos. Remove the typos, translate into English. In the response, write only the request."""
INPUT_CSV = Path(__file__).resolve().parents[1] / "video-rag" / "test" / "test.csv"
OUTPUT_CSV = Path(__file__).resolve().parents[1] / "rag_inference" / "test_for_transcrib.csv"
MODEL = "default"
CONCURRENCY = 100


async def paraphrase_one(
    client: AsyncOpenAI,
    question: str,
    semaphore: asyncio.Semaphore,
    pbar: tqdm,
) -> str:
    async with semaphore:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            max_tokens=10240,
        )
        result = response.choices[0].message.content.strip()
        pbar.update(1)
        return result


async def main_async() -> None:
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="dummy")
    df = pd.read_csv(INPUT_CSV)

    semaphore = asyncio.Semaphore(CONCURRENCY)
    with tqdm(total=len(df), desc="Paraphrasing") as pbar:
        tasks = [
            paraphrase_one(client, row["question"], semaphore, pbar)
            for _, row in df.iterrows()
        ]
        paraphrased = await asyncio.gather(*tasks)

    df["paraphrased"] = paraphrased
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_CSV}")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
