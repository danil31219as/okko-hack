# import os
# import json
# from transformers import pipeline
# from tqdm import tqdm

# AUDIO_DIR = "/home/jovyan/rag2/video-rag/audio"
# OUTPUT_FILE = "transcriptions.json"

# pipe = pipeline(
#     "automatic-speech-recognition",
#     model="openai/whisper-large-v3-turbo",
#     device="cuda:0"
# )

# results = []
# batch_size = 16
# files = os.listdir(AUDIO_DIR)

# for i in tqdm(range(0, len(files), batch_size), desc="Transcribing audio"):
#     paths = [os.path.join(AUDIO_DIR, files[j]) for j in range(i, i+batch_size)]
    
#     print(f"Processing: {paths}")

#     result = pipe(
#         paths,
#         return_timestamps=True
#     )

#     results.append({
#         "file": files[i],
#         "text": result["text"],
#         "chunks": result.get("chunks", [])
#     })

# with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
#     json.dump(results, f, ensure_ascii=False, indent=2)

# print("Done!")
import os
import json
import argparse
from tqdm import tqdm
from faster_whisper import WhisperModel, BatchedInferencePipeline


AUDIO_DIR = "/home/jovyan/rag2/video-rag/audio"


def parse_args():
    parser = argparse.ArgumentParser(description="Транскрибация аудио через Whisper")
    parser.add_argument("--output", "-o", type=str, default="transcriptions.json", help="Имя файла для сохранения результатов")
    parser.add_argument("--first", type=int, default=0, help="Индекс первого обрабатываемого файла (включительно)")
    parser.add_argument("--last", type=int, default=None, help="Индекс последнего обрабатываемого файла (включительно). По умолчанию — все до конца")
    return parser.parse_args()


def main():
    args = parse_args()

    # загрузка модели (GPU задаётся через CUDA_VISIBLE_DEVICES)
    model = WhisperModel(
        "large-v3-turbo",
        device="cuda",
        compute_type="float16"  # быстрее на GPU
    )

    results = []

    all_files = sorted(os.listdir(AUDIO_DIR))
    last_idx = args.last if args.last is not None else len(all_files) - 1
    files = all_files[args.first : last_idx]

    if not files:
        print(f"Нет файлов в диапазоне [{args.first}, {last_idx}]")
        return

    print(f"Обработка файлов {args.first}–{last_idx} ({len(files)} файлов), вывод: {args.output}")

    for file in tqdm(files, desc="Transcribing audio"):
        path = os.path.join(AUDIO_DIR, file)

        if not os.path.isfile(path):
            continue

        print(f"Processing: {file}")

        segments, info = model.transcribe(
            path,
            beam_size=5,
            condition_on_previous_text=True,
            vad_filter=False,
            # batch_size=1,
            # vad_parameters=dict(min_silence_duration_ms=100)
        )

        chunks = []
        full_text = []

        for seg in segments:
            text = seg.text.strip()

            chunks.append({
                "start": seg.start,
                "end": seg.end,
                "text": text
            })

            full_text.append(text)

        results.append({
            "file": file,
            "text": " ".join(full_text),
            "chunks": chunks
        })


    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("Done!")


if __name__ == "__main__":
    main()