"""
Split videos into overlapping scenes based on audio transcription timestamps.

Each scene is at least 60 seconds long, aligned to transcription chunk boundaries.
Consecutive scene starts are offset by at least 30 seconds, also snapped to chunk starts.
When there is no speech in a region (or no audio/transcription for the video), exact 60s/30s windows are used.

Supports transcriptions from JSON (e.g. transcriptions0.json) with chunks in format
{"start": float, "end": float, "text": str} or Whisper-style {"timestamp": (start, end), "text": str}.
"""

import argparse
import json
import os
import subprocess
from typing import Any, Dict, List

import pandas as pd
from tqdm import tqdm


def get_file_hash(path: str) -> str:
    name = os.path.splitext(os.path.basename(path))[0]
    return name.split("_", 1)[1]


def get_video_duration(video_path: str) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def cut_video_segment(
    input_path: str,
    output_path: str,
    start_sec: float,
    end_sec: float,
) -> None:
    """Extract a segment [start_sec, end_sec] from video using ffmpeg (stream copy)."""
    duration = end_sec - start_sec
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "quiet",
            "-ss", str(start_sec),
            "-i", input_path,
            "-t", str(duration),
            "-c", "copy",
            output_path,
        ],
        check=True,
    )


def split_into_scenes(
    transcription: Dict,
    video_duration: float,
    min_scene_duration: float = 60.0,
    min_offset: float = 30.0,
) -> List[Dict]:
    """
    Core algorithm: split one video into overlapping scenes.

    Args:
        transcription: Whisper-style dict with 'chunks', each having
                       'timestamp': (start, end) and 'text'.
        video_duration: Total duration in seconds.
        min_scene_duration: Minimum scene length (default 60s).
        min_offset: Minimum gap between consecutive scene starts (default 30s).

    Returns:
        List of {'start', 'end', 'text'} dicts.
    """
    raw_chunks = transcription.get("chunks") or []
    boundaries: List[tuple] = []
    for c in raw_chunks:
        if "timestamp" in c:
            start, end = float(c["timestamp"][0]), float(c["timestamp"][1])
        elif "start" in c and "end" in c:
            start, end = float(c["start"]), float(c["end"])
        else:
            continue
        boundaries.append((start, end, c.get("text", "").strip()))
    boundaries.sort(key=lambda x: x[0])

    if video_duration <= min_scene_duration:
        full_text = " ".join(b[2] for b in boundaries).strip()
        return [{"start": 0.0, "end": round(video_duration, 2), "text": full_text}]

    scenes: List[Dict] = []
    current_start = 0.0

    while current_start < video_duration:
        min_end = current_start + min_scene_duration

        if min_end >= video_duration:
            scene_end = video_duration
        else:
            scene_end = min_end
            for start_b, end_b, _ in boundaries:
                if start_b < min_end <= end_b:
                    scene_end = max(scene_end, end_b)

        scene_end = min(scene_end, video_duration)

        scene_texts = [
            text for start_b, end_b, text in boundaries
            if end_b > current_start and start_b < scene_end
        ]

        scenes.append({
            "start": round(current_start, 2),
            "end": round(scene_end, 2),
            "text": " ".join(scene_texts).strip(),
        })

        if scene_end >= video_duration:
            break

        next_start_min = current_start + min_offset

        # Check if next_start_min lands inside an active chunk.
        # If so, snap to the chunk's end so we never cut mid-speech.
        # If it lands in silence, keep the exact offset for continuous coverage.
        landing_chunk_end = None
        for start_b, end_b, _ in boundaries:
            if start_b < next_start_min < end_b:
                landing_chunk_end = end_b
                break

        next_start = landing_chunk_end if landing_chunk_end is not None else next_start_min

        if next_start <= current_start:
            next_start = current_start + min_offset

        if video_duration - next_start < 1.0:
            break

        current_start = next_start

    return scenes


def load_transcriptions_from_json(path: str) -> Dict[str, Dict[str, Any]]:
    """
    Load transcriptions from a JSON file (e.g. transcriptions0.json).

    Expected format: list of objects with "file" (e.g. "audio_02578eb3.opus"),
    "text", and "chunks" (each chunk has "start", "end", "text").
    Returns dict keyed by file hash (e.g. "02578eb3") for lookup by video hash.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        return {}
    return {get_file_hash(item["file"]): item for item in data if "file" in item}


def build_audio_video_map(audio_csv: str, video_csv: str) -> Dict[str, str]:
    """Maps audio_path -> video_path for pairs that exist in both CSVs."""
    df_audio = pd.read_csv(audio_csv)
    df_video = pd.read_csv(video_csv)

    video_by_hash = {get_file_hash(p): p for p in df_video["video_path"]}
    return {
        ap: video_by_hash[get_file_hash(ap)]
        for ap in df_audio["audio_path"]
        if get_file_hash(ap) in video_by_hash
    }


def process_videos(
    transcriptions: Dict[str, Dict],
    audio_csv: str = "video-rag/audio_files.csv",
    video_csv: str = "video-rag/video_files.csv",
    video_root: str = "video-rag",
    min_scene_duration: float = 60.0,
    min_offset: float = 30.0,
    output_csv: str | None = None,
    cut_scenes: bool = False,
    scenes_dir: str = "scenes",
) -> pd.DataFrame:
    """
    Process all videos and produce a scene table.

    transcriptions can be keyed by audio_path or by file hash (e.g. from load_transcriptions_from_json).
    Videos without a matching audio/transcription are split as if the audio were silent (fixed 60s/30s windows).

    Args:
        transcriptions: {audio_path or hash: whisper_result} mapping.
        audio_csv / video_csv: CSV file paths.
        video_root: Directory that contains the video sub-folders.
        min_scene_duration: Minimum scene length (default 60s).
        min_offset: Minimum offset between scene starts (default 30s).
        output_csv: If set, save the result DataFrame to this path (CSV).
        cut_scenes: If True, cut each scene to a separate video file and add scene_path column.
        scenes_dir: Directory (relative to video_root) where scene clips are saved when cut_scenes=True.

    Returns:
        DataFrame with columns:
            video_path, audio_path, scene_idx, start, end, duration, text [, scene_path]
    """
    df_video = pd.read_csv(video_csv)
    video_paths = df_video["video_path"].tolist()

    try:
        av_map = build_audio_video_map(audio_csv, video_csv)
        video_to_audio = {v: a for a, v in av_map.items()}
    except FileNotFoundError:
        video_to_audio = {}

    rows = []
    for video_path in tqdm(video_paths, desc="Videos"):
        hash_id = get_file_hash(video_path)
        audio_path = video_to_audio.get(video_path, "")
        transcription = (
            transcriptions.get(audio_path)
            or transcriptions.get(hash_id)
            or {"text": "", "chunks": []}
        )

        full_video_path = os.path.join(video_root, video_path)
        try:
            duration = get_video_duration(full_video_path)
        except Exception as e:
            print(f"Skipping {video_path}: {e}")
            continue

        scenes = split_into_scenes(
            transcription,
            duration,
            min_scene_duration=min_scene_duration,
            min_offset=min_offset,
        )

        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        scenes_output_dir = os.path.join(video_root, scenes_dir) if not os.path.isabs(scenes_dir) else scenes_dir

        for idx, scene in enumerate(scenes):
            scene_path_val = ""
            if cut_scenes:
                scene_filename = f"{video_basename}_scene_{idx}.mp4"
                scene_full_path = os.path.join(scenes_output_dir, scene_filename)
                try:
                    cut_video_segment(
                        full_video_path,
                        scene_full_path,
                        scene["start"],
                        scene["end"],
                    )
                    scene_path_val = os.path.join(scenes_dir, scene_filename) if not os.path.isabs(scenes_dir) else scene_full_path
                except subprocess.CalledProcessError as e:
                    print(f"Failed to cut scene {idx} of {video_path}: {e}")
                    scene_path_val = ""

            row = {
                "video_path": video_path,
                "audio_path": audio_path if audio_path else "",
                "scene_idx": idx,
                "start": scene["start"],
                "end": scene["end"],
                "duration": round(scene["end"] - scene["start"], 2),
                "text": scene["text"],
                "scene_path": scene_path_val if cut_scenes else "",
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    if output_csv:
        df.to_csv(output_csv, index=False, encoding="utf-8")
        print(f"Saved {len(df)} rows to {output_csv}")
    return df


if __name__ == "__main__":
    sample = {
        "text": "demo",
        "chunks": [
            {"timestamp": (0.0, 2.6),    "text": "We should get something nice."},
            {"timestamp": (2.96, 4.08),   "text": "Agreed. What's our budget?"},
            {"timestamp": (4.6, 6.26),    "text": "I was thinking around $50."},
            {"timestamp": (6.72, 9.58),   "text": "That works."},
            {"timestamp": (10.08, 11.78), "text": "Like kitchen stuff?"},
            {"timestamp": (25.0, 33.0),   "text": "Let's check the store online."},
            {"timestamp": (35.0, 38.5),   "text": "Sure, here's the link."},
            {"timestamp": (110.0, 115.0), "text": "Great, let's order it now."},
            {"timestamp": (130.0, 136.0), "text": "Done. Delivery in 3 days."},
            {"timestamp": (150.0, 155.0), "text": "Perfect timing for the wedding."},
        ],
    }

    print("=== Demo: 180s video with speech chunks ===\n")
    scenes = split_into_scenes(sample, video_duration=180.0)
    for i, s in enumerate(scenes):
        print(f"Scene {i}: [{s['start']:7.2f} – {s['end']:7.2f}]  ({s['end']-s['start']:.1f}s)")
        print(f"  text: {s['text'][:120]}")
        print()

    print("=== Demo: 180s video, NO speech (silence) ===\n")
    for i, s in enumerate(split_into_scenes({"chunks": []}, video_duration=180.0)):
        print(f"Scene {i}: [{s['start']:7.2f} – {s['end']:7.2f}]  ({s['end']-s['start']:.1f}s)")

    print("\n=== Demo: short video (45s) ===\n")
    short = {"chunks": [{"timestamp": (5.0, 10.0), "text": "Hello world."}]}
    for i, s in enumerate(split_into_scenes(short, video_duration=45.0)):
        print(f"Scene {i}: [{s['start']:7.2f} – {s['end']:7.2f}]  text='{s['text']}'")

    # CLI: run with --transcriptions and --output to process and save
    parser = argparse.ArgumentParser(description="Split videos by transcription scenes")
    parser.add_argument("--transcriptions", "-t", type=str, default="transcriptions.json", help="JSON with transcriptions (list with file/text/chunks)")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output CSV path for scenes table")
    parser.add_argument("--audio-csv", type=str, default="video-rag/audio_files.csv", help="CSV with audio_path column")
    parser.add_argument("--video-csv", type=str, default="video-rag/video_files.csv", help="CSV with video_path column")
    parser.add_argument("--video-root", type=str, default="video-rag", help="Root directory for video paths")
    parser.add_argument("--cut-scenes", action="store_true", help="Cut each scene to a separate video file and add scene_path column")
    parser.add_argument("--scenes-dir", type=str, default="scenes", help="Directory for scene clips (relative to video-root) when --cut-scenes is set")
    args = parser.parse_args()

    if os.path.isfile(args.transcriptions):
        print(f"\n=== Load {args.transcriptions} and process videos ===\n")
        trans = load_transcriptions_from_json(args.transcriptions)
        print(f"Loaded {len(trans)} transcriptions by hash")
        df = process_videos(
            trans,
            audio_csv=args.audio_csv,
            video_csv=args.video_csv,
            video_root=args.video_root,
            output_csv=args.output,
            cut_scenes=args.cut_scenes,
            scenes_dir=args.scenes_dir,
            min_scene_duration=70,
            min_offset=20,
        )
        print(f"Scenes: {len(df)} rows")
        if len(df) > 0 and not args.output:
            print(df.head())
    elif args.output:
        print("--output is ignored without a valid --transcriptions file")