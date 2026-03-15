import argparse
import json
import numpy as np
import os
import pandas as pd
from typing import List, Dict, Any, Union, Optional
from vllm import LLM, EngineArgs
from vllm.multimodal.utils import fetch_image
from PIL import Image
from tqdm import tqdm

# Video defaults (aligned with qwen3_vl_embedding.py)
DEFAULT_FPS = 1
DEFAULT_MAX_FRAMES = 64
DEFAULT_TOTAL_PIXELS = 10 * 768 * 32 * 32  # FRAME_MAX_PIXELS * 10


def load_scenes_from_csv(
    csv_path: str,
    base_dir: Optional[str] = None,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Load scene rows from CSV. Expects scene_full.csv format: column 'scene_path' contains
    the path to the scene video file (pre-cut). Paths are resolved relative to base_dir.
    Returns (list of input dicts for embedding, list of metadata dicts per row).
    """
    df = pd.read_csv(csv_path)
    base = base_dir or os.path.dirname(os.path.abspath(csv_path))
    if not base:
        base = os.getcwd()

    if "scene_path" not in df.columns:
        raise ValueError(
            "CSV must have 'scene_path' column with path to scene video (e.g. scene_full.csv)"
        )

    inputs = []
    metadata_list = []

    for _, row in df.iterrows():
        scene_path = row.get("scene_path")
        if pd.isna(scene_path) or (isinstance(scene_path, str) and not scene_path.strip()):
            continue
        scene_path = str(scene_path).strip()
        if not os.path.isabs(scene_path):
            scene_path = os.path.normpath(os.path.join(base, scene_path))

        inputs.append({"video": scene_path, "text": row.get("text", "") or ""})

        meta = {
            "video_path": str(row.get("video_path", "")),
            "scene_path": str(row.get("scene_path", "")),
            "embed_video_path": scene_path,
            "scene_idx": int(row["scene_idx"]) if "scene_idx" in row else len(metadata_list),
            "start": float(row.get("start", 0)),
            "end": float(row.get("end", 0)),
            "duration": float(row.get("duration", 0)),
            "text": (str(row.get("text", "") or ""))[:500],
        }
        metadata_list.append(meta)

    return inputs, metadata_list


def load_vector_db(index_path: str):
    """
    Загрузить FAISS-индекс и привязанные метаданные.
    Метаданные идут в том же порядке, что и векторы: вектор с индексом i
    соответствует metadata[i] (scene_path, text, start, end и т.д.).
    При поиске: distances, indices = index.search(query_emb, k); затем
    metadata[indices[0][j]] — метаданные j-го результата.
    Returns:
        index: faiss.Index
        metadata: list[dict] — список метаданных по одному на вектор
    """
    import faiss

    index = faiss.read_index(index_path)
    index_dir = os.path.dirname(os.path.abspath(index_path))
    meta_path = os.path.join(index_dir, "vision_metadata.csv") if index_dir else "vision_metadata.csv"
    if not os.path.isfile(meta_path):
        return index, []
    df = pd.read_csv(meta_path)
    metadata = df.to_dict("records")
    return index, metadata


def sample_frames(
    frames: List[Union[str, Image.Image]], num_segments: int, max_segments: int
) -> List[Union[str, Image.Image]]:
    """Sample frames uniformly (from qwen3_vl_embedding)."""
    duration = len(frames)
    if duration == 0:
        return []
    frame_id_array = np.linspace(0, duration - 1, num_segments, dtype=int)
    frame_id_list = frame_id_array.tolist()
    last_frame_id = frame_id_list[-1]
    sampled_frames = []
    for frame_idx in frame_id_list:
        try:
            sampled_frames.append(frames[frame_idx])
        except IndexError:
            break
    while len(sampled_frames) < num_segments:
        sampled_frames.append(frames[last_frame_id])
    return sampled_frames[:max_segments]


def format_input_to_conversation(
    input_dict: Dict[str, Any], instruction: str = "Represent the user's input."
) -> List[Dict]:
    content = []

    text = input_dict.get("text")
    image = input_dict.get("image")
    video = input_dict.get("video")
    fps = input_dict.get("fps", DEFAULT_FPS)
    max_frames = input_dict.get("max_frames", DEFAULT_MAX_FRAMES)

    # Video (same logic as qwen3_vl_embedding.format_model_input)
    if video:
        video_content = None
        video_kwargs = {"total_pixels": DEFAULT_TOTAL_PIXELS}
        if isinstance(video, list):
            video_content = sample_frames(video, max_frames, max_frames)
            video_content = [
                ("file://" + os.path.abspath(ele) if isinstance(ele, str) else ele)
                for ele in video_content
            ]
        elif isinstance(video, str):
            video_content = (
                video
                if video.startswith(("http://", "https://"))
                else "file://" + os.path.abspath(video)
            )
            video_kwargs = {"fps": fps, "max_frames": max_frames}
        else:
            raise TypeError(f"Unrecognized video type: {type(video)}")

        if video_content:
            content.append({"type": "video", "video": video_content, **video_kwargs})

    if image:
        image_content = None
        if isinstance(image, str):
            if image.startswith(("http", "https", "oss")):
                image_content = image
            else:
                abs_image_path = os.path.abspath(image)
                image_content = "file://" + abs_image_path
        else:
            image_content = image

        if image_content:
            content.append({"type": "image", "image": image_content})

    # if text:
    #     content.append({"type": "text", "text": text})

    if not content:
        content.append({"type": "text", "text": ""})

    conversation = [
        {"role": "system", "content": [{"type": "text", "text": instruction}]},
        {"role": "user", "content": content},
    ]

    return conversation

def prepare_vllm_inputs(
    input_dict: Dict[str, Any], llm, instruction: str = "Represent the user's input."
) -> Dict[str, Any]:
    text = input_dict.get("text")
    image = input_dict.get("image")
    video = input_dict.get("video")

    conversation = format_input_to_conversation(input_dict, instruction)

    prompt_text = llm.llm_engine.tokenizer.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    )

    multi_modal_data = None

    # Video: use process_vision_info (same as qwen3_vl_embedding / vLLM Qwen VL docs)
    if video is not None:
        try:
            from qwen_vl_utils import process_vision_info

            image_inputs, video_inputs = process_vision_info(
                [conversation], return_video_metadata=True
            )
            if video_inputs is not None and len(video_inputs) > 0:
                # video_inputs is list of (video_tensor, video_metadata) when return_video_metadata
                multi_modal_data = multi_modal_data or {}
                multi_modal_data["video"] = video_inputs
            if image_inputs is not None and len(image_inputs) > 0:
                multi_modal_data = multi_modal_data or {}
                multi_modal_data["image"] = image_inputs[0] if len(image_inputs) == 1 else image_inputs
        except Exception as e:
            print(f"Warning: Failed to process video {video}: {e}")

    # Image only (no video) — keep original image handling
    if multi_modal_data is None and image:
        if isinstance(image, str):
            if image.startswith(("http", "https", "oss")):
                try:
                    image_obj = fetch_image(image)
                    multi_modal_data = {"image": image_obj}
                except Exception as e:
                    print(f"Warning: Failed to fetch image {image}: {e}")
            else:
                abs_image_path = os.path.abspath(image)
                if os.path.exists(abs_image_path):
                    image_obj = Image.open(abs_image_path)
                    multi_modal_data = {"image": image_obj}
                else:
                    print(f"Warning: Image file not found: {abs_image_path}")
        else:
            multi_modal_data = {"image": image}

    result = {"prompt": prompt_text, "multi_modal_data": multi_modal_data}
    return result

def main():
    parser = argparse.ArgumentParser(
        description="Build vector DB from scene CSV using vLLM Qwen3-VL-Embedding"
    )
    parser.add_argument(
        "--scenes-csv",
        type=str,
        default="scene_full.csv",
        help="Path to CSV with scene_path column (path to scene video file), e.g. scene_full.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="vectors.faiss",
        help="Output path for FAISS index (vector DB). Metadata will be saved as <stem>_meta.json",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="Qwen/Qwen3-VL-Embedding-2B",
        help="Path to the model",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        help="Data type (e.g., bfloat16)",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Base directory for relative paths in CSV (default: directory of --scenes-csv)",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Tensor parallel size for multi-GPU",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.scenes_csv):
        raise SystemExit(f"Scenes CSV not found: {args.scenes_csv}")

    print(f"Loading scenes from {args.scenes_csv}...")
    all_inputs, metadata_list = load_scenes_from_csv(
        args.scenes_csv,
        base_dir=args.base_dir,
    )
    if not all_inputs:
        raise SystemExit("No valid scene rows found in CSV (need non-empty scene_path).")

    print(f"Loaded {len(all_inputs)} scenes. Loading model from {args.model_path}...")

    engine_args = EngineArgs(
        model=args.model_path,
        runner="pooling",
        dtype=args.dtype,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
    )

    llm = LLM(**vars(engine_args))

    vllm_inputs = [prepare_vllm_inputs(inp, llm) for inp in tqdm(all_inputs)]

    outputs = llm.embed(vllm_inputs)

    embeddings_list = []
    for i, output in enumerate(outputs):
        emb = output.outputs.embedding
        embeddings_list.append(emb)

    embeddings = np.array(embeddings_list, dtype=np.float32)
    dim = embeddings.shape[1]

    import faiss

    # FAISS хранит только векторы; метаданные привязаны по индексу: вектор i ↔ metadata_list[i]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype(np.float32))

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    faiss.write_index(index, args.output)
    index_dir = os.path.dirname(os.path.abspath(args.output))
    meta_path = os.path.join(index_dir, "vision_metadata.csv") if index_dir else "vision_metadata.csv"
    pd.DataFrame(metadata_list).to_csv(meta_path, index=False, encoding="utf-8")
    print(f"Wrote FAISS index: {args.output} (dim={dim}, n={len(embeddings_list)})")
    print(f"Wrote metadata: {meta_path} (embedding index i = row i)")
    print(f"Embeddings shape: {embeddings.shape}")


if __name__ == "__main__":
    main()
