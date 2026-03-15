"""
Retrieve top-5 scene hits per test query using baseline text embeddings and FAISS index.
Output: CSV with query_id and 5 slots (video_file_i, start_i, end_i); missing slots as ,,0.0,0.0.
"""
import os
import numpy as np
import pandas as pd
import faiss

# Paths (relative to project root)
PROJECT_ROOT = '/home/jovyan/rag2'
TEST_CSV = os.path.join(PROJECT_ROOT, "video-rag", "test", "test.csv")
TEST_EMBEDDINGS_NPY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_embeddings_paraphrased_v3.npy")
TEXT_INDEX = os.path.join(PROJECT_ROOT, "text.index")
METADATA_CSV = os.path.join(PROJECT_ROOT, "metadata_scene.csv")
OUTPUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "retrieval_paraphrased_v3.csv")

K = 5


def main():
    # Load test questions and query ids
    test_df = pd.read_csv(TEST_CSV)
    query_ids = test_df["query_id"].astype(str).tolist()

    # Load test embeddings (shape: n_queries x dim)
    test_emb = np.load(TEST_EMBEDDINGS_NPY).astype(np.float32)
    assert len(query_ids) == len(test_emb), "query_id count and embedding count must match"

    # Load FAISS index and metadata
    index = faiss.read_index(TEXT_INDEX)
    meta_df = pd.read_csv(METADATA_CSV)

    def video_file_from_path(video_path: str) -> str:
        base = os.path.basename(str(video_path))
        return os.path.splitext(base)[0]

    # Search: for each query embedding, get 5 nearest indices
    distances, indices = index.search(test_emb, K)

    rows = []
    for i, qid in enumerate(query_ids):
        row = [qid]
        for j in range(K):
            idx = int(indices[i, j])
            if idx < 0 or idx >= len(meta_df):
                row.extend(["", 0.0, 0.0])
                continue
            r = meta_df.iloc[idx]
            video_file = video_file_from_path(r["video_path"])
            start = float(r["start"])
            end = float(r["end"])
            row.extend([video_file, start, end])
        rows.append(row)

    columns = [
        "query_id",
        "video_file_1", "start_1", "end_1",
        "video_file_2", "start_2", "end_2",
        "video_file_3", "start_3", "end_3",
        "video_file_4", "start_4", "end_4",
        "video_file_5", "start_5", "end_5",
    ]
    out_df = pd.DataFrame(rows, columns=columns)
    out_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(out_df)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
