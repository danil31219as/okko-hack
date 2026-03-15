# Requires vllm>=0.8.5
"""
Rerank retrieval results: reads CSV from retrieve_by_texts_for_rerank.py,
joins candidate text from metadata by scene_id, runs Qwen reranker, adds rerank_score column.
"""
import os
import math
import gc
from typing import List

import pandas as pd
import torch
from tqdm import tqdm

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import destroy_model_parallel
from vllm.inputs.data import TokensPrompt

# Paths
PROJECT_ROOT = "/home/jovyan/rag2"
RETRIEVAL_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "retrieval_for_rerank.csv")
METADATA_CSV = os.path.join(PROJECT_ROOT, "metadata_scene.csv")
TEST_CSV = os.path.join(PROJECT_ROOT, "video-rag", "test", "test.csv")

BATCH_SIZE = 256
TASK = "Given a web search query, retrieve relevant passages that answer the query"


def format_instruction(instruction: str, query: str, doc: str) -> list:
    text = [
        {"role": "system", "content": "Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."},
        {"role": "user", "content": f"<Instruct>: {instruction}\n\n<Query>: {query}\n\n<Document>: {doc}"}
    ]
    return text


def process_inputs(pairs: List[tuple], instruction: str, tokenizer, max_length: int, suffix_tokens: list):
    messages = [format_instruction(instruction, query, doc) for query, doc in pairs]
    messages = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, enable_thinking=False
    )
    messages = [ele[:max_length] + suffix_tokens for ele in messages]
    messages = [TokensPrompt(prompt_token_ids=ele) for ele in messages]
    return messages


def compute_logits(model, messages, sampling_params, true_token: int, false_token: int) -> List[float]:
    outputs = model.generate(messages, sampling_params, use_tqdm=False)
    scores = []
    for i in range(len(outputs)):
        final_logits = outputs[i].outputs[0].logprobs[-1]
        if true_token not in final_logits:
            true_logit = -10.0
        else:
            true_logit = final_logits[true_token].logprob
        if false_token not in final_logits:
            false_logit = -10.0
        else:
            false_logit = final_logits[false_token].logprob
        true_score = math.exp(true_logit)
        false_score = math.exp(false_logit)
        score = true_score / (true_score + false_score)
        scores.append(score)
    return scores


def main():
    # Load retrieval output (query_id, question, scene_id, score)
    retrieval_df = pd.read_csv(RETRIEVAL_CSV)
    retrieval_df["scene_id"] = retrieval_df["scene_id"].astype(int)

    # Load metadata for scene text
    meta_df = pd.read_csv(METADATA_CSV)
    if "text" not in meta_df.columns:
        raise ValueError("metadata CSV must have a 'text' column")

    # Optional: load test.csv for consistency (question already in retrieval)
    test_df = pd.read_csv(TEST_CSV)

    # Resolve document text by scene_id (scene_id = iloc index in metadata)
    def get_scene_text(sid: int) -> str:
        if sid < 0 or sid >= len(meta_df):
            return ""
        return str(meta_df.iloc[sid]["text"])

    retrieval_df["doc_text"] = retrieval_df["scene_id"].map(get_scene_text)
    pairs = list(zip(retrieval_df["question"].astype(str), retrieval_df["doc_text"]))

    # Model setup
    number_of_gpu = torch.cuda.device_count()
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-Reranker-0.6B")
    model = LLM(
        model="Qwen/Qwen3-Reranker-0.6B",
        tensor_parallel_size=number_of_gpu,
        max_model_len=10000,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.8,
    )
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    max_length = 8192
    suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
    true_token = tokenizer("yes", add_special_tokens=False).input_ids[0]
    false_token = tokenizer("no", add_special_tokens=False).input_ids[0]
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=1,
        logprobs=20,
        allowed_token_ids=[true_token, false_token],
    )

    # Run reranker in batches
    all_scores = []
    for start in tqdm(range(0, len(pairs), BATCH_SIZE), desc="Rerank", unit="batch"):
        batch_pairs = pairs[start : start + BATCH_SIZE]
        batch_inputs = process_inputs(
            batch_pairs, TASK, tokenizer, max_length - len(suffix_tokens), suffix_tokens
        )
        batch_scores = compute_logits(model, batch_inputs, sampling_params, true_token, false_token)
        all_scores.extend(batch_scores)

    retrieval_df["rerank_score"] = all_scores
    # Drop temporary column used only for rerank
    retrieval_df = retrieval_df.drop(columns=["doc_text"])
    retrieval_df.to_csv(RETRIEVAL_CSV, index=False)
    print(f"Saved {len(retrieval_df)} rows with rerank_score to {RETRIEVAL_CSV}")

    destroy_model_parallel()
    gc.collect()


if __name__ == "__main__":
    main()
