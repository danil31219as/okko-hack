from vllm import LLM
import pandas as pd
import numpy as np
import faiss

df = pd.read_csv('/home/jovyan/rag2/metadata_scene_70-20.csv')
texts = df["text"].tolist()

llm = LLM(
    model="Qwen/Qwen3-Embedding-0.6B",
    tensor_parallel_size=1
)

outputs = llm.embed(texts)

embeddings = np.array(
    [o.outputs.embedding for o in outputs],
    dtype=np.float32
)

dim = embeddings.shape[1]

index = faiss.IndexFlatL2(dim)
index.add(embeddings)

faiss.write_index(index, "text_70-20.index")