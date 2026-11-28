from llama_index.embeddings.huggingface import HuggingFaceEmbedding

_EMBED_MODEL_NAME     = "BAAI/bge-small-en-v1.5"
EMBED_MODEL = HuggingFaceEmbedding(model_name=_EMBED_MODEL_NAME)
