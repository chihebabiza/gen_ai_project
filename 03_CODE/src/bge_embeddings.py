
from FlagEmbedding import BGEM3FlagModel
from langchain_core.embeddings import Embeddings


class BGEM3Embeddings(Embeddings):

    def __init__(self, model_name="BAAI/bge-m3"):
        print("Loading BGE-M3 for LangChain...")

        self.model = BGEM3FlagModel(
            model_name,
            use_fp16=False
        )

        print("BGE-M3 loaded successfully.")

    def embed_documents(self, texts):
        output = self.model.encode(
            texts,
            batch_size=32,
            max_length=512,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False
        )

        return output["dense_vecs"].tolist()

    def embed_query(self, text):
        output = self.model.encode(
            [text],
            batch_size=1,
            max_length=512,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False
        )

        return output["dense_vecs"][0].tolist()
