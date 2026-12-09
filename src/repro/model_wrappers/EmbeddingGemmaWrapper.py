from typing import *

from pyterrier_dr import BiEncoder

from sentence_transformers import SentenceTransformer

from repro.model_wrappers.utils import *


class EmbeddingGemmaWrapper(BiEncoder):
    def __init__(
        self,
        pretrained_model_name="google/embeddinggemma-300m",
        # float16 activations aren't supported by this model -- see
        # https://ai.google.dev/gemma/docs/embeddinggemma/model_card -- bfloat16 or float32 only.
        dtype=torch.bfloat16,
        # Max embedding dimension is 768, Matryoshka-truncatable to 512/256/128; max sequence length is 2048.
        truncate_dim=768,
        max_length=2048,
        # None resolves to gpu_batch_size(64) once the encoder is loaded (see _lazy_loading) -- 64 to match
        # SBERTWrapper's own base batch size, scaled by actual GPU memory so it doesn't leave a
        # bigger GPU (e.g. an H200) underused or OOM on a smaller one. Otherwise sentence-transformers'
        # encode_query()/encode_document() default to their own fixed batch_size of 32.
        batch_size=None,
    ):
        super().__init__()
        self.pretrained_model_name = pretrained_model_name
        self.dtype = dtype
        self.truncate_dim = truncate_dim
        self.max_length = max_length
        self.batch_size = batch_size
        self.encoder = None
        self.config = {
            "pretrained_model_name": pretrained_model_name,
            "sim_fn": "cos",
        }

    def _lazy_loading(self):
        self.encoder = SentenceTransformer(
            self.pretrained_model_name,
            device=str(model_device()),
            truncate_dim=self.truncate_dim,
            model_kwargs={"dtype": self.dtype},
        )
        self.encoder.max_seq_length = self.max_length
        if self.batch_size is None:
            self.batch_size = gpu_batch_size(64)

    def encode_queries(
        self,
        sentences: Union[str, List[str]],
        *args,
        **kwargs,
    ):
        if self.encoder is None:
            self._lazy_loading()
        kwargs.setdefault("batch_size", self.batch_size)
        return self.encoder.encode_query(sentences, *args, **kwargs)

    def encode_docs(
        self,
        texts: List[str],
        *args,
        **kwargs,
    ):
        if self.encoder is None:
            self._lazy_loading()
        kwargs.setdefault("batch_size", self.batch_size)
        return self.encoder.encode_document(texts, *args, **kwargs)

    def similarity(
        self, embeddings_1: torch.Tensor, embeddings_2: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the similarity between two batches of embeddings.
        """
        return cos_sim(embeddings_1, embeddings_2)

    @property
    def device(self):
        if self.encoder is None:
            self._lazy_loading()
        return self.encoder.device

    @property
    def name(self) -> str:
        """
        Return the name of the model.
        """
        return "EmbeddingGemmaWrapper"
