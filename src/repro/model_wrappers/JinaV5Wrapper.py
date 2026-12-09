from typing import *

from tqdm import tqdm

from pyterrier_dr import BiEncoder

from transformers import AutoModel

from repro.model_wrappers.utils import *


class JinaV5Wrapper(BiEncoder):
    def __init__(
        self,
        pretrained_model_name="jinaai/jina-embeddings-v5-text-nano",
        # flash_attention_2 needs the flash-attn package, which has no official wheel yet for this project's
        # torch 2.11 + CUDA 13 + Python 3.13 combination (see container/repro.def) -- sdpa is built into
        # torch/transformers and needs nothing extra. Pass attn_implementation="flash_attention_2" explicitly
        # if you've installed a matching flash-attn build yourself.
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        # Model max is 768 (Matryoshka, truncatable down to 32/64/128/256/512/768) and a max sequence length
        # of 8192 -- see https://huggingface.co/jinaai/jina-embeddings-v5-text-nano.
        truncate_dim=768,
        max_length=8192,
        # The remote encode() (modeling_jina_embeddings_v5.py) has no batch_size parameter of its own -- it
        # tokenizes and forward-passes whatever list it's given as one single batch, padded to its longest
        # sequence. Callers here (see repro/eval_utils.py) hand over a whole CORPUS_CHUNK_SIZE-sized chunk (up
        # to 50k documents) at once, so without chunking client-side, one long outlier document forces every
        # other sequence in the chunk to pad up to it, and self-attention's O(batch * length^2) memory blows
        # up into an easy CUDA OOM (a 34.82 GiB single allocation for a 5183-document chunk). Batching client-side keeps memory bounded by batch_size
        # instead of chunk_size. None resolves to gpu_batch_size(64) once the encoder is loaded (see
        # _lazy_loading) -- 64 to match SBERTWrapper's own base batch size, scaled by actual GPU
        # memory so it doesn't leave a bigger GPU (e.g. an H200) underused or OOM on a smaller one.
        batch_size=None,
        disable_tqdm=False,
    ):
        super().__init__()
        self.pretrained_model_name = pretrained_model_name
        self.attn_implementation = attn_implementation
        self.dtype = dtype
        self.truncate_dim = truncate_dim
        self.max_length = max_length
        self.batch_size = batch_size
        self.disable_tqdm = disable_tqdm
        self.encoder = None
        self.config = {
            "pretrained_model_name": pretrained_model_name,
            "sim_fn": "cos",
        }

    def _lazy_loading(self):
        self.encoder = AutoModel.from_pretrained(
            self.pretrained_model_name,
            trust_remote_code=True,
            attn_implementation=self.attn_implementation,
            dtype=self.dtype,
        )
        self.encoder.to(model_device())
        self.encoder.eval()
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
        return self._encode(sentences, prompt_name="query", *args, **kwargs)

    def encode_docs(
        self,
        texts: List[str],
        *args,
        **kwargs,
    ):
        if self.encoder is None:
            self._lazy_loading()
        return self._encode(texts, prompt_name="document", *args, **kwargs)

    @torch.no_grad()
    def _encode(
        self,
        texts: Union[str, List[str]],
        prompt_name: str,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        kwargs.setdefault("truncate_dim", self.truncate_dim)
        kwargs.setdefault("max_length", self.max_length)
        batch_size = kwargs.pop("batch_size", self.batch_size)
        embeddings = [
            self.encoder.encode(
                texts[start:start + batch_size], *args, task="retrieval", prompt_name=prompt_name, **kwargs
            )
            for start in tqdm(
                range(0, len(texts), batch_size), desc="Encoding", mininterval=10, disable=self.disable_tqdm
            )
        ]
        return torch.cat(embeddings, dim=0)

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
        return "JinaV5Wrapper"
