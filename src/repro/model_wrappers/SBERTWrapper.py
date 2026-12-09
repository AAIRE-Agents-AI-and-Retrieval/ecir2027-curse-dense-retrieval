from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
from tqdm import tqdm
from pyterrier_dr import BiEncoder
from typing import Union, List

from repro.model_wrappers.utils import gpu_batch_size, model_device, move_to_cuda


# Mean Pooling - Take attention mask into account for correct averaging. input_mask_expanded's .float() also
# means this returns fp32 regardless of the model's own compute dtype (bf16 * fp32 promotes to fp32) -- so
# SBERTWrapper's bf16 encoder never hits torch's "unsupported ScalarType BFloat16" .numpy() error below.
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0] #First element of model_output contains all token embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


class SBERTWrapper(BiEncoder):
    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        self.pretrained_model_name = "sentence-transformers/msmarco-distilroberta-base-v2"
        self.dtype = dtype
        self.tokenizer = None
        self.encoder = None

    def _lazy_loading(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.pretrained_model_name)
        self.encoder = AutoModel.from_pretrained(
            self.pretrained_model_name, trust_remote_code=True, dtype=self.dtype
        )
        self.encoder.to(model_device())
        self.encoder.eval()

    def encode_queries(
        self,
        sentences: Union[str, List[str]],
        *args,
        **kwargs,
    ):
        if self.encoder is None:
            self._lazy_loading()
        return self._encode(sentences, *args, **kwargs)

    def encode_docs(
        self,
        texts: List[str],
        *args,
        **kwargs,
    ):
        if self.encoder is None:
            self._lazy_loading()
        return self._encode(texts, *args, **kwargs)

    @torch.no_grad()
    def _encode(self, texts, *args, **kwargs):
        batch_size = kwargs.get("batch_size", gpu_batch_size(64))
        texts = list(texts)
        encoded_embeddings = []
        for start_idx in tqdm(
            range(0, len(texts), batch_size), desc="Encoding", mininterval=10
        ):
            batch_texts = texts[start_idx : start_idx + batch_size]

            # Tokenize sentences
            encoded_input = self.tokenizer(
                batch_texts, padding=True, truncation=True, return_tensors="pt"
            )
            encoded_input = move_to_cuda(encoded_input)

            # Compute token embeddings
            model_output = self.encoder(**encoded_input)

            # Perform pooling. In this case, mean pooling.
            sentence_embeddings = mean_pooling(model_output, encoded_input["attention_mask"])
            encoded_embeddings.append(sentence_embeddings.cpu().numpy())

        return np.vstack(encoded_embeddings)
