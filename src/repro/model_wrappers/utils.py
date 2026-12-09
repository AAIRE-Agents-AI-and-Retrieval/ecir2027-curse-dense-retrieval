from typing import *

import torch
from transformers import BatchEncoding, PreTrainedTokenizerFast


def cos_sim(a, b):
    """
    Computes the cosine similarity cos_sim(a[i], b[j]) for all i and j.

    Return:
        Matrix with res[i][j]  = cos_sim(a[i], b[j])
    """
    if not isinstance(a, torch.Tensor):
        a = torch.tensor(a).float()

    if not isinstance(b, torch.Tensor):
        b = torch.tensor(b).float()

    if len(a.shape) == 1:
        a = a.unsqueeze(0)

    if len(b.shape) == 1:
        b = b.unsqueeze(0)

    a_norm = torch.nn.functional.normalize(a, p=2, dim=1)
    b_norm = torch.nn.functional.normalize(b, p=2, dim=1)
    return torch.mm(a_norm, b_norm.transpose(0, 1))


def transform_func(
    tokenizer: PreTrainedTokenizerFast, examples: Dict[str, List]
) -> BatchEncoding:
    return tokenizer(
        examples["contents"],
        max_length=512,
        padding=True,
        return_token_type_ids=False,
        truncation=True,
    )


def construct_document(doc):
    if isinstance(doc, str):
        return doc
    # BEIR-style datasets (and msmarco-passage) use "text"; msmarco-document uses "body" instead.
    text = doc["text"] if "text" in doc else doc["body"]
    # msmarco-document-v2 adds a "headings" field (extracted page headers) on top of msmarco-document's
    # doc_id/url/title/body -- fold it in next to the title, same as BEIR's title, or it's silently dropped
    # and never searchable at all.
    parts = [doc[key] for key in ("title", "headings") if doc.get(key)]
    parts.append(text.strip())
    return " ".join(parts)


def model_device() -> torch.device:
    """
    The device the model wrappers load their encoders onto: the GPU when there is one, else the CPU (slow, but lets
    the dense pipeline be tested end to end without a GPU).
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# The GPU this project's fixed batch sizes were tuned against: an 80 GiB A100-SXM.
A100_SXM_MEMORY_GIB = 80.0


def gpu_batch_size(base_batch_size: int, base_memory_gib: float = A100_SXM_MEMORY_GIB) -> int:
    """
    Scales base_batch_size (tuned for a GPU with base_memory_gib of memory) by the ratio of the actual GPU's
    total memory to that baseline, so the same batch size that was hand-tuned against one fixed GPU type
    doesn't leave a bigger GPU (e.g. an H200) underused, or OOM on a smaller one.

    Rounded to the nearest multiple of 8 (tensor-core-friendly) and floored at 8. Falls back to
    base_batch_size unscaled when there's no GPU at all (e.g. local, CPU-only testing).
    """
    if not torch.cuda.is_available():
        return base_batch_size
    total_memory_gib = torch.cuda.get_device_properties(model_device()).total_memory / (1024 ** 3)
    return max(8, round(base_batch_size * total_memory_gib / base_memory_gib / 8) * 8)


def move_to_cuda(sample):
    """
    Moves every tensor in sample to model_device() -- the GPU when there is one, despite the name.
    """
    if len(sample) == 0:
        return {}

    def _move_to_cuda(maybe_tensor):
        if torch.is_tensor(maybe_tensor):
            return maybe_tensor.to(model_device(), non_blocking=True)
        elif isinstance(maybe_tensor, dict):
            return {key: _move_to_cuda(value) for key, value in maybe_tensor.items()}
        elif isinstance(maybe_tensor, list):
            return [_move_to_cuda(x) for x in maybe_tensor]
        elif isinstance(maybe_tensor, tuple):
            return tuple([_move_to_cuda(x) for x in maybe_tensor])
        elif isinstance(maybe_tensor, Mapping):
            return type(maybe_tensor)(
                {k: _move_to_cuda(v) for k, v in maybe_tensor.items()}
            )
        else:
            return maybe_tensor

    return _move_to_cuda(sample)


def pool(
    last_hidden_states: torch.Tensor, attention_mask: torch.Tensor, pool_type: str
) -> torch.Tensor:
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)

    if pool_type == "avg":
        emb = last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    elif pool_type == "cls":
        emb = last_hidden[:, 0]
    else:
        raise ValueError(f"pool_type {pool_type} not supported")

    return emb


def create_batch_dict(
    tokenizer: PreTrainedTokenizerFast, input_texts: List[str], max_length: int = 512
) -> BatchEncoding:
    return tokenizer(
        input_texts,
        max_length=max_length,
        padding=True,
        pad_to_multiple_of=8,
        return_token_type_ids=False,
        truncation=True,
        return_tensors="pt",
    )


def last_token_pool(
    last_hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
        ]
