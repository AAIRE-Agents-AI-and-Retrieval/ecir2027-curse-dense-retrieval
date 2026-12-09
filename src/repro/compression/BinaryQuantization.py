import torch

from repro.compression.AbstractCompression import AbstractCompression


class BinaryQuantization(AbstractCompression):
    """
    Class for binary compression using a threshold to binarize embedding vectors.
    """

    def compress(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Binarizes the given embeddings vectors using a zero threshold.

        Args:
            embeddings: The embeddings to compress.

        Returns:
            The binarized embedding vectors.
        """
        return torch.where(embeddings > 0, 1, 0).float()
