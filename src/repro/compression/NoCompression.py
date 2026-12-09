import torch

from repro.compression.AbstractCompression import AbstractCompression


class NoCompression(AbstractCompression):
    """
    Baseline that leaves embeddings uncompressed, for comparison against the other quantization methods.
    """

    def compress(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Returns the given embeddings unchanged.

        Args:
            embeddings: The embeddings to compress.

        Returns:
            The unmodified embedding vectors.
        """
        return embeddings
