from typing import Dict

from repro.compression import *


class CompressionRegistry:
    """
    A registry for the embedding compression methods used by the dense CLI command.
    This class is used to register and access different compression methods.
    """

    # Dictionary containing all compression methods to be used by the dense script
    _compression_methods: Dict[str, AbstractCompression] = {}

    @classmethod
    def get_compression_methods(cls) -> Dict[str, AbstractCompression]:
        """
        Returns the dictionary containing all registered compression methods.
        """
        return cls._compression_methods

    @classmethod
    def clear(cls):
        """
        Clears the compression_methods dictionary.
        This is useful for resetting the registry before adding new compression methods.
        """
        cls._compression_methods.clear()

    @classmethod
    def add_compressions(cls):
        """
        Registers the compression methods to be used by the dense script.
        """
        cls._compression_methods["none"] = NoCompression()
        cls._compression_methods["binary"] = BinaryQuantization()
