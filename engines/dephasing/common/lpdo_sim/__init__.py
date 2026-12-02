from pkgutil import extend_path
__path__ = extend_path(__path__, __name__)
"""Locally purified density operators and global polar compression."""
from .compression import compress, CompressionOptions
from .state import maximally_mixed, product_zero, norm_squared, reduced_density

__version__ = "0.1.0"
__all__ = ["compress", "CompressionOptions", "maximally_mixed", "product_zero",
           "norm_squared", "reduced_density"]
