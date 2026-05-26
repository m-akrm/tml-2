"""Utilities for Assignment 2 stolen-model detection.

The package is intentionally lightweight: it exposes helpers used by the
benchmark-generation script and by the interactive detector notebook. Heavy
runtime dependencies such as PyTorch are imported inside the modules that need
them.
"""

__all__ = [
    "assets",
    "config",
    "data",
    "dataset_inference",
    "features",
    "fingerprints",
    "private_signature",
    "scoring",
    "training_utils",
    "validation",
]
