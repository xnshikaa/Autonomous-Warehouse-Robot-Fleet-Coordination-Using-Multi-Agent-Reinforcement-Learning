"""Rebuilt warehouse fleet environment, learners, evaluation and server (v2).

This package is the production path. Legacy modules under ``src/ai`` and
``src/marl`` are kept for reference and their existing tests, but the backend,
training and evaluation entry points now use ``src.fleet``.
"""

ENV_VERSION = "fleet-v2.0"
