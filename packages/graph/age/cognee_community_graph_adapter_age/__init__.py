"""Cognee Community Graph Adapter - Apache AGE (experimental).

Importing the package registers the ``age`` graph provider and the
``age_graph`` dataset database handler (``register.py``, typedb sibling
layout).
"""

from .age_adapter import AgeAdapter
from .register import register

__version__ = "0.1.0"
__all__ = ["AgeAdapter", "register"]
