"""Member 1 - environment and knowledge representation.

Main entry points:
    environment.state.Environment       the hospital state + query/update functions
    environment.io.load_environment     build an Environment from a scenario JSON

(io is not imported here so that `python -m environment.io` runs cleanly.)
"""

from .state import Environment

__all__ = ["Environment"]
