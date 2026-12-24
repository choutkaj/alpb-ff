"""PyTorch implementation of the alpb-ff water model (docs/MODEL.md), its fit and its validation.

Units: nm, kJ/mol, e, kJ/mol/nm.
"""

from pathlib import Path

__version__ = "0.2.0"

REPO_ROOT = Path(__file__).resolve().parents[3]
