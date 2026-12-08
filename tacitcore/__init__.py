__version__ = "0.1.0"
"""lamellar-pack-tacit: FDE Tacit Knowledge Plate (3-tier pyramid + 4 deterministic gates)."""

from .anticopy import AntiCopyIndex
from .checker import check_tacit_draft, format_bounce_feedback
from .router import route_fuel
from .schema import TacitPack, load_tacit_pack, validate_tacit_pack_dir

__all__ = [
    "AntiCopyIndex",
    "TacitPack",
    "check_tacit_draft",
    "format_bounce_feedback",
    "load_tacit_pack",
    "route_fuel",
    "validate_tacit_pack_dir",
]
