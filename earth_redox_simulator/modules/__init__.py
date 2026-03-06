from .base_module import BaseModule
from .volcanic_degassing import VolcanicDegassing
from .photosynthesis import Photosynthesis
from .organic_carbon_burial import OrganicCarbonBurial
from .mantle_oxidation import MantleOxidation
from .continental_growth import ContinentalGrowth
from .hydrogen_escape import HydrogenEscape
from .sulfur_cycle import SulfurCycle

ALL_MODULES = [
    VolcanicDegassing,
    Photosynthesis,
    OrganicCarbonBurial,
    MantleOxidation,
    ContinentalGrowth,
    HydrogenEscape,
    SulfurCycle,
]
