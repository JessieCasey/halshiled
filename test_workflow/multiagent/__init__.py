"""Multi-agent pipeline (planner -> researchers -> analyst -> writer), fault injection and shield placements."""

from .agents import Analyst, FinalWriter, Planner, Researcher
from .faults import Fault, corrupt, mentions
from .pipeline import AGENTS, MultiAgentPipeline
from .placements import PLACEMENT_HELP, placements

__all__ = [
    "AGENTS",
    "PLACEMENT_HELP",
    "Analyst",
    "Fault",
    "FinalWriter",
    "MultiAgentPipeline",
    "Planner",
    "Researcher",
    "corrupt",
    "mentions",
    "placements",
]
