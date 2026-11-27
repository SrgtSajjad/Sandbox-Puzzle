"""Solver registry for all four search families."""

from .uninformed import BFSSolver, UCSSolver, DFSSolver, DLSSolver, IDDFSSolver
from .informed import (
    GreedyBestFirstSolver,
    AStarSolver,
    RBFSSolver,
    WeightedAStarSolver,
)
from .local import HillClimbingSolver, SimulatedAnnealingSolver, LocalBeamSolver
from .genetic import GAConfig, GeneticAlgorithmSolver

__all__ = [
    "BFSSolver", "UCSSolver", "DFSSolver", "DLSSolver", "IDDFSSolver",
    "GreedyBestFirstSolver", "AStarSolver", "RBFSSolver", "WeightedAStarSolver",
    "HillClimbingSolver", "SimulatedAnnealingSolver", "LocalBeamSolver",
    "GAConfig", "GeneticAlgorithmSolver",
]
