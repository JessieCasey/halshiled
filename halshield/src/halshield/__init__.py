"""halshield: composable hallucination-prevention layers for LangGraph nodes."""

from .checkers import HHEMChecker, MiniCheckChecker, SupportChecker, get_checker
from .contract import ABSTAIN_MSG, Node, State
from .errors import HalshieldError, InvalidStateError, LLMRequestError
from .guard import guard
from .guardian import Guardian
from .interfaces import Layer, LLMClient, Retriever, RevisionLayer
from .layers import (
    Abstain,
    CalcCheck,
    ClaimCheck,
    CoVe,
    Critic,
    Effort,
    Escalate,
    PremiseCheck,
    RAGGrounding,
    SelfConsistency,
    SourceVerifier,
)
from .llm import CachedLLM, OpenAILLM, get_llm, set_llm
from .optimizer import Optimized, PromptOptimizer
from .presets import Protection
from .retrieval import HybridRetriever, LangChainRetriever, QueryExpansionRetriever, QueryRewriter
from .risk import RiskAssessment, RiskScorer
from .run_context import RunContext, UsageTotals
from .shield import Shield
from .utils import cited

__version__ = "0.3.0"

__all__ = [
    "ABSTAIN_MSG",
    "Abstain",
    "CachedLLM",
    "CalcCheck",
    "ClaimCheck",
    "CoVe",
    "Critic",
    "Effort",
    "Escalate",
    "Guardian",
    "HHEMChecker",
    "HalshieldError",
    "HybridRetriever",
    "InvalidStateError",
    "LLMClient",
    "LLMRequestError",
    "LangChainRetriever",
    "Layer",
    "MiniCheckChecker",
    "Node",
    "OpenAILLM",
    "Optimized",
    "PremiseCheck",
    "PromptOptimizer",
    "Protection",
    "QueryExpansionRetriever",
    "QueryRewriter",
    "RAGGrounding",
    "Retriever",
    "RevisionLayer",
    "RiskAssessment",
    "RiskScorer",
    "RunContext",
    "SelfConsistency",
    "Shield",
    "SourceVerifier",
    "State",
    "SupportChecker",
    "UsageTotals",
    "cited",
    "get_checker",
    "get_llm",
    "guard",
    "set_llm",
]
