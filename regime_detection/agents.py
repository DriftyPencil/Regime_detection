"""Agentic threat-management simulation driven by online regime estimates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ThreatContext:
    """Shared state passed between simulated security agents."""

    step: int
    top_regime: str
    probabilities: dict[str, float]
    threat_score: float
    anomaly_score: float
    particle_degeneracy: float | None = None


@dataclass(frozen=True)
class AgentDecision:
    """A decision emitted by one threat-management agent."""

    step: int
    agent: str
    severity: str
    confidence: float
    action: str
    rationale: str


class ThreatAgent(Protocol):
    name: str

    def decide(self, context: ThreatContext) -> AgentDecision | None:
        ...


class TriageAgent:
    """Assign incident severity from regime confidence and threat score."""

    name = "triage-agent"

    def decide(self, context: ThreatContext) -> AgentDecision | None:
        if context.threat_score < 0.35 and context.anomaly_score < 8.0:
            return None

        confidence = max(context.probabilities.values()) if context.probabilities else 0.0
        if context.threat_score >= 0.8:
            severity = "critical"
        elif context.threat_score >= 0.55 or context.anomaly_score >= 18.0:
            severity = "high"
        else:
            severity = "medium"

        if context.particle_degeneracy is not None and context.particle_degeneracy > 0.75:
            rationale = "High threat posterior, but particle degeneracy is elevated; escalate with additional evidence capture."
            confidence *= 0.85
        else:
            rationale = "Threat posterior and likelihood anomaly exceed triage threshold."

        return AgentDecision(
            step=context.step,
            agent=self.name,
            severity=severity,
            confidence=round(confidence, 4),
            action="open-or-update-incident",
            rationale=rationale,
        )


class ResponseAgent:
    """Map likely regimes to concrete response actions."""

    name = "response-agent"

    def decide(self, context: ThreatContext) -> AgentDecision | None:
        probability = context.probabilities.get(context.top_regime, 0.0)
        if probability < 0.45 and context.threat_score < 0.55:
            return None

        severity, action, rationale = self._policy(context)
        return AgentDecision(
            step=context.step,
            agent=self.name,
            severity=severity,
            confidence=round(probability, 4),
            action=action,
            rationale=rationale,
        )

    @staticmethod
    def _policy(context: ThreatContext) -> tuple[str, str, str]:
        regime = context.top_regime
        if regime == "credential_attack":
            return (
                "critical",
                "enable-step-up-auth-and-rate-limit-login",
                "Credential-attack posterior is dominant; protect auth paths before blocking broad traffic.",
            )
        if regime == "data_exfiltration":
            return (
                "critical",
                "quarantine-suspect-workload-and-throttle-egress",
                "Egress and entropy pattern matches exfiltration; preserve evidence while limiting data loss.",
            )
        if regime == "service_degradation":
            return (
                "high",
                "scale-service-and-enable-circuit-breakers",
                "Latency, errors, and CPU suggest customer-impacting degradation.",
            )
        if regime in {"traffic_burst", "extreme_burst"}:
            return (
                "medium",
                "autoscale-edge-and-watch-ddos-signals",
                "Traffic burst is likely benign load unless independent security signals also rise.",
            )
        return (
            "low",
            "continue-monitoring",
            "No high-risk regime dominates the posterior.",
        )


class EvidenceAgent:
    """Request extra telemetry when model confidence is poor or particles degenerate."""

    name = "evidence-agent"

    def decide(self, context: ThreatContext) -> AgentDecision | None:
        if context.particle_degeneracy is None or context.particle_degeneracy < 0.65:
            return None

        return AgentDecision(
            step=context.step,
            agent=self.name,
            severity="medium",
            confidence=round(context.particle_degeneracy, 4),
            action="capture-flow-logs-auth-samples-and-workload-metadata",
            rationale="Particle degeneracy indicates posterior collapse risk; gather independent signals before automation gets too aggressive.",
        )


class ThreatManagementSimulator:
    """Coordinate small, auditable agents over online detector estimates."""

    def __init__(self, agents: list[ThreatAgent] | None = None) -> None:
        self.agents = agents if agents is not None else [TriageAgent(), ResponseAgent(), EvidenceAgent()]

    def run(self, estimates: list[object]) -> list[AgentDecision]:
        decisions: list[AgentDecision] = []
        for estimate in estimates:
            particle_degeneracy = getattr(estimate, "degeneracy", None)
            context = ThreatContext(
                step=int(getattr(estimate, "step")),
                top_regime=str(getattr(estimate, "regime")),
                probabilities=dict(getattr(estimate, "probabilities")),
                threat_score=float(getattr(estimate, "threat_score")),
                anomaly_score=float(getattr(estimate, "anomaly_score")),
                particle_degeneracy=particle_degeneracy,
            )
            for agent in self.agents:
                decision = agent.decide(context)
                if decision is not None:
                    decisions.append(decision)
        return decisions
