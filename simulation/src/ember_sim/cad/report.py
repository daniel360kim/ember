"""What the importer concluded from a CAD file, in sentences a person can check."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Finding:
    topic: str              # "units", "axis", "nose end", "body", "fins", "outside parts", "skin", "mass"
    text: str
    confidence: float       # 0 to 1


@dataclass
class CadReport:
    findings: list[Finding] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)    # things that need a decision or a repair

    def add(self, topic: str, text: str, confidence: float = 1.0) -> None:
        self.findings.append(Finding(topic, text, round(float(min(max(confidence, 0.0), 1.0)), 3)))

    def warn(self, text: str) -> None:
        self.warnings.append(text)

    def __str__(self) -> str:
        lines = [f"{f.topic}: {f.text} ({f.confidence:.0%} sure)" for f in self.findings]
        return "\n".join(lines + [f"warning: {w}" for w in self.warnings])


def mm(metres: float) -> str:
    return f"{metres * 1e3:.1f} mm"


def listed(names: list[str]) -> str:
    """The first three different names and how many follow."""
    names = list(dict.fromkeys(names))
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
