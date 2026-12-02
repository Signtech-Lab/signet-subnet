"""The admission checks, run identically by the miner's CLI and by the API.

The CLI runs them before anything is paid, so a miner who uses it never pays a
fee for a file the API would refuse on its header. The API runs them again on
the bytes it actually received, because a CLI is a convenience and not a
control.
"""

from __future__ import annotations

from dataclasses import dataclass

from signet.submission import protocol as P
from signet.submission.architecture import ArchitectureSpec, compare
from signet.submission.safetensors import Layout


@dataclass(frozen=True)
class Limits:
    """The part of a round's settings that judges a file."""

    allowed_dtypes: frozenset[str]
    max_model_bytes: int
    max_parameters: int

    @classmethod
    def from_settings(cls, settings) -> Limits:
        return cls(
            allowed_dtypes=frozenset(settings.allowed_dtypes),
            max_model_bytes=settings.max_model_bytes,
            max_parameters=settings.max_parameters,
        )


@dataclass(frozen=True)
class Finding:
    """One reason a file would be rejected, with the rejection code it earns."""

    code: str
    message: str


def check_size(size_bytes: int, limits: Limits) -> list[Finding]:
    if size_bytes > limits.max_model_bytes:
        return [Finding(P.R_TOO_LARGE,
                        f"file is {size_bytes} bytes, the limit is {limits.max_model_bytes}")]
    return []


def check_layout(layout: Layout, spec: ArchitectureSpec, limits: Limits) -> list[Finding]:
    """Everything wrong with a parsed file, most fundamental first."""
    findings = check_size(layout.file_size, limits)
    findings += [Finding(P.R_ARCHITECTURE, problem) for problem in compare(layout, spec)]
    bad_dtypes = sorted(layout.dtypes - limits.allowed_dtypes)
    if bad_dtypes:
        offenders = [t.name for t in layout.tensors if t.dtype in bad_dtypes][:5]
        findings.append(Finding(
            P.R_DTYPE,
            f"dtypes {bad_dtypes} are not accepted (allowed: {sorted(limits.allowed_dtypes)}); "
            f"for example {offenders}",
        ))
    if layout.parameters > limits.max_parameters:
        findings.append(Finding(
            P.R_TOO_MANY_PARAMETERS,
            f"{layout.parameters} parameters, the limit is {limits.max_parameters}",
        ))
    return findings
