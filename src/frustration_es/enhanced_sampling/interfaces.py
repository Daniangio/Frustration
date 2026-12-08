"""Optional engine adapters attach their force before OpenMM creates a Context."""

from typing import Protocol


class ForceProvider(Protocol):
    def attach(self, system) -> None:
        """Attach an optional bias force. Implementations own availability checks."""
        ...
