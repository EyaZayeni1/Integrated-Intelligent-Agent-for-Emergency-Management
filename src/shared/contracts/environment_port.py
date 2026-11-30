from typing import Protocol

from ..results import ModuleResult
from ..schemas.environment import EnvironmentState
from ..schemas.events import EnvironmentEvent


class EnvironmentPort(Protocol):
    def get_snapshot(self) -> EnvironmentState: ...
    def apply_event(self, event: EnvironmentEvent) -> ModuleResult[EnvironmentState]: ...
    def list_patients(self, status: str | None = None) -> list: ...
