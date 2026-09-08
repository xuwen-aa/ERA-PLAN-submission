"""Model-free client for the existing planner IPC schema."""
from dataclasses import dataclass
from pathlib import Path
import time

from .ipc import consume_response, read_json, write_json_atomic


class BackendFailure(RuntimeError):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class PlanResult:
    response: object
    diagnostics_ref: str


class PlannerBackend:
    def __init__(self, directory, *, timeout=180, service_directory=None):
        self.directory = Path(directory)
        self.service_directory = Path(service_directory) if service_directory else None
        self.timeout = timeout
        self.consumed = set()
        self.calls = 0
        self.episode_id = None

    def plan(self, snapshot):
        step = snapshot.observation.get("step_index", 0)
        if step != self.calls or snapshot.request_id in self.consumed or (self.episode_id is not None and self.episode_id != snapshot.episode_id):
            raise BackendFailure("stale_ipc_failure", "planning steps must be monotonic; no same-step retry")
        self.episode_id = snapshot.episode_id
        self.calls += 1
        directory = self.directory / "steps" / f"{step:03d}"
        request_path, response_path = directory / "request.json", directory / "response.json"
        if request_path.exists() or response_path.exists():
            raise BackendFailure("stale_ipc_failure", "existing request/response is not reusable")
        write_json_atomic(request_path, snapshot.to_dict())
        deadline = time.monotonic() + self.timeout
        while not response_path.exists():
            error = directory / "backend_error.json"
            if error.exists():
                raise BackendFailure("planner_process_exit", str(read_json(error)))
            if self.service_directory and (self.service_directory / "exited.json").exists():
                raise BackendFailure("planner_process_exit", "backend exited before response")
            if time.monotonic() >= deadline:
                raise BackendFailure("planner_timeout", "response deadline exceeded")
            time.sleep(.05)
        try:
            response = consume_response(response_path, snapshot, self.consumed)
        except ValueError as exc:
            message = str(exc)
            kind = ("request_id_mismatch" if "request_id" in message else
                    "episode_id_mismatch" if "episode_id" in message else "invalid_response")
            raise BackendFailure(kind, message) from exc
        if response.valid and len(response.plan) != 1:
            raise BackendFailure("MULTI_ACTION_OUTPUT", "expected exactly one next action")
        return PlanResult(response, str(directory / "planner_trace.json"))
