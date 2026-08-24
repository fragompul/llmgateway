"""Circuit breaker for resilient multi-provider LLM routing.

Prevents cascade failures and eliminates wasted latency when a downstream
LLM provider is experiencing an outage or severe rate limits.
"""

from __future__ import annotations

import time
from enum import StrEnum


class CircuitState(StrEnum):
    """The operational state of a circuit breaker."""

    CLOSED = "closed"  # Healthy: traffic flows normally
    OPEN = "open"  # Unhealthy: fast-fail without attempting provider call
    HALF_OPEN = "half_open"  # Probing: allowing limited trial requests to test recovery


class CircuitBreaker:
    """State machine guarding a model or provider endpoint against repeated failures.

    Transitions:
        CLOSED -> OPEN: after `failure_threshold` consecutive failures.
        OPEN -> HALF_OPEN: after `recovery_timeout` seconds have elapsed.
        HALF_OPEN -> CLOSED: after `half_open_success_threshold` consecutive successes.
        HALF_OPEN -> OPEN: on any failure during trial probing.
    """

    def __init__(
        self,
        name: str = "default",
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        half_open_success_threshold: int = 1,
    ) -> None:
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be positive")
        if recovery_timeout < 0:
            raise ValueError("recovery_timeout must be non-negative")
        if half_open_success_threshold <= 0:
            raise ValueError("half_open_success_threshold must be positive")

        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_success_threshold = half_open_success_threshold

        self._state: CircuitState = CircuitState.CLOSED
        self._consecutive_failures: int = 0
        self._consecutive_successes: int = 0
        self._last_state_change: float = time.time()
        self._last_failure_time: float | None = None

    @property
    def state(self) -> CircuitState:
        """Returns current state, automatically transitioning to HALF_OPEN if timeout passed."""
        if self._state == CircuitState.OPEN:
            elapsed = time.time() - self._last_state_change
            if elapsed >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._consecutive_successes = 0
                self._last_state_change = time.time()
        return self._state

    @property
    def is_available(self) -> bool:
        """True if the model/provider can accept requests (CLOSED or HALF_OPEN)."""
        return self.state != CircuitState.OPEN

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def allow_request(self) -> bool:
        """Determines whether an execution attempt should be permitted."""
        return self.is_available

    def record_success(self) -> None:
        """Records a successful response, resetting failures or closing a probing circuit."""
        current_state = self.state
        if current_state == CircuitState.HALF_OPEN:
            self._consecutive_successes += 1
            if self._consecutive_successes >= self.half_open_success_threshold:
                self._state = CircuitState.CLOSED
                self._consecutive_failures = 0
                self._consecutive_successes = 0
                self._last_state_change = time.time()
        elif current_state == CircuitState.CLOSED:
            self._consecutive_failures = 0

    def record_failure(self) -> None:
        """Records a failed attempt, potentially tripping the circuit to OPEN."""
        current_state = self.state
        self._last_failure_time = time.time()

        if current_state == CircuitState.HALF_OPEN:
            # Immediate trip back to OPEN if probing fails
            self._state = CircuitState.OPEN
            self._consecutive_successes = 0
            self._last_state_change = time.time()
        elif current_state == CircuitState.CLOSED:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._last_state_change = time.time()

    def reset(self) -> None:
        """Manually forces the circuit breaker back to CLOSED healthy state."""
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._last_state_change = time.time()
        self._last_failure_time = None
