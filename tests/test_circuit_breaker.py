import time

import pytest

from llmgateway.circuit_breaker import CircuitBreaker, CircuitState


def test_circuit_breaker_initially_closed():
    cb = CircuitBreaker(name="test-model", failure_threshold=3, recovery_timeout=1.0)
    assert cb.state == CircuitState.CLOSED
    assert cb.is_available is True
    assert cb.allow_request() is True
    assert cb.consecutive_failures == 0


def test_circuit_breaker_trips_to_open_after_threshold():
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=1.0)
    cb.record_failure()
    assert cb.state == CircuitState.CLOSED
    assert cb.consecutive_failures == 1

    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert cb.is_available is False
    assert cb.allow_request() is False


def test_circuit_breaker_success_resets_failure_count():
    cb = CircuitBreaker(failure_threshold=2)
    cb.record_failure()
    assert cb.consecutive_failures == 1

    cb.record_success()
    assert cb.consecutive_failures == 0
    assert cb.state == CircuitState.CLOSED


def test_circuit_breaker_transitions_to_half_open_after_timeout():
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.05)
    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    time.sleep(0.06)
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.is_available is True
    assert cb.allow_request() is True


def test_circuit_breaker_half_open_success_closes_circuit():
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.05, half_open_success_threshold=2)
    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    time.sleep(0.06)
    assert cb.state == CircuitState.HALF_OPEN

    # First success in half-open
    cb.record_success()
    assert cb.state == CircuitState.HALF_OPEN

    # Second success in half-open reaches threshold -> CLOSED
    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.is_available is True


def test_circuit_breaker_half_open_failure_reopens_circuit():
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.05)
    cb.record_failure()
    time.sleep(0.06)
    assert cb.state == CircuitState.HALF_OPEN

    # Failure during trial probe immediately trips back to OPEN
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert cb.is_available is False


def test_circuit_breaker_manual_reset():
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=100.0)
    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    cb.reset()
    assert cb.state == CircuitState.CLOSED
    assert cb.consecutive_failures == 0
    assert cb.is_available is True


def test_circuit_breaker_invalid_params():
    with pytest.raises(ValueError):
        CircuitBreaker(failure_threshold=0)
    with pytest.raises(ValueError):
        CircuitBreaker(recovery_timeout=-1.0)
    with pytest.raises(ValueError):
        CircuitBreaker(half_open_success_threshold=0)
