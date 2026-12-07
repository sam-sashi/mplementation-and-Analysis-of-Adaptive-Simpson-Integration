
import pytest

from src.bisection import bisection


def test_finds_root_of_polynomial():
    f = lambda x: x**3 - x - 2

    result = bisection(f, 1, 2)

    assert result["converged"] is True
    assert abs(result["root"] - 1.5213797) < 1e-5
    assert abs(result["function_value"]) <= 1e-6


@pytest.mark.parametrize(
    "a, b, expected_root",
    [
        (1, 2, 1),
        (1, 2, 2),
    ]
)
def test_detects_endpoint_roots(a, b, expected_root):
    f = lambda x: x - expected_root

    result = bisection(f, a, b)

    assert result["root"] == expected_root
    assert result["iterations"] == 0
    assert result["converged"] is True


def test_rejects_interval_without_sign_change():
    f = lambda x: x**2 + 1

    with pytest.raises(ValueError):
        bisection(f, -1, 1)


def test_rejects_invalid_interval():
    f = lambda x: x - 1

    with pytest.raises(ValueError):
        bisection(f, 2, 1)


def test_rejects_non_positive_tolerance():
    f = lambda x: x - 1

    with pytest.raises(ValueError):
        bisection(f, 0, 2, tol=0)


@pytest.mark.parametrize("max_iter", [0, -1, True])
def test_rejects_invalid_max_iterations(max_iter):
    f = lambda x: x - 1

    with pytest.raises(ValueError):
        bisection(f, 0, 2, max_iter=max_iter)


def test_rejects_non_finite_endpoint_values():
    f = lambda x: float("inf") if x == 2 else x - 1.5

    with pytest.raises(ValueError):
        bisection(f, 1, 2)


def test_rejects_non_finite_midpoint_value():
    f = lambda x: float("nan") if x == 1.5 else x - 1.5

    with pytest.raises(ValueError):
        bisection(f, 1, 2)


def test_stops_after_max_iterations():
    f = lambda x: x**2 - 2

    result = bisection(f, 1, 2, tol=1e-12, max_iter=1)

    assert result["converged"] is False
    assert result["iterations"] == 1
    assert len(result["history"]) == 1
