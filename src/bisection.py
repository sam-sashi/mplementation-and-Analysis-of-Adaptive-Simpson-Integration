
from math import isfinite
from typing import Callable


def bisection(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-6,
    max_iter: int = 100
) -> dict:

    if not callable(f):
        raise TypeError("f must be a callable function.")

    if not isfinite(a) or not isfinite(b):
        raise ValueError("Interval endpoints must be finite.")

    if a >= b:
        raise ValueError("a must be smaller than b.")

    if not isfinite(tol) or tol <= 0:
        raise ValueError("Tolerance must be a positive finite number.")

    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer.")

    fa = float(f(a))
    fb = float(f(b))

    if not isfinite(fa) or not isfinite(fb):
        raise ValueError("Function values must be finite.")

    if fa == 0:
        return {
            "root": a,
            "iterations": 0,
            "converged": True,
            "function_value": fa,
            "error_bound": 0.0,
            "history": []
        }

    if fb == 0:
        return {
            "root": b,
            "iterations": 0,
            "converged": True,
            "function_value": fb,
            "error_bound": 0.0,
            "history": []
        }

    if (fa > 0) == (fb > 0):
        raise ValueError(
            "The function must have opposite signs at the interval endpoints."
        )

    history = []

    for iteration in range(1, max_iter + 1):

        midpoint = a + (b - a) / 2
        fm = float(f(midpoint))

        if not isfinite(fm):
            raise ValueError("Function returned a non-finite value.")

        error_bound = (b - a) / 2

        history.append({
            "iteration": iteration,
            "a": a,
            "b": b,
            "midpoint": midpoint,
            "f_midpoint": fm,
            "error_bound": error_bound
        })

        if abs(fm) <= tol or error_bound <= tol:

            return {
                "root": midpoint,
                "iterations": iteration,
                "converged": True,
                "function_value": fm,
                "error_bound": error_bound,
                "history": history
            }

        if (fa > 0) != (fm > 0):
            b = midpoint
            fb = fm
        else:
            a = midpoint
            fa = fm

    root = a + (b - a) / 2

    return {
        "root": root,
        "iterations": max_iter,
        "converged": False,
        "function_value": float(f(root)),
        "error_bound": (b - a) / 2,
        "history": history
    }


if __name__ == "__main__":

    def function(x):
        return x**3 - x - 2

    result = bisection(
        f=function,
        a=1,
        b=2,
        tol=1e-6,
        max_iter=100
    )

    print("Bisection Method Results")
    print("-" * 35)
    print(f"Root: {result['root']:.8f}")
    print(f"Iterations: {result['iterations']}")
    print(f"Converged: {result['converged']}")
    print(f"Function value: {result['function_value']:.8e}")
    print(f"Error bound: {result['error_bound']:.8e}")
