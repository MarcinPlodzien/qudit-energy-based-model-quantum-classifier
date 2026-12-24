"""A two-level example of the energy-loss derivative, requiring only NumPy.

Three operators represent one pixel and two labels. The derivative shown
is for the coefficient of sigma_y in the pixel operator. No image downloads
or hardware drivers are needed. All quantities are dimensionless.
"""

import numpy as np

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
labels = np.array([[0.9, -0.9], [-1.1, 1.1]])
class_ops = np.stack([0.5 * X + 0.12 * Z, 0.4 * Y - 0.3 * Z])
gamma = 1.6


def example(theta):
    """Calculate the loss and its gradient from three binary basis distributions."""
    shifted = 0.23 * X + theta * Y + 0.6 * Z - 0.35 * I
    dy = class_ops - labels[:, :, None, None] * I
    H = 0.5 * (shifted @ shifted + (dy @ dy).sum(1))
    # Diagonalisation only simulates the state preparation, once per candidate.
    psi = np.linalg.eigh(H)[1][..., 0]
    states = []
    for v in psi:
        rho = I.astype(complex) / 2
        for operator in (X, Y, Z):
            values, basis = np.linalg.eigh(operator)
            probability = abs(basis.conj().T @ v) ** 2
            rho += 0.5 * (values @ probability) * operator
        states.append(rho)
    # From here on only reconstructed projectors and known parameters enter.
    energy = np.trace(states @ H, axis1=-2, axis2=-1).real
    derivative = 0.5 * (shifted @ Y + Y @ shifted)
    de = np.trace(states @ derivative, axis1=-2, axis2=-1).real
    weights = np.exp(-gamma * (energy - energy.min()))
    p = weights / weights.sum()
    # The true class is zero. Its score competes with the conditional average.
    return -np.log(p[0]), gamma * (de[0] - p @ de)


if __name__ == "__main__":
    theta, h = 0.32, 1.0e-5
    loss, g = example(theta)
    numeric = (example(theta + h)[0] - example(theta - h)[0]) / (2 * h)
    np.testing.assert_allclose(g, numeric, atol=1.0e-9, rtol=0)
    print(f"loss {loss:.8f}   measured gradient {g:.8f}   finite difference {numeric:.8f}")
