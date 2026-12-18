"""The three heat-control problems and their reference terminal adjoints."""

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import LinearOperator, cg, splu


PROBLEMS = ("rectangle", "interface", "affine")
ALPHA = {"rectangle": 1_000.0, "interface": 10_000.0, "affine": 10_000.0}


def grid(n=64):
    """Interior nodes; array axis 0 is the first spatial coordinate."""
    nodes = np.arange(1, n + 1) * (1.0 / (n + 1))
    return np.meshgrid(nodes, nodes, indexing="ij")


def diffusivity(problem, mu, x, y):
    if problem == "rectangle":
        return np.ones_like(x)
    if problem == "interface":
        return np.where(x < mu[0], 1.0, 10.0)
    coefficient = np.ones_like(x)
    for m, theta in enumerate(mu[2:], start=1):
        a, b = (m + 2) // 2, (m + 3) // 2
        sx = np.where((x == 0) | (x == 1), 0.0, np.sin(a * np.pi * x))
        sy = np.where((y == 0) | (y == 1), 0.0, np.sin(b * np.pi * y))
        coefficient += 0.1 * theta / m**2 * sx * sy
    return coefficient


def target(problem, mu, x, y):
    if problem == "rectangle":
        return ((np.abs(x - mu[0]) <= 0.15)
                & (np.abs(y - mu[1]) <= 0.10)).astype(np.float64)
    center = mu[1:3] if problem == "interface" else mu[:2]
    distance = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    return (distance <= 0.15).astype(np.float64)


def fields(problem, mu, n=64):
    """CNN inputs: target, followed by diffusivity for the two ball problems."""
    x, y = grid(n)
    channels = [target(problem, mu, x, y)]
    if problem != "rectangle":
        channels.append(diffusivity(problem, mu, x, y))
    return np.stack(channels).astype(np.float32)


def assemble(problem, mu, n=64):
    """Conservative five-point diffusion matrix with harmonic face averages."""
    h = 1.0 / (n + 1)
    nodes = np.r_[0.0, np.arange(1, n + 1) * h, 1.0]
    x, y = np.meshgrid(nodes, nodes, indexing="ij")
    kappa = diffusivity(problem, mu, x, y)
    rows, columns, values = [], [], []

    def harmonic(a, b):
        return 2.0 * a * b / (a + b)

    for i in range(n):
        for j in range(n):
            k = i * n + j
            left = harmonic(kappa[i, j + 1], kappa[i + 1, j + 1])
            right = harmonic(kappa[i + 1, j + 1], kappa[i + 2, j + 1])
            bottom = harmonic(kappa[i + 1, j], kappa[i + 1, j + 1])
            top = harmonic(kappa[i + 1, j + 1], kappa[i + 1, j + 2])
            rows.append(k)
            columns.append(k)
            values.append(-(left + right + bottom + top) / h**2)
            for valid, neighbor, face in ((i > 0, k - n, left),
                                          (i < n - 1, k + n, right),
                                          (j > 0, k - 1, bottom),
                                          (j < n - 1, k + 1, top)):
                if valid:
                    rows.append(k)
                    columns.append(neighbor)
                    values.append(face / h**2)
    return coo_matrix((values, (rows, columns)), shape=(n * n, n * n)).tocsr()


class Reference:
    """Solve (I + alpha W) phi = -alpha x^T in double precision.

    W is the Gramian of 400 Crank--Nicolson steps with midpoint controls.
    Its action uses backward and forward sparse sweeps, without forming W.
    """

    def __init__(self, problem, n=64, nt=400):
        self.problem, self.n, self.nt = problem, n, nt
        self.alpha, self.dt = ALPHA[problem], 1.0 / nt
        x, y = grid(n)
        self.control = (np.ones(n * n) if problem == "rectangle" else
                        ((x >= 0.2) & (x <= 0.8)
                         & (y >= 0.2) & (y <= 0.8)).ravel().astype(float))
        self.constant_stepper = None

    def stepper(self, mu):
        if self.constant_stepper is not None:
            return self.constant_stepper
        diffusion = assemble(self.problem, mu, self.n)
        identity = eye(self.n * self.n, format="csr")
        lu = splu((identity - self.dt / 2 * diffusion).tocsc())
        explicit = (identity + self.dt / 2 * diffusion).tocsr()
        if self.problem == "rectangle":
            self.constant_stepper = lu, explicit
        return lu, explicit

    def solve(self, mu):
        lu, explicit = self.stepper(mu)

        def step(value):
            return lu.solve(explicit @ value)

        def gramian(value):
            adjoint = np.empty((self.nt, self.n * self.n))
            adjoint[0] = lu.solve(value)
            for k in range(1, self.nt):
                adjoint[k] = step(adjoint[k - 1])
            state = np.zeros(self.n * self.n)
            for k in range(self.nt - 1, -1, -1):
                state = self.control * adjoint[k] + step(state)
            return self.dt * lu.solve(state)

        operator = LinearOperator((self.n**2, self.n**2), dtype=np.float64,
                                  matvec=lambda value: value + self.alpha * gramian(value))
        x, y = grid(self.n)
        rhs = -self.alpha * target(self.problem, mu, x, y).ravel()
        phi, info = cg(operator, rhs, rtol=1e-8, maxiter=2000)
        if info != 0:
            raise RuntimeError(f"Reference CG failed for {self.problem}: info={info}")
        return phi.reshape(1, self.n, self.n)
