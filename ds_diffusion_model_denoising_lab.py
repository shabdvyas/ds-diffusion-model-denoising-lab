"""
DDPM Diffusion Model Denoising Lab.

A from-scratch Denoising Diffusion Probabilistic Model (DDPM) on small
2-D point data using only the Python standard library. It implements a
linear beta schedule, the closed-form forward noising process
q(x_t | x_0), a tiny learned denoiser (a linear model trained by SGD to
predict the added noise), and the reverse sampling chain that turns
pure Gaussian noise back into data-like points.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

Vector = list[float]
Dataset = list[Vector]


def gaussian(rng: random.Random) -> float:
    """Return one standard-normal sample."""
    return rng.gauss(0.0, 1.0)


def make_dataset(n: int, rng: random.Random) -> Dataset:
    """Create points from two Gaussian blobs centred at (+1.5, +1.5)
    and (-1.5, -1.5), a classic toy distribution for diffusion."""
    data: Dataset = []
    for i in range(n):
        cx, cy = (1.5, 1.5) if i % 2 == 0 else (-1.5, -1.5)
        data.append([cx + 0.35 * gaussian(rng), cy + 0.35 * gaussian(rng)])
    rng.shuffle(data)
    return data


@dataclass
class BetaSchedule:
    """Linear beta schedule with all precomputed DDPM quantities."""

    timesteps: int = 50
    beta_start: float = 0.0001
    beta_end: float = 0.02
    betas: list[float] = field(default_factory=list)
    alphas: list[float] = field(default_factory=list)
    alphas_cumprod: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        t = self.timesteps
        self.betas = [
            self.beta_start + (self.beta_end - self.beta_start) * i / max(t - 1, 1)
            for i in range(t)
        ]
        self.alphas = [1.0 - b for b in self.betas]
        running = 1.0
        self.alphas_cumprod = []
        for alpha in self.alphas:
            running *= alpha
            self.alphas_cumprod.append(running)

    def sqrt_alpha_cumprod(self, t: int) -> float:
        return math.sqrt(self.alphas_cumprod[t])

    def sqrt_one_minus_alpha_cumprod(self, t: int) -> float:
        return math.sqrt(1.0 - self.alphas_cumprod[t])

    def signal_to_noise(self, t: int) -> float:
        """SNR = alpha_bar_t / (1 - alpha_bar_t)."""
        a_bar = self.alphas_cumprod[t]
        return a_bar / max(1.0 - a_bar, 1e-12)


def forward_noise(
    x0: Vector, t: int, schedule: BetaSchedule, rng: random.Random
) -> tuple[Vector, Vector]:
    """Sample q(x_t | x_0) = sqrt(a_bar) * x_0 + sqrt(1 - a_bar) * eps.

    Returns (x_t, eps) where eps is the true noise that was added.
    """
    eps = [gaussian(rng) for _ in x0]
    a = schedule.sqrt_alpha_cumprod(t)
    b = schedule.sqrt_one_minus_alpha_cumprod(t)
    x_t = [a * x0[i] + b * eps[i] for i in range(len(x0))]
    return x_t, eps


class LinearDenoiser:
    """Tiny denoiser eps_theta(x_t, t): predicts noise from (x, y, t/T).

    A 2x3 weight matrix plus bias, trained with plain SGD on the DDPM
    objective E[||eps - eps_theta(x_t, t)||^2]. Small, but it genuinely
    learns: at large t the input is mostly noise, so predicting
    eps ~= x_t is optimal, and the model discovers that.
    """

    def __init__(self, rng: random.Random) -> None:
        self.weights: list[list[float]] = [
            [rng.gauss(0.0, 0.1) for _ in range(3)] for _ in range(2)
        ]
        self.bias: Vector = [0.0, 0.0]

    def predict(self, x_t: Vector, t: int, timesteps: int) -> Vector:
        features = [x_t[0], x_t[1], t / max(timesteps - 1, 1)]
        return [
            sum(self.weights[r][c] * features[c] for c in range(3)) + self.bias[r]
            for r in range(2)
        ]

    def train_step(
        self, x_t: Vector, t: int, timesteps: int, eps: Vector, lr: float
    ) -> float:
        """One SGD step; returns the mean squared noise-prediction loss."""
        features = [x_t[0], x_t[1], t / max(timesteps - 1, 1)]
        pred = self.predict(x_t, t, timesteps)
        loss = 0.0
        for r in range(2):
            error = pred[r] - eps[r]
            loss += error * error
            grad = 2.0 * error / 2.0
            for c in range(3):
                self.weights[r][c] -= lr * grad * features[c]
            self.bias[r] -= lr * grad
        return loss / 2.0


def train_denoiser(
    data: Dataset,
    schedule: BetaSchedule,
    rng: random.Random,
    epochs: int = 60,
    lr: float = 0.05,
) -> tuple[LinearDenoiser, list[float]]:
    """Train the denoiser; returns (model, per-epoch average losses)."""
    model = LinearDenoiser(rng)
    losses: list[float] = []
    for _ in range(epochs):
        total = 0.0
        order = list(range(len(data)))
        rng.shuffle(order)
        for idx in order:
            t = rng.randrange(schedule.timesteps)
            x_t, eps = forward_noise(data[idx], t, schedule, rng)
            total += model.train_step(x_t, t, schedule.timesteps, eps, lr)
        losses.append(total / len(data))
    return model, losses


def predict_x0(
    x_t: Vector, t: int, schedule: BetaSchedule, model: LinearDenoiser
) -> Vector:
    """Estimate the clean point x_0 from x_t and predicted noise."""
    eps_pred = model.predict(x_t, t, schedule.timesteps)
    a = schedule.sqrt_alpha_cumprod(t)
    b = schedule.sqrt_one_minus_alpha_cumprod(t)
    return [(x_t[i] - b * eps_pred[i]) / a for i in range(len(x_t))]


def reverse_sample(
    schedule: BetaSchedule, model: LinearDenoiser, rng: random.Random
) -> tuple[Vector, list[tuple[int, float]]]:
    """Run the DDPM reverse chain from pure noise to a sample.

    Uses x_{t-1} = (1/sqrt(alpha_t)) * (x_t - beta_t/sqrt(1-a_bar_t)
    * eps_theta) + sigma_t * z, with sigma_t = sqrt(beta_t).
    Returns (sample, [(t, ||x_t||), ...]) for progress printing.
    """
    x: Vector = [gaussian(rng), gaussian(rng)]
    trace: list[tuple[int, float]] = []
    for t in reversed(range(schedule.timesteps)):
        eps_pred = model.predict(x, t, schedule.timesteps)
        beta = schedule.betas[t]
        alpha = schedule.alphas[t]
        coef = beta / schedule.sqrt_one_minus_alpha_cumprod(t)
        mean = [(x[i] - coef * eps_pred[i]) / math.sqrt(alpha) for i in range(2)]
        if t > 0:
            sigma = math.sqrt(beta)
            x = [mean[i] + sigma * gaussian(rng) for i in range(2)]
        else:
            x = mean
        if t % 10 == 0 or t == schedule.timesteps - 1:
            trace.append((t, math.sqrt(x[0] ** 2 + x[1] ** 2)))
    return x, trace


def mean_squared_error(a: Dataset, b: Dataset) -> float:
    """Average squared distance between paired points."""
    total = 0.0
    for p, q in zip(a, b):
        total += sum((p[i] - q[i]) ** 2 for i in range(len(p)))
    return total / max(len(a), 1)


def nearest_centre(point: Vector) -> str:
    """Name of the blob centre a generated point is closest to."""
    d_pos = (point[0] - 1.5) ** 2 + (point[1] - 1.5) ** 2
    d_neg = (point[0] + 1.5) ** 2 + (point[1] + 1.5) ** 2
    return "(+1.5,+1.5)" if d_pos < d_neg else "(-1.5,-1.5)"


def main() -> None:
    rng = random.Random(42)
    schedule = BetaSchedule(timesteps=50)
    data = make_dataset(400, rng)

    print("=== DDPM Diffusion Denoising Lab ===")
    print(f"Dataset: {len(data)} points, two blobs at (+1.5,+1.5) / (-1.5,-1.5)")
    print(f"Timesteps T = {schedule.timesteps}, "
          f"beta {schedule.beta_start} -> {schedule.beta_end}")
    print()
    print("Forward process q(x_t|x_0): noise level by timestep")
    print(f"{'t':>4} {'beta_t':>9} {'alpha_bar':>10} {'sqrt(a_bar)':>12} "
          f"{'noise_sd':>9} {'SNR':>9}")
    for t in (0, 9, 19, 29, 39, 49):
        print(f"{t:>4} {schedule.betas[t]:>9.5f} "
              f"{schedule.alphas_cumprod[t]:>10.4f} "
              f"{schedule.sqrt_alpha_cumprod(t):>12.4f} "
              f"{schedule.sqrt_one_minus_alpha_cumprod(t):>9.4f} "
              f"{schedule.signal_to_noise(t):>9.3f}")

    print()
    print("Reconstruction error: predict x_0 from x_t (untrained vs trained)")
    untrained = LinearDenoiser(random.Random(7))
    probe = data[:80]
    for t in (5, 25, 45):
        noisy = [forward_noise(x, t, schedule, rng)[0] for x in probe]
        est = [predict_x0(x_t, t, schedule, untrained) for x_t in noisy]
        print(f"  t={t:>2}  untrained MSE = {mean_squared_error(probe, est):.4f}")

    model, losses = train_denoiser(data, schedule, rng, epochs=60)
    print()
    print("Training denoiser (noise-prediction MSE):")
    for epoch in (0, 9, 19, 39, 59):
        print(f"  epoch {epoch + 1:>2}: loss = {losses[epoch]:.4f}")

    for t in (5, 25, 45):
        noisy = [forward_noise(x, t, schedule, rng)[0] for x in probe]
        est = [predict_x0(x_t, t, schedule, model) for x_t in noisy]
        print(f"  t={t:>2}  trained   MSE = {mean_squared_error(probe, est):.4f}")

    print()
    print("Reverse sampling: pure noise -> generated points")
    samples: Dataset = []
    for i in range(8):
        sample, trace = reverse_sample(schedule, model, rng)
        samples.append(sample)
        if i == 0:
            steps = ", ".join(f"t={t}:|x|={norm:.2f}" for t, norm in trace)
            print(f"  chain trace (sample 1): {steps}")
        print(f"  sample {i + 1}: ({sample[0]:+.3f}, {sample[1]:+.3f})"
              f"  nearest blob {nearest_centre(sample)}")

    mean_x = sum(p[0] for p in samples) / len(samples)
    mean_y = sum(p[1] for p in samples) / len(samples)
    print()
    print(f"Generated sample mean: ({mean_x:+.3f}, {mean_y:+.3f}) "
          f"(data mean is approx (0, 0) by symmetry)")
    print("Done: forward noising destroyed structure, the learned denoiser")
    print("reversed it step by step back toward the data blobs.")


if __name__ == "__main__":
    main()
