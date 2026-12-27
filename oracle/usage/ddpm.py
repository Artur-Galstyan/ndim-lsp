from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, Int, PRNGKeyArray


@dataclass
class Config:
    timesteps: int = 50
    data_dim: int = 2
    hidden: int = 64
    time_dim: int = 16
    batch_size: int = 32


class Schedule(eqx.Module):
    betas: Float[Array, "T"]
    alphas: Float[Array, "T"]
    alpha_bars: Float[Array, "T"]


def cosine_schedule(timesteps: int, s: float = 0.008) -> Schedule:
    steps = jnp.arange(timesteps + 1) / timesteps
    f = jnp.cos((steps + s) / (1 + s) * jnp.pi / 2) ** 2
    alpha_bars = f / f[0]
    betas = jnp.clip(1 - alpha_bars[1:] / alpha_bars[:-1], 1e-4, 0.999)
    alphas = 1.0 - betas
    return Schedule(betas, alphas, jnp.cumprod(alphas))


def time_embedding(t: Int[Array, ""], dim: int) -> Float[Array, "dim"]:
    half = dim // 2
    freqs = jnp.exp(-jnp.log(10_000.0) * jnp.arange(half) / half)
    args = t * freqs
    return jnp.concatenate([jnp.sin(args), jnp.cos(args)])


class Denoiser(eqx.Module):
    inp: eqx.nn.Linear
    time: eqx.nn.Linear
    mid: eqx.nn.Linear
    out: eqx.nn.Linear
    time_dim: int

    def __init__(self, cfg: Config, key: PRNGKeyArray):
        k1, k2, k3, k4 = jr.split(key, 4)
        self.inp = eqx.nn.Linear(cfg.data_dim, cfg.hidden, key=k1)
        self.time = eqx.nn.Linear(cfg.time_dim, cfg.hidden, key=k2)
        self.mid = eqx.nn.Linear(cfg.hidden, cfg.hidden, key=k3)
        self.out = eqx.nn.Linear(cfg.hidden, cfg.data_dim, key=k4)
        self.time_dim = cfg.time_dim

    def __call__(self, x, t):
        emb = self.time(time_embedding(t, self.time_dim))
        h = jax.nn.silu(self.inp(x) + emb)
        h = h + jax.nn.silu(self.mid(h))
        return self.out(h)


def q_sample(schedule, x0, t, noise):
    a_bar = schedule.alpha_bars[t][:, None]
    return jnp.sqrt(a_bar) * x0 + jnp.sqrt(1 - a_bar) * noise


def loss_fn(model, schedule, x0: Float[Array, "batch dim"], key):
    t_key, noise_key = jr.split(key)
    t = jr.randint(t_key, (x0.shape[0],), 0, len(schedule.betas))
    noise = jr.normal(noise_key, x0.shape)
    xt = q_sample(schedule, x0, t, noise)
    pred = jax.vmap(model)(xt, t)
    return jnp.mean((pred - noise) ** 2)


def sample(model, schedule, shape, key):
    timesteps = schedule.betas.shape[0]
    key, init_key = jr.split(key)
    x = jr.normal(init_key, shape)
    for t in reversed(range(timesteps)):
        key, step_key = jr.split(key)
        eps = jax.vmap(model, in_axes=(0, None))(x, jnp.array(t))
        coef = schedule.betas[t] / jnp.sqrt(1 - schedule.alpha_bars[t])
        mean = (x - coef * eps) / jnp.sqrt(schedule.alphas[t])
        z = jr.normal(step_key, x.shape) if t > 0 else jnp.zeros_like(x)
        x = mean + jnp.sqrt(schedule.betas[t]) * z
    return x


if __name__ == "__main__":
    cfg = Config()
    key = jr.PRNGKey(0)
    model_key, data_key, loss_key, sample_key = jr.split(key, 4)
    schedule = cosine_schedule(cfg.timesteps)
    model = Denoiser(cfg, model_key)
    theta = jr.uniform(data_key, (cfg.batch_size,)) * 2 * jnp.pi
    x0 = jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=1)
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model, schedule, x0, loss_key)
    samples = sample(model, schedule, (8, cfg.data_dim), sample_key)
    print(loss, samples.mean(axis=0))
