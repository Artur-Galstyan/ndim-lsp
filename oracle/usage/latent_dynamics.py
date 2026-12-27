from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

GRID = 12
WIDTH = 0.08
MAX_PUSH = 0.2
LATENT_DIM = 6
PUSH_DIM = 2


def move(ball: Float[Array, "... 2"], push: Float[Array, "... 2"]) -> Float[Array, "... 2"]:
    push = jnp.clip(push, -MAX_PUSH, MAX_PUSH)
    return jnp.clip(ball + push, 0.0, 1.0)


def draw(
    ball: Float[Array, "2"], grid: int = GRID, width: float = WIDTH
) -> Float[Array, "grid grid"]:
    cx, cy = ball
    ticks = (jnp.arange(grid) + 0.5) / grid
    xs, ys = jnp.meshgrid(ticks, ticks, indexing="xy")
    dist = (xs - cx) ** 2 + (ys - cy) ** 2
    return jnp.exp(-dist / (2 * width**2))


class Transitions(NamedTuple):
    balls: Float[Array, "n 2"]
    pushes: Float[Array, "n 2"]
    next_balls: Float[Array, "n 2"]
    frames: Float[Array, "n height width"]
    next_frames: Float[Array, "n height width"]


def sample_transitions(n: int, key: PRNGKeyArray) -> Transitions:
    ball_key, push_key = jax.random.split(key)
    balls = jax.random.uniform(ball_key, shape=(n, 2))
    pushes = jax.random.uniform(push_key, (n, 2), minval=-MAX_PUSH, maxval=MAX_PUSH)
    next_balls = eqx.filter_vmap(move, in_axes=0)(balls, pushes)
    frames = eqx.filter_vmap(draw)(balls)
    next_frames = jax.vmap(draw)(next_balls)
    return Transitions(balls, pushes, next_balls, frames, next_frames=next_frames)


class Encoder(eqx.Module):
    net: eqx.nn.MLP

    def __init__(self, key: PRNGKeyArray, grid: int = GRID, latent_dim: int = LATENT_DIM):
        self.net = eqx.nn.MLP(grid * grid, latent_dim, width_size=64, depth=2, key=key)

    def __call__(self, frame: Float[Array, "height width"]) -> Float[Array, "latent_dim"]:
        flat = frame.flatten()
        return self.net(flat)


class Dynamics(eqx.Module):
    net: eqx.nn.MLP

    def __init__(self, key: PRNGKeyArray, latent_dim: int = LATENT_DIM, push_dim: int = PUSH_DIM):
        self.net = eqx.nn.MLP(
            in_size=latent_dim + push_dim,
            out_size=latent_dim,
            width_size=64,
            depth=2,
            key=key,
        )

    def __call__(
        self, z: Float[Array, "latent_dim"], push: Float[Array, "push_dim"]
    ) -> Float[Array, "latent_dim"]:
        joined = jnp.concatenate([z, push])
        return z + self.net(joined)


def prediction_loss(models, data: Transitions):
    encoder, dynamics = models
    z = jax.vmap(encoder)(data.frames)
    target = jax.vmap(encoder)(data.next_frames)
    guess = jax.vmap(dynamics)(z, data.pushes)
    error = jnp.sum((guess - jax.lax.stop_gradient(target)) ** 2, axis=-1)
    return error.mean()


if __name__ == "__main__":
    data = sample_transitions(8, jax.random.key(0))
    frame = data.frames[0]
    push = data.pushes[0]

    enc_key, dyn_key = jax.random.split(jax.random.key(1))
    encoder = Encoder(enc_key)
    dynamics = Dynamics(dyn_key)

    latent = encoder(frame)
    predicted = dynamics(latent, push)
    print(latent.shape, predicted.shape)

    latents = jax.vmap(encoder)(data.frames)
    loss, grads = eqx.filter_value_and_grad(prediction_loss)((encoder, dynamics), data)
    print(latents.shape, loss)
