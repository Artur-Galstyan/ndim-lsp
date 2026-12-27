from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PairBatch:
    image: Float[Array, "batch image_dim"]
    text: Float[Array, "batch text_dim"]


class Projector(eqx.Module):
    hidden: eqx.nn.Linear
    out: eqx.nn.Linear

    def __init__(self, in_dim: int, embed_dim: int, *, key: PRNGKeyArray):
        k1, k2 = jax.random.split(key)
        self.hidden = eqx.nn.Linear(in_dim, 64, key=k1)
        self.out = eqx.nn.Linear(64, embed_dim, key=k2)

    def __call__(self, x: Float[Array, "in_dim"]) -> Float[Array, "embed_dim"]:
        return self.out(jax.nn.gelu(self.hidden(x)))


class DualEncoder(eqx.Module):
    image_proj: Projector
    text_proj: Projector
    log_temp: Array

    def __init__(self, image_dim, text_dim, embed_dim, key):
        image_key, text_key = jax.random.split(key)
        self.image_proj = Projector(image_dim, embed_dim, key=image_key)
        self.text_proj = Projector(text_dim, embed_dim, key=text_key)
        self.log_temp = jnp.log(jnp.array(1 / 0.07))

    def __call__(self, batch: PairBatch):
        image_emb = jax.vmap(self.image_proj)(batch.image)
        text_emb = jax.vmap(self.text_proj)(batch.text)
        return l2_normalize(image_emb), l2_normalize(text_emb), jnp.exp(self.log_temp)


def l2_normalize(x, axis=-1):
    norm = jnp.linalg.norm(x, axis=axis, keepdims=True)
    return x / jnp.maximum(norm, 1e-6)


def clip_loss(a: Float[Array, "n d"], b: Float[Array, "n d"], scale) -> Float[Array, ""]:
    logits = scale * a @ b.T
    labels = jnp.arange(a.shape[0])
    log_p_a = jax.nn.log_softmax(logits, axis=1)
    log_p_b = jax.nn.log_softmax(logits, axis=0)
    loss_a = -log_p_a[labels, labels]
    loss_b = -jnp.diag(log_p_b)
    return (loss_a + loss_b).mean() / 2


def nt_xent(z1, z2, temperature=0.5):
    n = z1.shape[0]
    z = jnp.concatenate([z1, z2], axis=0)
    sim = z @ z.T / temperature
    sim = jnp.where(jnp.eye(2 * n, dtype=bool), -jnp.inf, sim)
    positives = jnp.concatenate([jnp.diagonal(sim, offset=n), jnp.diagonal(sim, offset=-n)])
    denominators = jax.scipy.special.logsumexp(sim, axis=1)
    return jnp.mean(denominators - positives)


def total_loss(model, batch):
    image_emb, text_emb, scale = model(batch)
    return clip_loss(image_emb, text_emb, scale)


def main():
    key = jax.random.key(0)
    model_key, latent_key, image_key, text_key = jax.random.split(key, 4)
    latent = jax.random.normal(latent_key, (16, 5))
    image_map = jax.random.normal(image_key, (5, 48))
    text_map = jax.random.normal(text_key, (5, 24))
    batch = PairBatch(image=latent @ image_map, text=latent @ text_map)

    model = DualEncoder(48, 24, 32, model_key)
    loss, grads = eqx.filter_jit(eqx.filter_value_and_grad(total_loss))(model, batch)
    image_emb, text_emb, scale = model(batch)
    similarity = image_emb @ text_emb.T
    top = jax.lax.top_k(similarity, 3)[1]
    recall = jnp.any(top == jnp.arange(16)[:, None], axis=1).mean()
    simclr = nt_xent(image_emb, text_emb)
    print(loss, recall, simclr)


if __name__ == "__main__":
    main()
