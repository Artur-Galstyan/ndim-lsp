import einops
import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray


class MultiHeadAttention(eqx.Module):
    qkv: eqx.nn.Linear
    out: eqx.nn.Linear
    n_heads: int = eqx.field(static=True)

    def __init__(self, d_model: int, n_heads: int, *, key: PRNGKeyArray):
        k1, k2 = jax.random.split(key)
        self.qkv = eqx.nn.Linear(d_model, 3 * d_model, use_bias=False, key=k1)
        self.out = eqx.nn.Linear(d_model, d_model, key=k2)
        self.n_heads = n_heads

    def __call__(
        self, x: Float[Array, "seq d_model"], mask: Bool[Array, "seq seq"]
    ) -> Float[Array, "seq d_model"]:
        qkv = jax.vmap(self.qkv)(x)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = rearrange(q, "s (h d) -> h s d", h=self.n_heads)
        k = rearrange(k, "s (h d) -> h s d", h=self.n_heads)
        v = rearrange(v, "s (h d) -> h s d", h=self.n_heads)
        scores = einops.einsum(q, k, "h q d, h k d -> h q k") / jnp.sqrt(q.shape[-1])
        scores = jnp.where(mask, scores, -jnp.inf)
        weights = jax.nn.softmax(scores, axis=-1)
        attended = jnp.einsum("hqk,hkd->hqd", weights, v)
        merged = rearrange(attended, "h s d -> s (h d)")
        return jax.vmap(self.out)(merged)


class Block(eqx.Module):
    attn: MultiHeadAttention
    norm1: eqx.nn.LayerNorm
    norm2: eqx.nn.LayerNorm
    mlp: eqx.nn.MLP

    def __init__(self, d_model, n_heads, *, key):
        k1, k2 = jax.random.split(key)
        self.attn = MultiHeadAttention(d_model, n_heads, key=k1)
        self.norm1 = eqx.nn.LayerNorm(d_model)
        self.norm2 = eqx.nn.LayerNorm(d_model)
        self.mlp = eqx.nn.MLP(d_model, d_model, 4 * d_model, 1, activation=jax.nn.gelu, key=k2)

    def __call__(self, x, mask):
        h = jax.vmap(self.norm1)(x)
        x = x + self.attn(h, mask)
        h = jax.vmap(self.norm2)(x)
        x = x + jax.vmap(self.mlp)(h)
        return x


class TinyGPT(eqx.Module):
    tokens: eqx.nn.Embedding
    positions: Float[Array, "max_len d_model"]
    blocks: list[Block]
    norm: eqx.nn.LayerNorm

    def __init__(self, vocab, max_len, d_model, n_heads, depth, *, key):
        tkey, pkey, *bkeys = jax.random.split(key, depth + 2)
        self.tokens = eqx.nn.Embedding(vocab, d_model, key=tkey)
        self.positions = 0.02 * jax.random.normal(pkey, (max_len, d_model))
        self.blocks = [Block(d_model, n_heads, key=k) for k in bkeys]
        self.norm = eqx.nn.LayerNorm(d_model)

    def __call__(self, ids: Int[Array, "seq"]) -> Float[Array, "seq vocab"]:
        seq_len = ids.shape[0]
        x = jax.vmap(self.tokens)(ids)
        x = x + self.positions[:seq_len]
        mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))
        for block in self.blocks:
            x = block(x, mask)
        x = jax.vmap(self.norm)(x)
        logits = x @ self.tokens.weight.T  # no shape: the weight of a layer
        return logits


def next_token_loss(model, batch: Int[Array, "batch seq"]):
    inputs, targets = batch[:, :-1], batch[:, 1:]
    logits = jax.vmap(model)(inputs)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    picked = jnp.take_along_axis(log_probs, targets[..., None], axis=-1).squeeze(-1)
    return -picked.mean()


if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    model_key, data_key, sample_key = jax.random.split(key, 3)
    model = TinyGPT(vocab=50, max_len=16, d_model=32, n_heads=4, depth=2, key=model_key)
    batch = jax.random.randint(data_key, (4, 13), 0, 50)
    loss = next_token_loss(model, batch)
    logits = model(batch[0])
    next_id = jax.random.categorical(sample_key, logits[-1])
    longer = jnp.append(batch[0], next_id)
    print(loss, longer.shape)
