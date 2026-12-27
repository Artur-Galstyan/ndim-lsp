from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.training import train_state


class ResidualMLP(nn.Module):
    features: Sequence[int]
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x, train: bool = True):
        x = nn.Dense(self.features[0])(x)  # no shape: a layer size from a list field
        for width in self.features[1:]:
            residual = nn.Dense(width)(x)  # no shape: a layer size from a list field
            h = nn.LayerNorm()(x)  # no shape: a layer size from a list field
            h = nn.gelu(nn.Dense(width)(h))  # no shape: a layer size from a list field
            h = nn.Dropout(self.dropout_rate, deterministic=not train)(h)  # no shape: a layer size from a list field
            x = residual + h  # no shape: a layer size from a list field
        return x


class ImageRegressor(nn.Module):
    hidden: int = 32

    def setup(self):
        self.conv = nn.Conv(features=8, kernel_size=(3, 3), strides=(2, 2))
        self.body = ResidualMLP([self.hidden, self.hidden])
        self.head = nn.Dense(1)

    def __call__(self, images, train: bool = True):
        x = nn.relu(self.conv(images))
        x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2))
        x = x.reshape((x.shape[0], -1))
        x = self.body(x, train=train)  # no shape: a layer size from a list field
        out = self.head(x)  # no shape: a layer size from a list field
        return out.squeeze(-1)


def create_state(rng, model, lr):
    dummy = jnp.ones((1, 16, 16, 3))
    variables = model.init(rng, dummy, train=False)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
    return train_state.TrainState.create(apply_fn=model.apply, params=variables["params"], tx=tx)


@jax.jit
def train_step(state, images, targets, dropout_rng):
    def loss_fn(params):
        preds = state.apply_fn({"params": params}, images, rngs={"dropout": dropout_rng})  # no shape: TrainState.apply_fn
        return jnp.mean((preds - targets) ** 2)

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss


if __name__ == "__main__":
    rng = jax.random.PRNGKey(0)
    rng, init_rng, img_rng = jax.random.split(rng, 3)
    model = ImageRegressor()
    state = create_state(init_rng, model, 1e-3)

    images = jax.random.uniform(img_rng, (12, 16, 16, 3))
    targets = images.mean(axis=(1, 2, 3))
    for i in range(5):
        rng, dropout_rng = jax.random.split(rng)
        state, loss = train_step(state, images, targets, dropout_rng)

    preds = model.apply({"params": state.params}, images, train=False)  # no shape: a layer size from a list field
    residuals = preds - targets  # no shape: a layer size from a list field
    kernel = state.params["head"]["kernel"]  # no shape: the parameters of a flax model
    print(loss, residuals.std(), kernel.shape)
