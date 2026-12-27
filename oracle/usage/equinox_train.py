import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, Int, PyTree


class Classifier(eqx.Module):
    layers: list
    norm: eqx.nn.LayerNorm
    bias: Array

    def __init__(self, in_dim, hidden, classes, key):
        k1, k2, k3 = jax.random.split(key, 3)
        self.layers = [
            eqx.nn.Linear(in_dim, hidden, key=k1),
            eqx.nn.Linear(hidden, hidden, key=k2),
            eqx.nn.Linear(hidden, classes, key=k3),
        ]
        self.norm = eqx.nn.LayerNorm(hidden)
        self.bias = jnp.zeros(classes)

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = jax.nn.relu(layer(x))  # no shape: a list of layers
        x = self.norm(x)  # no shape: a list of layers
        return self.layers[-1](x) + self.bias


def make_spirals(key, points_per_class, classes):
    radius = jnp.linspace(0.05, 1.0, points_per_class)
    offsets = jnp.arange(classes) * 2 * jnp.pi / classes
    angles = radius[None, :] * 5.0 + offsets[:, None]
    angles = angles + 0.1 * jax.random.normal(key, angles.shape)
    xs = jnp.stack([radius * jnp.cos(angles), radius * jnp.sin(angles)], axis=-1)
    ys = jnp.repeat(jnp.arange(classes), points_per_class)
    return xs.reshape(-1, 2), ys


def loss_fn(model: Classifier, x: Float[Array, "batch 2"], y: Int[Array, "batch"]) -> Float[Array, ""]:
    logits = jax.vmap(model)(x)  # no shape: a list of layers
    losses = optax.softmax_cross_entropy_with_integer_labels(logits, y)  # no shape: a list of layers
    return jnp.mean(losses)


@eqx.filter_jit
def train_step(model: Classifier, opt_state: PyTree, x, y, optim):
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model, x, y)
    updates, opt_state = optim.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


@eqx.filter_jit
def accuracy(model, x, y):
    logits = jax.vmap(model)(x)  # no shape: a list of layers
    predictions = jnp.argmax(logits, axis=-1)  # no shape: a list of layers
    return jnp.mean(predictions == y)


def main(steps=20, batch_size=32, lr=1e-2, seed=0):
    key = jax.random.PRNGKey(seed)
    data_key, model_key, key = jax.random.split(key, 3)
    xs, ys = make_spirals(data_key, 50, 3)
    model = Classifier(2, 32, 3, model_key)
    optim = optax.adamw(lr)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))

    for step in range(steps):
        key, batch_key = jax.random.split(key)
        idx = jax.random.choice(batch_key, xs.shape[0], (batch_size,), replace=False)
        x, y = xs[idx], ys[idx]
        model, opt_state, loss = train_step(model, opt_state, x, y, optim)
        if step % 10 == 0:
            print(step, loss.item())

    acc = accuracy(model, xs, ys)  # no shape: a list of layers
    print("accuracy", acc)


if __name__ == "__main__":
    main()
