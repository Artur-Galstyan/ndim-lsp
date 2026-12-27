import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


class SequenceModel(eqx.Module):
    cell: eqx.nn.GRUCell
    readout: eqx.nn.Linear
    hidden_size: int

    def __init__(self, input_size, hidden_size, output_size, key):
        cell_key, out_key = jax.random.split(key)
        self.cell = eqx.nn.GRUCell(input_size, hidden_size, key=cell_key)
        self.readout = eqx.nn.Linear(hidden_size, output_size, key=out_key)
        self.hidden_size = hidden_size

    def __call__(self, xs: Float[Array, "time features"]):
        def step(h, x):
            h = self.cell(x, h)
            return h, h

        h0 = jnp.zeros(self.hidden_size)
        last, hs = jax.lax.scan(step, h0, xs)
        outputs = jax.vmap(self.readout)(hs)
        return outputs, last


def vanilla_rnn(params, xs):
    w_xh, w_hh, b = params
    h = jnp.zeros(w_hh.shape[0])
    states = []
    for x in xs:  # no shape: no proof that a function result is an array
        h = jnp.tanh(x @ w_xh + h @ w_hh + b)  # no shape: no proof that a function result is an array
        states.append(h)
    return jnp.stack(states)


def sine_batch(key, batch, length):
    phase_key, freq_key = jax.random.split(key)
    phase = jax.random.uniform(phase_key, (batch, 1)) * 2 * jnp.pi
    freq = jax.random.uniform(freq_key, (batch, 1), minval=0.5, maxval=2.0)
    t = jnp.linspace(0, 4 * jnp.pi, length + 1)
    wave = jnp.sin(freq * t + phase)
    inputs = wave[:, :-1, None]
    targets = wave[:, 1:, None]
    return inputs, targets


def loss_fn(model, inputs, targets):
    outputs, _ = jax.vmap(model)(inputs)  # no shape: jax.tree.map over a model
    mask = jnp.arange(inputs.shape[1]) >= 5
    squared = (outputs - targets) ** 2 * mask[None, :, None]  # no shape: jax.tree.map over a model
    return squared.sum() / (mask.sum() * inputs.shape[0])


key = jax.random.PRNGKey(3)
data_key, model_key, rnn_key = jax.random.split(key, 3)
inputs, targets = sine_batch(data_key, 16, 40)
model = SequenceModel(1, 24, 1, model_key)
loss, grads = eqx.filter_value_and_grad(loss_fn)(model, inputs, targets)
model = jax.tree.map(lambda p, g: p - 0.01 * g if eqx.is_array(p) else p, model, grads)

outputs, final_state = jax.vmap(model)(inputs)  # no shape: jax.tree.map over a model
errors = jnp.abs(outputs - targets).mean(axis=(0, 2))  # no shape: jax.tree.map over a model
worst = jnp.argsort(errors)[-3:]  # no shape: jax.tree.map over a model

k1, k2 = jax.random.split(rnn_key)
params = (jax.random.normal(k1, (1, 12)), 0.5 * jnp.eye(12), jnp.zeros(12))
states = vanilla_rnn(params, inputs[0])  # no shape: a list that grows in a loop
batched_states = jax.vmap(vanilla_rnn, in_axes=(None, 0))(params, inputs)  # no shape: a list that grows in a loop
print(loss, final_state.shape, worst, states.shape, batched_states.shape)
