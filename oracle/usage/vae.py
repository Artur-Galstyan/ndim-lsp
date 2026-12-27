import jax
import jax.numpy as jnp
from jax import grad, jit, random, value_and_grad

INPUT_DIM = 64
HIDDEN_DIM = 32
LATENT_DIM = 4


def init_layer(key, n_in, n_out):
    w_key, b_key = random.split(key)
    scale = jnp.sqrt(2.0 / n_in)
    w = scale * random.normal(w_key, (n_in, n_out))
    b = jnp.zeros((n_out,))
    return {"w": w, "b": b}


def init_params(key):
    keys = random.split(key, 5)
    return {
        "enc": init_layer(keys[0], INPUT_DIM, HIDDEN_DIM),
        "mu": init_layer(keys[1], HIDDEN_DIM, LATENT_DIM),
        "logvar": init_layer(keys[2], HIDDEN_DIM, LATENT_DIM),
        "dec1": init_layer(keys[3], LATENT_DIM, HIDDEN_DIM),
        "dec2": init_layer(keys[4], HIDDEN_DIM, INPUT_DIM),
    }


def dense(layer, x):
    return x @ layer["w"] + layer["b"]


def encode(params, x):
    h = jnp.tanh(dense(params["enc"], x))
    mu = dense(params["mu"], h)
    logvar = dense(params["logvar"], h)
    return mu, logvar


def reparameterize(key, mu, logvar):
    std = jnp.exp(0.5 * logvar)
    eps = random.normal(key, mu.shape)
    return mu + eps * std


def decode(params, z):
    h = jnp.tanh(dense(params["dec1"], z))
    return dense(params["dec2"], h)


def elbo_loss(params, x, key, beta=1.0):
    mu, logvar = encode(params, x)
    z = reparameterize(key, mu, logvar)
    logits = decode(params, z)
    bce = jnp.maximum(logits, 0) - logits * x + jnp.log1p(jnp.exp(-jnp.abs(logits)))
    recon = bce.sum(axis=-1)
    kl = -0.5 * jnp.sum(1 + logvar - mu**2 - jnp.exp(logvar), axis=-1)
    return jnp.mean(recon + beta * kl)


@jit
def step(params, x, key, lr=1e-3):
    loss, grads = value_and_grad(elbo_loss)(params, x, key)
    params = jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)
    return params, loss


if __name__ == "__main__":
    key = random.PRNGKey(0)
    key, params_key, data_key = random.split(key, 3)
    params = init_params(params_key)
    data = random.bernoulli(data_key, 0.3, (128, INPUT_DIM)).astype(jnp.float32)

    for epoch in range(3):
        for batch in jnp.split(data, 4):
            key, subkey = random.split(key)
            params, loss = step(params, batch, subkey)
        print(epoch, loss)

    mu, logvar = encode(params, data[:10])
    recon = jax.nn.sigmoid(decode(params, mu))
    grid = recon.reshape(2, 5, 8, 8).transpose(0, 2, 1, 3).reshape(16, 40)
    prior_z = random.normal(key, (6, LATENT_DIM))
    generated = jax.nn.sigmoid(decode(params, prior_z)).reshape(-1, 8, 8)
    decoder_grad = grad(lambda z: decode(params, z).sum())(prior_z)
    print(grid.shape, generated.shape, decoder_grad.shape)
