from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float

IMAGE_SIZE = 28
NUM_CLASSES = 10


class ConvNet(eqx.Module):
    conv1: eqx.nn.Conv2d
    conv2: eqx.nn.Conv2d
    pool: eqx.nn.MaxPool2d
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    dropout: eqx.nn.Dropout

    def __init__(self, key):
        keys = jax.random.split(key, 4)
        self.conv1 = eqx.nn.Conv2d(1, 8, kernel_size=3, padding=1, key=keys[0])
        self.conv2 = eqx.nn.Conv2d(8, 16, kernel_size=3, padding=1, key=keys[1])
        self.pool = eqx.nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = eqx.nn.Linear(16 * 7 * 7, 64, key=keys[2])
        self.fc2 = eqx.nn.Linear(64, NUM_CLASSES, key=keys[3])
        self.dropout = eqx.nn.Dropout(0.1)

    def __call__(self, x: Float[Array, "1 28 28"], key=None) -> Float[Array, "10"]:
        x = self.pool(jax.nn.relu(self.conv1(x)))
        x = self.pool(jax.nn.relu(self.conv2(x)))
        x = jnp.ravel(x)
        x = jax.nn.relu(self.fc1(x))
        x = self.dropout(x, key=key, inference=key is None)
        return self.fc2(x)


def fake_digits(key, n):
    label_key, noise_key = jax.random.split(key)
    labels = jax.random.randint(label_key, (n,), 0, NUM_CLASSES)
    rows = jnp.arange(IMAGE_SIZE)
    stripes = jnp.sin(rows[None, :] * (labels[:, None] + 1) / 4.0)
    images = jnp.broadcast_to(stripes[:, None, :, None], (n, 1, IMAGE_SIZE, IMAGE_SIZE))
    noise = jax.random.normal(noise_key, images.shape)
    return images + 0.1 * noise, labels


def augment(image, key):
    shift = jax.random.randint(key, (2,), -2, 3)
    return jnp.roll(image, shift, axis=(1, 2))


def cross_entropy(model, images, labels, key):
    keys = jax.random.split(key, images.shape[0])
    logits = jax.vmap(model)(images, keys)
    one_hot = jax.nn.one_hot(labels, NUM_CLASSES)  # no shape: depends on the data
    loss = optax.softmax_cross_entropy(logits, one_hot).mean()
    return loss, logits


@partial(eqx.filter_jit, donate="none")
def update(model, state, images, labels, key, optimizer):
    (loss, logits), grads = eqx.filter_value_and_grad(cross_entropy, has_aux=True)(
        model, images, labels, key
    )
    updates, state = optimizer.update(grads, state)
    model = eqx.apply_updates(model, updates)
    acc = (logits.argmax(-1) == labels).mean()
    return model, state, loss, acc


key = jax.random.PRNGKey(42)
key, init_key, data_key = jax.random.split(key, 3)
images, labels = fake_digits(data_key, 64)
mean, std = images.mean(axis=(0, 2, 3), keepdims=True), images.std()
images = (images - mean) / std

model = ConvNet(init_key)
optimizer = optax.sgd(0.05, momentum=0.9)
state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

batch_size = 16
for epoch in range(2):
    key, perm_key = jax.random.split(key)
    perm = jax.random.permutation(perm_key, len(images))
    for i in range(0, len(images), batch_size):
        batch_idx = perm[i : i + batch_size]  # no shape: depends on the data
        key, aug_key, drop_key = jax.random.split(key, 3)
        x = jax.vmap(augment)(images[batch_idx], jax.random.split(aug_key, batch_size))
        model, state, loss, acc = update(model, state, x, labels[batch_idx], drop_key, optimizer)
    print(epoch, float(loss), float(acc))

confusion = jnp.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
predicted = jax.vmap(model)(images).argmax(axis=1)
confusion = confusion.at[labels, predicted].add(1)
print(confusion)
