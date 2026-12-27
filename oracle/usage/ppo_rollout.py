from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import lax

NUM_ENVS = 8
NUM_STEPS = 32
OBS_DIM = 4
NUM_ACTIONS = 2


class EnvState(NamedTuple):
    pos: jax.Array
    vel: jax.Array
    time: jax.Array


class Transition(NamedTuple):
    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    done: jax.Array
    value: jax.Array
    log_prob: jax.Array


class ActorCritic(eqx.Module):
    torso: eqx.nn.MLP
    policy: eqx.nn.Linear
    value: eqx.nn.Linear

    def __init__(self, key):
        k1, k2, k3 = jax.random.split(key, 3)
        self.torso = eqx.nn.MLP(OBS_DIM, 32, 32, 1, key=k1)
        self.policy = eqx.nn.Linear(32, NUM_ACTIONS, key=k2)
        self.value = eqx.nn.Linear(32, "scalar", key=k3)

    def __call__(self, obs):
        h = jnp.tanh(self.torso(obs))
        return self.policy(h), self.value(h)


def reset(key):
    pos = jax.random.uniform(key, (2,), minval=-1.0, maxval=1.0)
    state = EnvState(pos, jnp.zeros(2), jnp.array(0))
    return observe(state), state


def observe(state):
    return jnp.concatenate([state.pos, state.vel])


def env_step(state, action):
    force = jnp.where(action == 1, 0.1, -0.1)
    vel = 0.9 * state.vel + force
    pos = state.pos + vel
    time = state.time + 1
    reward = -jnp.linalg.norm(pos)
    done = (time >= 20) | (jnp.abs(pos).max() > 3.0)
    new_state = EnvState(pos, vel, time)
    return observe(new_state), new_state, reward, done


def rollout(model, obs, env_state, key):
    def one_step(carry, _):
        obs, env_state, key = carry
        key, action_key = jax.random.split(key)
        logits, value = jax.vmap(model)(obs)
        action = jax.random.categorical(action_key, logits)
        log_probs = jax.nn.log_softmax(logits)
        log_prob = log_probs[jnp.arange(NUM_ENVS), action]
        next_obs, env_state, reward, done = jax.vmap(env_step)(env_state, action)
        transition = Transition(obs, action, reward, done, value, log_prob)
        return (next_obs, env_state, key), transition

    carry, traj = lax.scan(one_step, (obs, env_state, key), None, length=NUM_STEPS)
    last_obs = carry[0]
    _, last_value = jax.vmap(model)(last_obs)
    return traj, last_value


def compute_gae(traj, last_value, gamma=0.99, lam=0.95):
    def backward(carry, t):
        gae, next_value = carry
        not_done = 1.0 - t.done
        delta = t.reward + gamma * next_value * not_done - t.value
        gae = delta + gamma * lam * not_done * gae
        return (gae, t.value), gae

    init = (jnp.zeros_like(last_value), last_value)
    _, advantages = lax.scan(backward, init, traj, reverse=True)
    return advantages, advantages + traj.value


def main():
    key = jax.random.PRNGKey(0)
    model_key, reset_key, rollout_key = jax.random.split(key, 3)
    model = ActorCritic(model_key)
    obs, env_state = jax.vmap(reset)(jax.random.split(reset_key, NUM_ENVS))
    traj, last_value = rollout(model, obs, env_state, rollout_key)
    advantages, returns = compute_gae(traj, last_value)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    flat_obs = traj.obs.reshape(-1, OBS_DIM)
    flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), traj)
    logits, values = jax.vmap(model)(flat.obs)  # no shape: jax.tree.map over an object
    value_loss = 0.5 * jnp.mean((values - returns.reshape(-1)) ** 2)  # no shape: jax.tree.map over an object
    print(flat_obs.shape, logits.shape, value_loss)


if __name__ == "__main__":
    main()
