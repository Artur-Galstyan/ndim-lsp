//! Rules of `known_functions/library.rs`. Each expected shape is the shape that
//! the real library gives: `oracle/check.py` runs these sources. `None` stands
//! for an argument that the file does not prove, or for a tuple.

use tree_sitter::Parser;

use crate::*;

const HEAD: &str = r#"import numpy as np
import torch
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import scipy.special
from jax import lax
from jaxtyping import Array, Float, Int

key = jr.key(0)
rng = np.random.default_rng(0)
SIZE = (8, 2)
v = np.ones(3)
m = np.ones((4, 3))
jv = jnp.ones(3)
jm = jnp.ones((4, 3))
tm = torch.ones(4, 3)
labels = jnp.arange(4) % 3
pair = (jv, jv)
other = {}
"#;

fn analyze(code: &str) -> LayerShapeAnalysis {
    let mut parser = Parser::new();
    parser.set_language(&tree_sitter_python::LANGUAGE.into()).unwrap();
    let tree = parser.parse(code, None).unwrap();
    let analysis = analyze_layer_shapes(tree.root_node(), code, &[], |_| None, 5, None).unwrap();
    assert!(analysis.errors.is_empty(), "{:?}", analysis.errors);
    analysis
}

type Dims = Option<&'static [&'static str]>;

fn assert_shapes(analysis: &LayerShapeAnalysis, expected: &[(String, &str, Dims)]) {
    let failures: Vec<String> = expected
        .iter()
        .filter_map(|(name, label, dims)| {
            let want: Option<Vec<String>> = dims.map(|dims| dims.iter().map(|dim| dim.to_string()).collect());
            let got = analysis.scopes.iter().find_map(|scope| scope.shapes.get(name));
            (got != want.as_ref()).then(|| format!("{label}: expected {want:?}, got {got:?}"))
        })
        .collect();
    assert!(failures.is_empty(), "failed:\n{}", failures.join("\n"));
}

/// Each case is an expression and its shape. One source holds all of them.
fn check(cases: &[(&str, Dims)]) {
    let functions: String =
        cases.iter().enumerate().map(|(i, (call, _))| format!("\n\ndef f{i}():\n    r{i} = {call}\n    return r{i}\n")).collect();
    let expected: Vec<_> = cases.iter().enumerate().map(|(i, (call, dims))| (format!("r{i}"), *call, *dims)).collect();
    assert_shapes(&analyze(&format!("{HEAD}{functions}")), &expected);
}

/// The shapes of the names that `source` assigns.
fn check_source(source: &str, expected: &[(&'static str, Dims)]) {
    let expected: Vec<_> = expected.iter().map(|(name, dims)| (name.to_string(), *name, *dims)).collect();
    assert_shapes(&analyze(source), &expected);
}

#[test]
#[rustfmt::skip]
fn torch_random() {
    check(&[
        ("torch.randint(10, (3,))", Some(&["3"])),
        ("torch.randint(0, 10, (3, 2))", Some(&["3", "2"])),
        ("torch.randint(5, size=(2, 3))", Some(&["2", "3"])),
        ("torch.randint(low=0, high=5, size=(2,))", Some(&["2"])),
        ("torch.randint(0, 5, ())", Some(&[])),
        ("torch.randint(0, 5, SIZE)", Some(&["8", "2"])),
        ("torch.randint(5, tm.shape)", Some(&["4", "3"])),
        ("torch.randint_like(tm, 5)", Some(&["4", "3"])),
        ("torch.randperm(6)", Some(&["6"])),
        ("torch.normal(0.0, 1.0, (3,))", Some(&["3"])),
        ("torch.normal(tm, 1.0)", Some(&["4", "3"])),
        ("torch.normal(torch.ones(4, 1), torch.ones(3))", Some(&["4", "3"])),
        ("torch.bernoulli(tm)", Some(&["4", "3"])),
        ("torch.bernoulli(tm, 0.5)", Some(&["4", "3"])),
        ("torch.poisson(tm)", Some(&["4", "3"])),
        ("torch.multinomial(tm, 2)", Some(&["4", "2"])),
        ("torch.randint(5, other.get(\"s\", (2,)))", None),
        ("torch.normal(other.get(\"mean\", tm), 1.0)", None),
    ]);
}

#[test]
#[rustfmt::skip]
fn numpy_generator() {
    check(&[
        ("rng.normal(size=(3, 4))", Some(&["3", "4"])),
        ("rng.normal(0.0, 1.0, 5)", Some(&["5"])),
        ("rng.normal(m, 1.0)", Some(&["4", "3"])),
        ("rng.normal(v, np.ones((2, 1)))", Some(&["2", "3"])),
        ("rng.normal([0.0, 1.0], 1.0)", Some(&["2"])),
        ("rng.normal()", Some(&[])),
        ("rng.normal(size=None)", Some(&[])),
        ("rng.normal(size=())", Some(&[])),
        ("rng.normal(size=SIZE)", Some(&["8", "2"])),
        ("rng.normal(size=len(m) * 2)", Some(&["8"])),
        ("rng.random()", Some(&[])),
        ("rng.random(3)", Some(&["3"])),
        ("rng.random((2, 3))", Some(&["2", "3"])),
        ("rng.uniform(-1, 1, (3,))", Some(&["3"])),
        ("rng.uniform(low=-1, high=1, size=(3, 1))", Some(&["3", "1"])),
        ("rng.integers(5)", Some(&[])),
        ("rng.integers(0, len(m), size=7)", Some(&["7"])),
        ("rng.integers(0, 10, (2, 2), endpoint=True)", Some(&["2", "2"])),
        ("rng.standard_normal((2, 3))", Some(&["2", "3"])),
        ("rng.gamma(shape=2, scale=1.0, size=5)", Some(&["5"])),
        ("rng.binomial(5, 0.5, 3)", Some(&["3"])),
        ("rng.triangular(0, 1, 2, 3)", Some(&["3"])),
        ("rng.permutation(5)", Some(&["5"])),
        ("rng.permutation(len(m) + 1)", Some(&["5"])),
        ("rng.permutation(m)", Some(&["4", "3"])),
        ("rng.permutation(m, axis=-1)", Some(&["4", "3"])),
        ("rng.permutation([1, 2, 3])", Some(&["3"])),
        ("rng.permutation((5,))", Some(&["1"])),
        ("rng.permuted(m, axis=1)", Some(&["4", "3"])),
        ("rng.choice(5)", Some(&[])),
        ("rng.choice(5, 3)", Some(&["3"])),
        ("rng.choice(9, size=(3, 2), replace=False)", Some(&["3", "2"])),
        ("rng.choice(m)", Some(&["3"])),
        ("rng.choice(m, 2)", Some(&["2", "3"])),
        ("rng.choice(m, (5, 2), axis=1)", Some(&["4", "5", "2"])),
        ("rng.choice(m, 2, axis=-1)", Some(&["4", "2"])),
        ("rng.choice([1, 2, 3])", Some(&[])),
        ("rng.dirichlet(v, 5)", Some(&["5", "3"])),
        ("rng.multivariate_normal(v, np.eye(3))", Some(&["3"])),
        ("rng.multivariate_normal(v, np.eye(3), (5, 2))", Some(&["5", "2", "3"])),
        ("np.random.default_rng(1).normal(size=(3,))", Some(&["3"])),
        ("rng.choice(m, 2, axis=other.get(\"axis\", 0))", None),
        ("rng.permutation(other.get(\"n\", 5))", None),
        ("rng.normal(other.get(\"mean\", m))", None),
        ("rng.normal(size=other.get(\"size\", (2,)))", None),
    ]);
}

#[test]
#[rustfmt::skip]
fn numpy_random() {
    check(&[
        ("np.random.rand()", Some(&[])),
        ("np.random.rand(3, 2)", Some(&["3", "2"])),
        ("np.random.randn(3)", Some(&["3"])),
        ("np.random.randint(5)", Some(&[])),
        ("np.random.randint(0, 5, 3)", Some(&["3"])),
        ("np.random.randint(5, size=(3, 2))", Some(&["3", "2"])),
        ("np.random.normal(0, 1, 3)", Some(&["3"])),
        ("np.random.normal(m, 1.0)", Some(&["4", "3"])),
        ("np.random.gamma(shape=2, size=5)", Some(&["5"])),
        ("np.random.uniform(0, 1, 3)", Some(&["3"])),
        ("np.random.permutation(5)", Some(&["5"])),
        ("np.random.permutation(m)", Some(&["4", "3"])),
        ("np.random.choice(5)", Some(&[])),
        ("np.random.choice(5, 3)", Some(&["3"])),
        ("np.random.choice(v, (2, 3))", Some(&["2", "3"])),
        ("np.random.choice(5, size=None)", Some(&[])),
        ("np.random.permutation(other.get(\"n\", 5))", None),
        ("np.random.choice(other.get(\"a\", 5), 3)", None),
    ]);
}

#[test]
#[rustfmt::skip]
fn jax_random() {
    check(&[
        ("jr.permutation(key, 5)", Some(&["5"])),
        ("jr.permutation(key, len(jm))", Some(&["4"])),
        ("jr.permutation(key, x=5)", Some(&["5"])),
        ("jr.permutation(key, jm)", Some(&["4", "3"])),
        ("jr.permutation(key, jm, axis=1, independent=True)", Some(&["4", "3"])),
        ("jr.choice(key, 5)", Some(&[])),
        ("jr.choice(key, 5, (3,))", Some(&["3"])),
        ("jr.choice(key, jm.shape[0], shape=(3, 2))", Some(&["3", "2"])),
        ("jr.choice(key, 5, SIZE)", Some(&["8", "2"])),
        ("jr.choice(key, jm)", Some(&["3"])),
        ("jr.choice(key, jm, (5, 2))", Some(&["5", "2", "3"])),
        ("jr.choice(key, jm, (2,), axis=-1)", Some(&["4", "2"])),
        ("jr.choice(key, jm, (2,), True, None, 1)", Some(&["4", "2"])),
        ("jr.categorical(key, jm)", Some(&["4"])),
        ("jr.categorical(key, jm, axis=0)", Some(&["3"])),
        ("jr.categorical(key, jm, 0)", Some(&["3"])),
        ("jr.categorical(key, jv)", Some(&[])),
        ("jr.categorical(key, jm, shape=(5, 4))", Some(&["5", "4"])),
        ("jr.categorical(key, jm, -1, (5, 4))", Some(&["5", "4"])),
        ("jr.bernoulli(key)", Some(&[])),
        ("jr.bernoulli(key, 0.5, (3,))", Some(&["3"])),
        ("jr.bernoulli(key, jm)", Some(&["4", "3"])),
        ("jr.bernoulli(key, p=jv, shape=(2, 3))", Some(&["2", "3"])),
        ("jr.truncated_normal(key, -2, 2, (3,))", Some(&["3"])),
        ("jr.truncated_normal(key, jv, jnp.ones((2, 1)))", Some(&["2", "3"])),
        ("jr.gumbel(key, (2,))", Some(&["2"])),
        ("jr.exponential(key)", Some(&[])),
        ("jr.lognormal(key, 1.0, (2,))", Some(&["2"])),
        ("jr.poisson(key, jv)", Some(&["3"])),
        ("jr.binomial(key, 5, 0.5, (3,))", Some(&["3"])),
        ("jr.randint(key, (3,), 0, 5)", Some(&["3"])),
        ("jr.normal(key, SIZE)", Some(&["8", "2"])),
        ("jr.normal(key, 3)", Some(&["3"])),
        ("jr.dirichlet(key, jv, (5,))", Some(&["5", "3"])),
        ("jr.dirichlet(key, jm)", Some(&["4", "3"])),
        ("jr.multivariate_normal(key, jv, jnp.eye(3))", Some(&["3"])),
        ("jr.multivariate_normal(key, jm, jnp.eye(3))", Some(&["4", "3"])),
        ("jr.multivariate_normal(key, jv, jnp.eye(3), (5,))", Some(&["5", "3"])),
        ("jr.categorical(key, other.get(\"logits\", jm))", None),
        ("jr.choice(key, other.get(\"a\", 5), (3,))", None),
        ("jr.choice(key, 5, other.get(\"shape\", (3,)))", None),
        ("jr.categorical(key, jm, axis=other.get(\"axis\", 0))", None),
    ]);
}

#[test]
#[rustfmt::skip]
fn arange() {
    check(&[
        ("jnp.arange(5)", Some(&["5"])),
        ("np.arange(1, 7, 2)", Some(&["3"])),
        ("np.arange(3, 1)", Some(&["0"])),
        ("np.arange(2.5)", Some(&["3"])),
        ("np.arange(0, len(m) - 1)", Some(&["3"])),
        ("np.arange(len(m), len(m) + 5)", Some(&["5"])),
        ("np.arange(v.sum())", Some(&["?"])),
        ("np.arange(0, len(m), other.get(\"step\", 1))", Some(&["?"])),
        ("np.arange(other.get(\"n\", 5), 10)", Some(&["?"])),
    ]);
}

#[test]
#[rustfmt::skip]
fn signal() {
    check(&[
        ("np.convolve(np.ones(5), v)", Some(&["7"])),
        ("np.convolve(np.ones(5), v, \"same\")", Some(&["5"])),
        ("np.convolve(np.ones(5), v, mode=\"valid\")", Some(&["3"])),
        ("np.convolve(v, np.ones(5), \"valid\")", Some(&["3"])),
        ("np.convolve(3.0, v)", Some(&["3"])),
        ("np.convolve(v, [1, 2])", Some(&["4"])),
        ("np.convolve(np.ones(5) / 5, v, mode=\"same\")", Some(&["5"])),
        ("np.correlate(np.ones(5), v)", Some(&["3"])),
        ("jnp.convolve(jnp.ones(5), jv)", Some(&["7"])),
        ("jnp.convolve(jv, jnp.ones(5), mode=\"same\")", Some(&["5"])),
        ("np.hanning(5)", Some(&["5"])),
        ("np.hamming(len(m) * 2)", Some(&["8"])),
        ("np.blackman(0)", Some(&["0"])),
        ("jnp.kaiser(5, 2.0)", Some(&["5"])),
        ("torch.hann_window(8)", Some(&["8"])),
        ("np.fft.fft(m, 7)", Some(&["4", "7"])),
        ("np.fft.ifft(m, n=3, axis=0)", Some(&["3", "3"])),
        ("np.fft.rfft(m)", Some(&["4", "2"])),
        ("np.fft.rfft(m, axis=0)", Some(&["3", "3"])),
        ("np.fft.rfft(m, None, 0)", Some(&["3", "3"])),
        ("jnp.fft.rfft(jm, n=16, axis=0)", Some(&["9", "3"])),
        ("jnp.fft.irfft(jm)", Some(&["4", "4"])),
        ("jnp.fft.irfft(jm, n=9)", Some(&["4", "9"])),
        ("jnp.fft.irfft(jnp.fft.rfft(jm, axis=0), axis=0)", Some(&["4", "3"])),
        ("torch.fft.rfft(tm, dim=0)", Some(&["3", "3"])),
        ("np.fft.rfft2(m)", Some(&["4", "2"])),
        ("jnp.fft.irfftn(jm)", Some(&["4", "4"])),
        ("np.fft.fftfreq(8)", Some(&["8"])),
        ("np.fft.fftfreq(8, d=0.1)", Some(&["8"])),
        ("np.fft.rfftfreq(9, 0.1)", Some(&["5"])),
        ("np.fft.rfft2(m, s=(6, 6))", None),
        ("np.fft.rfft(m, axis=other.get(\"axis\", 0))", None),
        ("np.histogram(v, bins=4)[0]", Some(&["4"])),
        ("np.histogram(v)[1]", Some(&["11"])),
        ("np.fft.fft(m, other.get(\"n\", 7))", Some(&["4", "?"])),
        ("np.convolve(v, v, other.get(\"mode\", \"same\"))", Some(&["?"])),
    ]);
}

#[test]
#[rustfmt::skip]
fn jax_functions() {
    check(&[
        ("jax.scipy.special.logsumexp(jm)", Some(&[])),
        ("jax.scipy.special.logsumexp(jm, axis=-1)", Some(&["4"])),
        ("jax.scipy.special.logsumexp(jm, axis=(0, 1), keepdims=True)", Some(&["1", "1"])),
        ("scipy.special.logsumexp(m, 1, None, True)", Some(&["4", "1"])),
        ("jax.scipy.special.logsumexp(jv, axis=0, b=jm)", None),
        ("jax.nn.logsumexp(jm, axis=0, b=jnp.ones((2, 4, 3)))", None),
        ("lax.top_k(jm, 2)[1]", Some(&["4", "2"])),
        ("lax.stop_gradient(jm)", Some(&["4", "3"])),
        ("lax.stop_gradient(pair)", None),
        ("lax.dynamic_slice_in_dim(jm, 1, 2)", Some(&["2", "3"])),
        ("lax.dynamic_slice_in_dim(jm, 1, slice_size=2, axis=-1)", Some(&["4", "2"])),
        ("lax.dynamic_update_slice_in_dim(jm, jnp.ones((2, 3)), 0, 0)", Some(&["4", "3"])),
        ("jnp.append(jv, 1.0)", Some(&["4"])),
        ("jnp.append(jv, jm[0, 0])", Some(&["4"])),
        ("jnp.append(jm, jv)", Some(&["15"])),
        ("jnp.append(jm, jm, axis=0)", Some(&["8", "3"])),
        ("np.append(v, [1, 2])", Some(&["5"])),
        ("np.append(v, v, None)", Some(&["6"])),
        ("jnp.append(jv, other.get(\"x\", 1.0))", None),
        ("jnp.zeros(())", Some(&[])),
    ]);
}

#[test]
#[rustfmt::skip]
fn optax_losses() {
    check(&[
        ("optax.softmax_cross_entropy(jm, jm)", Some(&["4"])),
        ("optax.softmax_cross_entropy(jm, jv)", Some(&["4"])),
        ("optax.softmax_cross_entropy(jm, jm, axis=0)", Some(&["3"])),
        ("optax.softmax_cross_entropy(logits=jm, labels=jm).mean()", Some(&[])),
        ("optax.softmax_cross_entropy(jm, jm, axis=(0, 1))", Some(&[])),
        ("optax.softmax_cross_entropy_with_integer_labels(jm, labels)", Some(&["4"])),
        ("optax.softmax_cross_entropy_with_integer_labels(jm, jnp.argmax(jm, axis=0), axis=0)", Some(&["3"])),
        ("optax.sigmoid_binary_cross_entropy(jm, jm)", Some(&["4", "3"])),
        ("optax.sigmoid_binary_cross_entropy(jm, 1.0)", Some(&["4", "3"])),
        ("optax.l2_loss(jm)", Some(&["4", "3"])),
        ("optax.l2_loss(jm, jm)", Some(&["4", "3"])),
        ("optax.squared_error(predictions=jm, targets=jm)", Some(&["4", "3"])),
        ("optax.huber_loss(jm, jv, delta=2.0)", Some(&["4", "3"])),
        ("optax.huber_loss(jm)", Some(&["4", "3"])),
        ("optax.cosine_similarity(jm, jm)", Some(&["4"])),
        ("optax.cosine_similarity(jm, jv, epsilon=1e-6)", Some(&["4"])),
        ("optax.cosine_similarity(jm, jm, axis=0)", Some(&["3"])),
        ("optax.cosine_distance(jm, jm)", Some(&["4"])),
        ("optax.softmax_cross_entropy(jm, other.get(\"labels\", jm))", None),
        ("optax.softmax_cross_entropy_with_integer_labels(jm, other.get(\"labels\", labels))", None),
        ("optax.cosine_similarity(jm, jm, axis=other.get(\"axis\", 0))", None),
    ]);
}

#[test]
#[rustfmt::skip]
fn common_functions() {
    check(&[
        ("np.diff(m)", Some(&["4", "2"])),
        ("np.diff(m, 2, 0)", Some(&["2", "3"])),
        ("jnp.diff(jm, axis=0)", Some(&["3", "3"])),
        ("np.diff(m, 7)", Some(&["4", "0"])),
        ("np.diff(v, prepend=0)", Some(&["?"])),
        ("torch.diff(tm, dim=0)", Some(&["3", "3"])),
        ("np.average(m)", Some(&[])),
        ("np.average(m, axis=0, weights=np.ones(4))", Some(&["3"])),
        ("jnp.average(jm, axis=1, keepdims=True)", Some(&["4", "1"])),
        ("np.average(m, axis=1, returned=True)", None),
        ("np.isclose(v, m)", Some(&["4", "3"])),
        ("jnp.isclose(jm, 0.0)", Some(&["4", "3"])),
        ("np.allclose(v, v)", Some(&[])),
        ("jnp.array_equal(jv, jv)", Some(&[])),
        ("np.isin(m, [1, 2])", Some(&["4", "3"])),
        ("np.interp(m, np.arange(3.0), v)", Some(&["4", "3"])),
        ("np.interp(0.5, np.arange(3.0), v)", Some(&[])),
        ("jnp.digitize(jm, jv)", Some(&["4", "3"])),
        ("np.trapezoid(m)", Some(&["4"])),
        ("np.trapezoid(m, v)", Some(&["4"])),
        ("np.trapezoid(m, axis=0)", Some(&["3"])),
        ("jnp.trapezoid(jm, dx=0.5)", Some(&["4"])),
        ("torch.trapezoid(tm, dim=0)", Some(&["3"])),
        ("np.copy(m)", Some(&["4", "3"])),
        ("jnp.pow(jv, jm)", Some(&["4", "3"])),
        ("torch.log1p(tm)", Some(&["4", "3"])),
        ("torch.square(input=tm)", Some(&["4", "3"])),
        ("torch.clone(tm)", Some(&["4", "3"])),
        ("torch.logsumexp(tm, 1)", Some(&["4"])),
        ("torch.logsumexp(tm, dim=(0, 1), keepdim=True)", Some(&["1", "1"])),
        ("torch.isclose(tm, tm)", Some(&["4", "3"])),
        ("np.trapezoid(m, other.get(\"x\", None))", None),
        ("np.isclose(m, other.get(\"b\", 0.0))", None),
    ]);
}

#[test]
#[rustfmt::skip]
fn a_generator_is_proven_by_its_value_or_its_annotation() {
    let source = r#"
import numpy as np
from numpy.random import Generator, default_rng
from typing import Optional


def annotated(r: np.random.Generator):
    a1 = r.normal(size=(4, 2))
    return a1


def optional(r: Generator | None = None):
    r = r or default_rng(0)
    a2 = r.normal(size=(4, 2))
    return a2


def replaced(r: Optional[Generator] = None):
    if r is None:
        r = np.random.default_rng()
    a3 = r.random(3)
    return a3


class Sampler:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.other = object()

    def draw(self):
        a4 = self.rng.uniform(-1, 1, (3,))
        return a4

    def fake(self):
        n1 = self.other.uniform(-1, 1, (3,))
        return n1


def unknown(r):
    n2 = r.normal(size=(4, 2))
    n3 = r.permutation(5)
    return n2


def rebound(r: np.random.Generator, flag, fake):
    if flag:
        r = fake
    n4 = r.normal(size=(4, 2))
    return n4


def other_class(r: np.random.RandomState):
    n5 = r.normal(size=(4, 2))
    return n5


def in_place():
    r = default_rng(0)
    a5 = np.zeros((4, 2))
    n6 = r.shuffle(a5)
    n7 = r.rand(3)
    return n6
"#;
    check_source(source, &[
        ("a1", Some(&["4", "2"])),
        ("a2", Some(&["4", "2"])),
        ("a3", Some(&["3"])),
        ("a4", Some(&["3"])),
        ("a5", Some(&["4", "2"])),
        ("n1", None),
        ("n2", None),
        ("n3", None),
        ("n4", None),
        ("n5", None),
        ("n6", None),
        ("n7", None),
    ]);
}

#[test]
#[rustfmt::skip]
fn names_in_the_sizes() {
    let source = r#"
import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float


def f(x: Float[Array, "n d"], k: int, h: float, key, u):
    perm = jr.permutation(key, x.shape[0])
    rows = x[perm]
    some = x[perm[:4]]
    drawn = jr.choice(key, len(x), (k,))
    batch = x[drawn]
    picked = jr.categorical(key, x)
    spectrum = jnp.fft.rfft(x)
    back = jnp.fft.irfft(x)
    steps = jnp.diff(x, axis=0)
    full = np.convolve(np.zeros(k), np.ones(5))
    same = np.convolve(np.zeros(k), np.ones(5), "same")
    window = np.hanning(k)
    after = jnp.arange(k + 1, x.shape[0])
    times = jnp.arange(h)
    count = jnp.arange(0, h, 0.1)
    guess = jr.permutation(key, u)
    maybe = jr.normal(key, u)
    five = jnp.arange(k, k + 5)
    six = jnp.arange(u + k, u + k + 6)
    longer = jnp.append(x[0], 1.0)
    return rows


def g(x: Float[Array, "*b n d"], key):
    v_spectrum = jnp.fft.rfft(x)
    v_picked = jr.categorical(key, x)
    v_steps = jnp.diff(x, axis=0)
    v_kept = jax.lax.stop_gradient(x)
    return v_steps
"#;
    check_source(source, &[
        ("perm", Some(&["n"])),
        ("rows", Some(&["n", "d"])),
        ("some", Some(&["min(4, n)", "d"])),
        ("drawn", Some(&["k"])),
        ("batch", Some(&["k", "d"])),
        ("picked", Some(&["n"])),
        ("spectrum", Some(&["n", "d//2+1"])),
        ("back", Some(&["n", "(d-1)*2"])),
        ("steps", Some(&["n-1", "d"])),
        ("full", Some(&["k+4"])),
        ("same", Some(&["?"])),
        ("window", Some(&["k"])),
        ("after", Some(&["n-(k+1)"])),
        ("times", Some(&["?"])),
        ("count", Some(&["?"])),
        ("five", Some(&["5"])),
        ("six", Some(&["6"])),
        ("guess", None),
        ("maybe", None),
        ("longer", Some(&["d+1"])),
        ("v_spectrum", Some(&["*b", "n", "d//2+1"])),
        ("v_picked", Some(&["*b", "n"])),
        ("v_steps", None),
        ("v_kept", Some(&["*b", "n", "d"])),
    ]);
}

#[test]
#[rustfmt::skip]
fn drawn_indices_select_rows() {
    let source = r#"
import numpy as np
import jax


def f():
    x = np.zeros((9, 3))
    key = jax.random.key(0)
    rng = np.random.default_rng(0)
    order = rng.permutation(9)
    a = x[order]
    b = x[rng.integers(0, 9, 4)]
    c = x[rng.choice(len(x), size=(2, 2))]
    d = x[jax.random.categorical(key, np.zeros((5, 9)))]
    e = x[rng.permutation(order)]
    weights = np.ones(9) > 0
    n = x[rng.permutation(weights)]
    return a
"#;
    check_source(source, &[
        ("order", Some(&["9"])),
        ("a", Some(&["9", "3"])),
        ("b", Some(&["4", "3"])),
        ("c", Some(&["2", "2", "3"])),
        ("d", Some(&["5", "3"])),
        ("e", Some(&["9", "3"])),
        ("n", None),
    ]);
}
