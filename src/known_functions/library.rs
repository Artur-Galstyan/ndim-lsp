//! Rules for the random generators, the signal functions, the optax losses,
//! and other common functions of numpy, jax, and torch. A call that the
//! library refuses gives no shape and no error.
//!
//! `analysis/library.rs` writes the arguments first: a proven scalar operand
//! is `0`, and an argument with `Reading::Integer` or `Reading::Population`
//! that is a proven integer `n` is an array of shape `[n]`.

use super::*;

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Library {
    /// `torch.randint(high, size)` and `torch.randint(low, high, size)`.
    TorchRandint,
    /// `torch.normal(mean, std)` and `torch.normal(mean, std, size)`.
    TorchNormal,
    /// `permutation(x)` with `x` at `at`: an array, or `n` for `arange(n)`.
    Permutation { at: usize },
    /// `choice(a, size)` with `a` at `at`. `any_rank`: `a` can have many axes.
    Choice { at: usize, any_rank: bool },
    Categorical,
    /// A sample that is a vector: the batch or the size, then the last axis of
    /// the parameter at `at`. The other `matrix` parameter has rank 2.
    Vector { at: usize, size: usize, matrix: bool },
    Convolve { default: &'static str },
    /// An array with the length of the integer argument, or `n//2+1` for `half`.
    Length { name: &'static str, half: bool },
    /// A Fourier transform along one axis.
    Fourier { size: FourierSize, many_axes: bool },
    /// The first argument, with this name, keeps its shape.
    Keep(&'static str),
    /// Two operands broadcast. The second is optional for `optional`.
    Broadcast { names: [&'static str; 2], optional: bool },
    /// Two operands broadcast, then `axis` goes away.
    BroadcastReduce { names: [&'static str; 2], axis_at: usize },
    IntegerLabels,
    /// The result is one number.
    Scalar,
    Diff,
    Average,
    Trapezoid,
    SliceInDim,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum FourierSize {
    Full,
    /// `n//2+1` of a real input.
    Half,
    /// `2*(n-1)` of half a spectrum.
    Double,
}

/// How a rule reads one argument.
#[derive(PartialEq, Clone, Copy)]
pub(crate) enum Reading {
    Operand,
    Integer,
    Population,
}

const PREDICTIONS: [&str; 2] = ["predictions", "targets"];

pub(super) fn classify(module: &[String], name: &str) -> Option<KnownFunction> {
    let mut parts = [""; 4];
    for (part, name) in parts.iter_mut().zip(module) {
        *part = name;
    }
    let rule = match (module.len(), parts) {
        (2, ["jax", "random", ..]) => match name {
            "permutation" => Library::Permutation { at: 1 },
            "choice" => Library::Choice { at: 1, any_rank: true },
            "categorical" => Library::Categorical,
            "multivariate_normal" => Library::Vector { at: 1, size: 3, matrix: true },
            "dirichlet" => Library::Vector { at: 1, size: 2, matrix: false },
            _ => return None,
        },
        (2, ["numpy", "random", ..]) => match name {
            "permutation" => Library::Permutation { at: 0 },
            "choice" => Library::Choice { at: 0, any_rank: false },
            "multivariate_normal" => Library::Vector { at: 0, size: 2, matrix: true },
            "dirichlet" => Library::Vector { at: 0, size: 1, matrix: false },
            _ => return None,
        },
        (1, ["numpy", ..]) | (2, ["jax", "numpy", ..]) => match name {
            "convolve" => Library::Convolve { default: "full" },
            "correlate" => Library::Convolve { default: "valid" },
            "hanning" | "hamming" | "blackman" | "bartlett" | "kaiser" => Library::Length { name: "M", half: false },
            "diff" => Library::Diff,
            "average" => Library::Average,
            "trapezoid" => Library::Trapezoid,
            "isclose" => Library::Broadcast { names: ["a", "b"], optional: false },
            "pow" => Library::Broadcast { names: ["x1", "x2"], optional: false },
            "allclose" | "array_equal" => Library::Scalar,
            "isin" => Library::Keep("element"),
            "interp" | "digitize" => Library::Keep("x"),
            "copy" => Library::Keep("a"),
            _ => return None,
        },
        (3, ["jax", "numpy", "fft", _]) | (2, ["numpy" | "torch", "fft", ..]) => match name {
            "fft" | "ifft" => Library::Fourier { size: FourierSize::Full, many_axes: false },
            "rfft" => Library::Fourier { size: FourierSize::Half, many_axes: false },
            "irfft" => Library::Fourier { size: FourierSize::Double, many_axes: false },
            "rfft2" | "rfftn" => Library::Fourier { size: FourierSize::Half, many_axes: true },
            "irfft2" | "irfftn" => Library::Fourier { size: FourierSize::Double, many_axes: true },
            "fftfreq" => Library::Length { name: "n", half: false },
            "rfftfreq" => Library::Length { name: "n", half: true },
            _ => return None,
        },
        (1, ["torch", ..]) => match name {
            "randint" => Library::TorchRandint,
            "normal" => Library::TorchNormal,
            "hann_window" | "hamming_window" | "blackman_window" => Library::Length { name: "window_length", half: false },
            "diff" => Library::Diff,
            "trapezoid" | "trapz" => Library::Trapezoid,
            "isclose" => Library::Broadcast { names: ["input", "other"], optional: false },
            "allclose" | "equal" => Library::Scalar,
            "isin" => Library::Keep("elements"),
            "logsumexp" => return Some(TORCH_REDUCTION),
            "bernoulli" | "poisson" | "clone" | "detach" | "square" | "round" | "rsqrt" | "erf" | "log1p" | "expm1"
            | "log2" | "log10" | "logical_not" => Library::Keep("input"),
            _ => return None,
        },
        (2, ["jax", "lax", ..]) => match name {
            "stop_gradient" => Library::Keep("x"),
            "dynamic_slice_in_dim" => Library::SliceInDim,
            "dynamic_update_slice_in_dim" => Library::Keep("operand"),
            _ => return None,
        },
        (3, ["jax", "scipy", "special", _]) | (2, ["scipy", "special", ..]) => match name {
            "logsumexp" => return Some(KnownFunction::Reduction { axis: 1, keepdims: Some(3), q: None }),
            _ => return None,
        },
        (1, ["optax", ..]) => match name {
            "softmax_cross_entropy" => Library::BroadcastReduce { names: ["logits", "labels"], axis_at: 2 },
            "softmax_cross_entropy_with_integer_labels" => Library::IntegerLabels,
            "cosine_similarity" | "cosine_distance" => Library::BroadcastReduce { names: PREDICTIONS, axis_at: usize::MAX },
            "sigmoid_binary_cross_entropy" => Library::Broadcast { names: ["logits", "labels"], optional: false },
            "huber_loss" | "log_cosh" => Library::Broadcast { names: PREDICTIONS, optional: true },
            // optax refuses targets of another shape.
            "l2_loss" | "squared_error" => Library::Keep("predictions"),
            _ => return None,
        },
        _ => return None,
    };
    Some(KnownFunction::Library(rule))
}

/// The rule of the method `name` of a numpy `Generator`.
pub(crate) fn generator_rule(name: &str) -> Option<KnownFunction> {
    let rule = match name {
        "permutation" => Library::Permutation { at: 0 },
        "permuted" => Library::Keep("x"),
        "choice" => Library::Choice { at: 0, any_rank: true },
        "multivariate_normal" => Library::Vector { at: 0, size: 2, matrix: true },
        "dirichlet" => Library::Vector { at: 0, size: 1, matrix: false },
        "integers" => return Some(numpy_sampler(2)),
        "random" | "standard_normal" => return Some(numpy_sampler(0)),
        // `rand` and the other old names are functions of `np.random` only.
        "rand" | "randn" | "randint" | "random_sample" | "sample" => return None,
        _ => return numpy_distribution(name),
    };
    Some(KnownFunction::Library(rule))
}

fn numpy_sampler(at: usize) -> KnownFunction {
    KnownFunction::Sampler { at, numpy: true, spread: false }
}

/// The distributions that `np.random` and `Generator` share.
pub(super) fn numpy_distribution(name: &str) -> Option<KnownFunction> {
    let at = match name {
        "standard_exponential" | "standard_cauchy" => 0,
        "exponential" | "poisson" | "geometric" | "rayleigh" | "chisquare" | "standard_t" | "standard_gamma" | "pareto"
        | "weibull" => 1,
        "uniform" | "normal" | "lognormal" | "laplace" | "beta" | "gamma" | "binomial" | "gumbel" | "logistic" => 2,
        "triangular" => 3,
        _ => return None,
    };
    Some(numpy_sampler(at))
}

impl Library {
    /// How the rule reads the positional argument `at`, or the keyword `name`.
    /// `None` for an option.
    pub(crate) fn reading(&self, at: Option<usize>, name: Option<&str>) -> Option<Reading> {
        let is = |position: usize, names: &[&str]| at == Some(position) || name.is_some_and(|name| names.contains(&name));
        let operand = |found: bool| found.then_some(Reading::Operand);
        match self {
            Library::TorchRandint | Library::Scalar => None,
            Library::TorchNormal => operand(is(0, &["mean"]) || is(1, &["std"])),
            Library::Permutation { at } => is(*at, &["x"]).then_some(Reading::Population),
            Library::Choice { at, .. } => is(*at, &["a"]).then_some(Reading::Population),
            Library::Categorical => operand(is(1, &["logits"])),
            Library::Vector { at, matrix, .. } => {
                operand(is(*at, &["mean", "alpha"]) || (*matrix && is(at + 1, &["cov"])))
            }
            Library::Convolve { .. } => operand(is(0, &["a"]) || is(1, &["v"])),
            Library::Length { name, .. } => is(0, &[name]).then_some(Reading::Integer),
            Library::Fourier { many_axes, .. } => {
                if !many_axes && is(1, &["n"]) {
                    Some(Reading::Integer)
                } else {
                    operand(is(0, &["a", "input"]))
                }
            }
            Library::Keep(name) => operand(is(0, &[name])),
            Library::Broadcast { names, .. } | Library::BroadcastReduce { names, .. } => {
                operand(is(0, &names[..1]) || is(1, &names[1..]))
            }
            Library::IntegerLabels => operand(is(0, &["logits"]) || is(1, &["labels"])),
            Library::Diff | Library::Average => operand(is(0, &["a", "input"])),
            Library::Trapezoid => operand(is(0, &["y"]) || is(1, &["x"])),
            Library::SliceInDim => {
                if is(2, &["slice_size"]) {
                    Some(Reading::Integer)
                } else {
                    operand(is(0, &["operand"]))
                }
            }
        }
    }

    /// The position of the size argument of a call with `count` positional
    /// arguments.
    pub(crate) fn size_at(&self, count: usize) -> Option<usize> {
        match self {
            Library::TorchRandint => count.checked_sub(1).filter(|at| (1..=2).contains(at)),
            Library::TorchNormal => Some(2),
            Library::Choice { at, .. } => Some(at + 1),
            Library::Categorical => Some(3),
            Library::Vector { size, .. } => Some(*size),
            _ => None,
        }
    }
}

/// The shape of an operand: of an array, of a number, or of a literal list.
/// Any other name can hold an array.
pub(super) fn operand_shape(value: &str, shapes: &dyn ShapeLookup) -> Option<Vec<String>> {
    let value = value.trim();
    let is_name = value.starts_with(|c: char| c.is_alphabetic() || c == '_') && !value.contains('.');
    if is_name && !matches!(value, "True" | "False") {
        return shapes.shape(value).cloned();
    }
    literal_shape(value, shapes, 0)
}

/// The size argument, `Ok(None)` when the call has none, and `Err` when the
/// rule cannot read it.
fn size_of(library: &Library, args: &[CallArgument], shapes: &dyn ShapeLookup) -> Result<Option<Vec<String>>, ()> {
    let keyword = args.iter().find_map(|arg| match arg {
        CallArgument::Keyword { name, value } if name == "size" || name == "shape" => Some(value.as_str()),
        _ => None,
    });
    let positional: Vec<&str> = args
        .iter()
        .filter_map(|arg| match arg {
            CallArgument::Positional { value } => Some(value.as_str()),
            CallArgument::Keyword { .. } => None,
        })
        .collect();
    let written = keyword.or_else(|| library.size_at(positional.len()).and_then(|at| positional.get(at).copied()));
    match written.filter(|size| size.trim() != "None") {
        Some(size) => size_argument(size, shapes, true).map(Some).ok_or(()),
        None => Ok(None),
    }
}

/// The axis argument as an index, without an error for a wrong one.
fn axis_index(args: &[CallArgument], at: usize, default: &str, rank: usize) -> Option<usize> {
    let axis = nth_positional_or_keyword(args, at, &["axis", "dim"]).unwrap_or(default);
    normalize_axis(parse_axis(axis)?, rank, "").ok()
}

fn unknown() -> String {
    UNKNOWN_DIM.to_string()
}

pub(super) fn apply(library: &Library, args: &[CallArgument], shapes: &dyn ShapeLookup) -> Option<Vec<String>> {
    let starred = args.iter().any(|arg| match arg {
        CallArgument::Positional { value } => value.starts_with('*'),
        CallArgument::Keyword { name, .. } => name.starts_with('*') || name == "out",
    });
    if starred {
        return None;
    }
    let operand = |at: usize, names: &[&str]| operand_shape(nth_positional_or_keyword(args, at, names)?, shapes);
    let size = || size_of(library, args, shapes).ok();
    match library {
        Library::TorchRandint => size()?,
        Library::TorchNormal => match size()? {
            Some(size) => Some(size),
            None => broadcast_two_shapes(&operand(0, &["mean"])?, &operand(1, &["std"])?).ok(),
        },
        Library::Permutation { at } => operand(*at, &["x"]).filter(|shape| !shape.is_empty()),
        Library::Choice { at, any_rank } => {
            let mut population = operand(*at, &["a"]).filter(|shape| !shape.is_empty())?;
            if has_variadic_dim(&population) || (population.len() > 1 && !any_rank) {
                return None;
            }
            let axis = if *any_rank { axis_index(args, at + 4, "0", population.len())? } else { 0 };
            population.splice(axis..=axis, size()?.unwrap_or_default());
            Some(population)
        }
        Library::Categorical => {
            if let Some(size) = size()? {
                return Some(size);
            }
            let mut logits = operand(1, &["logits"])?;
            let axis = axis_index(args, 2, "-1", logits.len())?;
            logits.remove(axis);
            Some(logits)
        }
        Library::Vector { at, matrix, .. } => {
            let mut parameter = operand(*at, &["mean", "alpha"])?;
            let event = parameter.pop().filter(|event| !is_variadic_dim(event))?;
            let mut batch = match size()? {
                Some(size) => size,
                None if *matrix => {
                    let cov = operand(at + 1, &["cov"]).filter(|cov| cov.len() >= 2)?;
                    broadcast_two_shapes(&parameter, &cov[..cov.len() - 2]).ok()?
                }
                None => parameter,
            };
            batch.push(event);
            Some(batch)
        }
        Library::Convolve { default } => {
            let mode = nth_positional_or_keyword(args, 2, &["mode"]).map_or(Some(*default), |mode| string_text(mode.trim()));
            let side = |at: usize, name: &str| match operand(at, &[name]) {
                Some(shape) if shape.len() > 1 || has_variadic_dim(&shape) => None,
                Some(shape) => Some(shape.into_iter().next().unwrap_or_else(|| "1".to_string())),
                None => Some(unknown()),
            };
            let (a, v) = (side(0, "a")?, side(1, "v")?);
            Some(vec![convolved_size(&a, &v, mode)])
        }
        Library::Length { half, .. } => {
            let [size] = <[String; 1]>::try_from(operand(0, &["M", "n", "window_length"])?).ok()?;
            Some(vec![if *half { half_size(&size) } else { size }])
        }
        Library::Fourier { size, many_axes } => {
            let mut output = operand(0, &["a", "input"])?;
            let written = |at: usize, names: &[&str]| nth_positional_or_keyword(args, at, names).filter(|value| value.trim() != "None");
            if *many_axes && (written(1, &["s"]).is_some() || written(2, &["axes", "dim"]).is_some()) {
                return None;
            }
            let axis = if *many_axes { output.len().checked_sub(1)? } else { axis_index(args, 2, "-1", output.len())? };
            let length = match written(1, &["n"]).filter(|_| !many_axes) {
                Some(n) => Some(shapes.shape(n)?.first()?.clone()),
                None => None,
            };
            output[axis] = match (size, length) {
                (FourierSize::Full | FourierSize::Double, Some(length)) => length,
                (FourierSize::Full, None) => return Some(output),
                (FourierSize::Half, length) => half_size(length.as_ref().unwrap_or(&output[axis])),
                (FourierSize::Double, None) => match output[axis].parse::<u64>() {
                    Ok(0) => return None,
                    _ => multiply_dim(&add_to_dim(&output[axis], -1), "2"),
                },
            };
            Some(output)
        }
        Library::Keep(name) => operand(0, &[name]),
        Library::Broadcast { names, optional } => {
            let second = nth_positional_or_keyword(args, 1, &names[1..]).filter(|value| value.trim() != "None");
            let first = operand(0, &names[..1])?;
            match second {
                Some(second) => broadcast_two_shapes(&first, &operand_shape(second, shapes)?).ok(),
                None => optional.then_some(first),
            }
        }
        Library::BroadcastReduce { names, axis_at } => {
            let output = broadcast_two_shapes(&operand(0, &names[..1])?, &operand(1, &names[1..])?).ok()?;
            let axis = nth_positional_or_keyword(args, *axis_at, &["axis"]).unwrap_or("-1");
            reduced_shape(&output, Some(axis), false).ok()?
        }
        Library::IntegerLabels => {
            let logits = operand(0, &["logits"])?;
            let axis = nth_positional_or_keyword(args, 2, &["axis"]).unwrap_or("-1");
            let batch = reduced_shape(&logits, Some(axis), false).ok()??;
            let labels = operand(1, &["labels"]).filter(|labels| labels.len() == batch.len() && batch.len() < logits.len())?;
            broadcast_two_shapes(&batch, &labels).ok()
        }
        Library::Scalar => Some(Vec::new()),
        Library::Diff => {
            let mut output = operand(0, &["a", "input"])?;
            let axis = axis_index(args, 2, "-1", output.len())?;
            let joined = positional_arg_values(args).len() > 3
                || args.iter().any(|arg| matches!(arg, CallArgument::Keyword { name, .. } if name == "prepend" || name == "append"));
            let steps = nth_positional_or_keyword(args, 1, &["n"]).map_or(Some(1), |n| n.trim().parse::<u32>().ok());
            output[axis] = match (steps, output[axis].parse::<i64>()) {
                (Some(steps), Ok(size)) if !joined => (size - i64::from(steps)).max(0).to_string(),
                (Some(steps), Err(_)) if !joined => add_to_dim(&output[axis], -(steps as isize)),
                _ => unknown(),
            };
            Some(output)
        }
        Library::Average => {
            if !flag_unset(args, 3, "returned") {
                return None;
            }
            let keepdims = parse_bool(nth_positional_or_keyword(args, 4, &["keepdims"]).unwrap_or("False"))?;
            let axis = nth_positional_or_keyword(args, 1, &["axis"]);
            reduced_shape(&operand(0, &["a"])?, axis, keepdims).ok()?
        }
        Library::Trapezoid => {
            let y = operand(0, &["y"])?;
            let mut output = match nth_positional_or_keyword(args, 1, &["x"]).filter(|x| x.trim() != "None") {
                // Sample points of rank 1 lie along the axis.
                Some(x) => match operand_shape(x, shapes)? {
                    x if x.len() == 1 => y,
                    x if x.len() == y.len() => broadcast_two_shapes(&x, &y).ok()?,
                    _ => return None,
                },
                None => y,
            };
            let torch = args.iter().any(|arg| matches!(arg, CallArgument::Keyword { name, .. } if name == "dim"));
            let axis = axis_index(args, if torch { usize::MAX } else { 3 }, "-1", output.len())?;
            output.remove(axis);
            Some(output)
        }
        Library::SliceInDim => {
            let mut output = operand(0, &["operand"])?;
            let axis = axis_index(args, 3, "0", output.len())?;
            output[axis] = operand(2, &["slice_size"])?.into_iter().next()?;
            Some(output)
        }
    }
}

fn half_size(size: &str) -> String {
    match size.parse::<u64>() {
        Ok(size) => (size / 2 + 1).to_string(),
        Err(_) => bounded_dim(format!("{}//2+1", operand_text(size))),
    }
}

/// The length of a convolution. `same` and `valid` depend on which side is
/// longer, so names give a size only when one side is 1 or both are equal.
fn convolved_size(a: &str, v: &str, mode: Option<&str>) -> String {
    let sizes = (a.parse::<u64>(), v.parse::<u64>());
    if a == "0" || v == "0" || a == UNKNOWN_DIM || v == UNKNOWN_DIM {
        return unknown();
    }
    let equal = dims_canonically_equal(a, v);
    match (mode, sizes) {
        (Some("full"), (Ok(a), Ok(v))) => (a + v - 1).to_string(),
        (Some("full"), _) if v == "1" => a.to_string(),
        (Some("full"), _) if a == "1" => v.to_string(),
        (Some("full"), _) => add_to_dim(&joined_dim(&[a, v], "+"), -1),
        (Some("same"), (Ok(a), Ok(v))) => a.max(v).to_string(),
        (Some("valid"), (Ok(a), Ok(v))) => (a.abs_diff(v) + 1).to_string(),
        (Some("valid"), _) if equal => "1".to_string(),
        (Some("same" | "valid"), _) if v == "1" || equal => a.to_string(),
        (Some("same" | "valid"), _) if a == "1" => v.to_string(),
        _ => unknown(),
    }
}
