//! What the file proves for the rules of `known_functions/library.rs`: whether
//! a name holds a numpy `Generator`, and which arguments are integers, scalars,
//! or literal lists.

use tree_sitter::Node;

use super::layer_dims::parameter_annotation;
use super::{
    NameBinding, NameCheck, ShapeCtx, checked_name, collect_name_values, find_positional_arg_node, function_scope, is_integer_array,
    is_integer_expr, is_scalar_expr,
    is_tuple_value, nearest_binding, scalar_dim_expr,
};
use crate::known_functions::{Library, Reading, classify_known_function, generator_rule};
use crate::resolution::resolve_call_target;
use crate::types::{CallArgument, KnownFunction, UNKNOWN_DIM};

/// The rule of `object.method(...)` when `object` is a proven `Generator`.
pub(super) fn generator_method(object: Node, method: &str, ctx: &ShapeCtx) -> Option<KnownFunction> {
    generator_rule(method).filter(|_| is_generator(object, ctx, &mut Vec::new()))
}

/// Whether `call` draws indices: `rng.integers(...)`, `categorical(...)`, and a
/// `permutation` or a `choice` of `n` or of an integer array.
pub(super) fn draws_integers(call: Node, ctx: &ShapeCtx, depth: usize) -> bool {
    let text = |node: Node| ctx.text.get(node.byte_range()).unwrap_or_default();
    let Some(function) = call.child_by_field_name("function") else {
        return false;
    };
    let name = text(function).rsplit('.').next().unwrap_or_default();
    if !matches!(name, "integers" | "categorical" | "permutation" | "choice") {
        return false;
    }
    let known = classify_known_function(&resolve_call_target(text(function), ctx.imports.at(call.start_byte()))).or_else(|| {
        generator_method(function.child_by_field_name("object")?, name, ctx)
    });
    let population = match known {
        Some(KnownFunction::Library(Library::Categorical)) => return true,
        Some(KnownFunction::Sampler { .. }) => return name == "integers",
        Some(KnownFunction::Library(Library::Permutation { at } | Library::Choice { at, .. })) => {
            call.child_by_field_name("arguments").and_then(|arguments| find_positional_arg_node(arguments, at))
        }
        _ => None,
    };
    population.is_some_and(|node| is_integer_expr(node, ctx, &mut Vec::new()) || is_integer_array(node, ctx, depth + 1))
}

fn resolves_to(node_text: &str, byte: usize, parts: &[&str], ctx: &ShapeCtx) -> bool {
    resolve_call_target(node_text, ctx.imports.at(byte)).parts == parts
}

fn is_generator(node: Node, ctx: &ShapeCtx, visiting: &mut Vec<(usize, String)>) -> bool {
    let text = |node: Node| ctx.text.get(node.byte_range()).unwrap_or_default();
    let mut all = |nodes: &[Option<Node>]| nodes.iter().all(|node| node.is_some_and(|node| is_generator(node, ctx, visiting)));
    match node.kind() {
        "parenthesized_expression" => all(&[node.named_child(0)]),
        "call" => node.child_by_field_name("function").is_some_and(|function| {
            resolves_to(text(function), node.start_byte(), &["numpy", "random", "default_rng"], ctx)
        }),
        "conditional_expression" => all(&[node.named_child(0), node.named_child(2)]),
        "boolean_operator" => all(&[node.child_by_field_name("left"), node.child_by_field_name("right")]),
        "attribute" => {
            let Some(field) = text(node).strip_prefix("self.").filter(|field| !field.contains('.')) else {
                return false;
            };
            let key = (usize::MAX, text(node).to_string());
            checked_field(key, node, field, ctx, visiting)
        }
        "identifier" => {
            let name = text(node);
            let (owner, binding) = nearest_binding(node, name, ctx);
            let key = (owner.id(), name.to_string());
            checked_name(NameCheck::Generator, key, true, ctx, visiting, |visiting| match binding {
                NameBinding::Unbound => false,
                NameBinding::Values(values) => {
                    !values.is_empty() && values.iter().all(|value| is_generator(*value, ctx, visiting))
                }
                NameBinding::Opaque => {
                    ctx.given_argument(owner, name).is_some_and(|given| is_generator(given, ctx, visiting))
                        || parameter_is_generator(owner, name, ctx, visiting)
                }
            })
        }
        _ => false,
    }
}

/// `self.rng` with one write in the class. The key has no class, so the result
/// stays out of the memo.
fn checked_field(key: (usize, String), node: Node, field: &str, ctx: &ShapeCtx, visiting: &mut Vec<(usize, String)>) -> bool {
    if visiting.contains(&key) {
        return false;
    }
    visiting.push(key);
    let value = ctx.self_field_value(field, node.start_byte());
    let found = value.is_some_and(|value| is_generator(value, ctx, visiting));
    visiting.pop();
    found
}

/// Whether `name` is a parameter of `owner` with the annotation `Generator`,
/// also with `None`, and each other value of it is a generator too.
fn parameter_is_generator(owner: Node, name: &str, ctx: &ShapeCtx, visiting: &mut Vec<(usize, String)>) -> bool {
    if owner.kind() != "function_definition" || function_scope(owner, ctx).is_none_or(|scope| ctx.links.poisoned[scope].contains(name)) {
        return false;
    }
    let (Some(annotation), Some(body)) = (parameter_annotation(owner, name, ctx.text), owner.child_by_field_name("body")) else {
        return false;
    };
    let annotation = annotation.trim_matches(['"', '\'']);
    let optional = annotation.split_once('[').filter(|(name, _)| name.rsplit('.').next() == Some("Optional"));
    let annotation = optional.and_then(|(_, inner)| inner.strip_suffix(']')).unwrap_or(annotation);
    let mut parts = annotation.split('|').map(str::trim).filter(|part| *part != "None");
    let (Some(class), None) = (parts.next(), parts.next()) else {
        return false;
    };
    let (mut values, mut bound) = (Vec::new(), true);
    resolves_to(class, owner.start_byte(), &["numpy", "random", "Generator"], ctx)
        && collect_name_values(body, name, ctx.text, &mut values, &mut bound)
        && values.iter().all(|value| is_generator(*value, ctx, visiting))
}

/// `args` of a call of `known`, written for its rule: see `Reading`. `None` when
/// an operand is a name that holds a tuple.
pub(super) fn library_args(
    known: &KnownFunction,
    args: Vec<CallArgument>,
    args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<CallArgument>> {
    let mut position = 0;
    let mut written = Vec::with_capacity(args.len());
    for (i, arg) in args.into_iter().enumerate() {
        let node = args_node.named_child(i as u32)?;
        let (at, name, node) = match &arg {
            CallArgument::Positional { .. } => (Some(position), None, node),
            CallArgument::Keyword { name, .. } => (None, Some(name.as_str()), node.child_by_field_name("value")?),
        };
        position += usize::from(at.is_some());
        let value = match reading(known, at, name) {
            Argument::Read(reading) => written_value(&arg, reading, node, scope_idx, ctx)?,
            Argument::Size => size_value(node, scope_idx, ctx),
            Argument::Limit if is_float_parameter(node, ctx) => Some(UNKNOWN_DIM.to_string()),
            Argument::Limit => integer_expression(node, scope_idx, ctx),
            Argument::Option => None,
        };
        written.push(match (value, arg) {
            (None, arg) => arg,
            (Some(value), CallArgument::Positional { .. }) => CallArgument::Positional { value },
            (Some(value), CallArgument::Keyword { name, .. }) => CallArgument::Keyword { name, value },
        });
    }
    Some(written)
}

enum Argument {
    Read(Reading),
    Size,
    /// The start, the stop, or the step of `arange`.
    Limit,
    Option,
}

fn reading(known: &KnownFunction, at: Option<usize>, name: Option<&str>) -> Argument {
    match known {
        KnownFunction::Library(library) => {
            let size = match library {
                Library::Choice { at: a, .. } => at == Some(a + 1),
                _ => false,
            };
            match library.reading(at, name) {
                Some(reading) => Argument::Read(reading),
                None if size || matches!(name, Some("size" | "shape")) => Argument::Size,
                None => Argument::Option,
            }
        }
        KnownFunction::Sampler { spread: true, .. } => Argument::Option,
        KnownFunction::Sampler { at: size, numpy, .. } => match (at, name) {
            (Some(at), _) if at == *size => Argument::Size,
            (Some(at), _) if at < *size && (*numpy || at > 0) => Argument::Read(Reading::Operand),
            (_, Some("size")) => Argument::Size,
            (_, Some("shape")) if !numpy => Argument::Size,
            (_, Some("key" | "dtype" | "mode" | "method" | "out" | "out_sharding")) => Argument::Option,
            (_, Some(_)) => Argument::Read(Reading::Operand),
            _ => Argument::Option,
        },
        KnownFunction::Append if matches!((at, name), (Some(0 | 1), _) | (_, Some("arr" | "values"))) => {
            Argument::Read(Reading::Operand)
        }
        KnownFunction::Arange if name.is_none_or(|name| matches!(name, "start" | "stop" | "end" | "step")) => Argument::Limit,
        _ => Argument::Option,
    }
}

/// `Some(None)` keeps the value of the argument as it is.
fn written_value(arg: &CallArgument, reading: Reading, node: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<Option<String>> {
    let (CallArgument::Positional { value } | CallArgument::Keyword { value, .. }) = arg;
    if matches!(node.kind(), "none" | "list_splat" | "dictionary_splat") {
        return Some(None);
    }
    let source = ctx.text.get(node.byte_range())?;
    let literal = matches!(node.kind(), "tuple" | "list");
    if literal && reading != Reading::Integer {
        return Some(Some(source.to_string()));
    }
    if is_tuple_value(node, scope_idx, ctx) {
        return None;
    }
    let shape = ctx.resolve_shape(value, scope_idx);
    if reading == Reading::Operand {
        let scalar = shape.is_none() && is_scalar_expr(node, ctx, &mut Vec::new());
        return Some(scalar.then(|| "0".to_string()));
    }
    let dim = scalar_dim_expr(node, scope_idx, ctx).filter(|dim| !dim.starts_with('-'));
    let integer = reading == Reading::Integer
        || shape.as_ref().is_some_and(Vec::is_empty)
        || is_integer_expr(node, ctx, &mut Vec::new());
    let Some(dim) = dim.or_else(|| integer.then(|| UNKNOWN_DIM.to_string())) else {
        return Some(None);
    };
    let byte = node.start_byte();
    let sizes = ctx.with_free_argument_dims(vec![dim.clone()], &[CallArgument::Positional { value: dim }], byte);
    Some(Some(ctx.bind_synthetic(sizes, scope_idx, byte, source)))
}

/// A size that is an integer expression, as a tuple. `with_size_names` reads
/// a plain name.
fn size_value(node: Node, scope_idx: usize, ctx: &ShapeCtx) -> Option<String> {
    integer_expression(node, scope_idx, ctx).map(|dim| format!("({dim},)"))
}

fn integer_expression(node: Node, scope_idx: usize, ctx: &ShapeCtx) -> Option<String> {
    let expression = matches!(node.kind(), "binary_operator" | "parenthesized_expression" | "call" | "subscript");
    expression.then(|| scalar_dim_expr(node, scope_idx, ctx)).flatten()
}

fn is_float_parameter(node: Node, ctx: &ShapeCtx) -> bool {
    if node.kind() != "identifier" {
        return false;
    }
    let Some(name) = ctx.text.get(node.byte_range()) else {
        return false;
    };
    let owner = nearest_binding(node, name, ctx).0;
    owner.kind() == "function_definition" && parameter_annotation(owner, name, ctx.text) == Some("float")
}
