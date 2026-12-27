//! Containers of arrays: a dict literal, a `NamedTuple` of this file, and a
//! tuple with one of them in it, also when a function of this file gives them.
//!
//! A container is the list of its leaves, each with its path as Python writes
//! it: `["enc"]["w"]`, `.pos`, `[0].vel`. A leaf without a shape is a value that
//! the file does not prove to be an array.

use tree_sitter::Node;

use super::inner::mapped_leaf;
use super::{
    ShapeCtx, constructed_module, literal_elements, object_field_shape, held_object,
    shadowed_locally, shape_of_expression, unjitted, user_callee,
};
use crate::resolution::resolve_call_target;

pub(super) type Tree = Vec<(String, Option<Vec<String>>)>;

/// The containers that a call gave: the byte of the call, or of its arguments
/// for a transformed call, and each container with its place in the returned
/// tuple. `None` is a return of one value.
pub(super) type CallTrees = (usize, Vec<(Option<usize>, Tree)>);

/// The part of `tree` under `path`. An array has the one leaf ``.
pub(super) fn subtree(tree: &Tree, path: &str) -> Option<Tree> {
    let part = |(key, shape): &(String, Option<Vec<String>>)| {
        let rest = key.strip_prefix(path)?;
        (rest.is_empty() || rest.starts_with(['.', '['])).then(|| (rest.to_string(), shape.clone()))
    };
    let found: Tree = tree.iter().filter_map(part).collect();
    (!found.is_empty()).then_some(found)
}

/// `tree` with each known shape mapped by `map`.
pub(super) fn map_leaves(tree: Tree, map: &mut dyn FnMut(Vec<String>) -> Option<Vec<String>>) -> Tree {
    tree.into_iter().map(|(path, shape)| (path, shape.and_then(&mut *map))).collect()
}

/// Whether the file can change a dict in place. A write of `x[0]` or `x[1:3]`
/// needs a sequence, and `opt.update(...)` whose result a name takes is no
/// method of a dict.
pub(crate) fn writes_dicts(text: &str) -> bool {
    text.lines().any(|line| {
        let code = line.trim_start();
        let stores = code.match_indices(']').any(|(at, _)| {
            let after = code[at + 1..].trim_start();
            let after = after.trim_start_matches(['+', '-', '*', '/', '|', '@', '%', '&', '^', '>', '<']);
            let index = code[..at].rfind('[').map_or("", |open| &code[open + 1..at]);
            after.starts_with('=') && !after.starts_with("==") && !index.bytes().all(|b| b.is_ascii_digit() || b" :,-.".contains(&b))
        });
        let calls = [".pop(", ".popitem(", ".setdefault(", ".clear(", "__setitem__", "__delitem__"].iter().any(|name| code.contains(name));
        let updates = code.find(".update(").is_some_and(|at| !code[..at].contains('='));
        stores || calls || updates || code.contains("|=") || code.starts_with("del ") && code.contains('[')
    })
}

impl ShapeCtx<'_> {
    /// The container, or the leaf, that a name or a path from a name holds.
    fn held_tree(&self, node: Node) -> Option<Tree> {
        if self.trees.is_empty() {
            return None;
        }
        let (mut root, mut path) = (node, String::new());
        let text = |node: Node| self.text.get(node.byte_range());
        while root.kind() != "identifier" {
            let step = match root.kind() {
                "attribute" => format!(".{}", text(root.child_by_field_name("attribute")?)?),
                "subscript" if root.named_child_count() == 2 => {
                    let index = root.child_by_field_name("subscript")?;
                    match index.kind() {
                        "string" => format!("[\"{}\"]", key_of(text(index)?)?),
                        "integer" => format!("[{}]", text(index)?),
                        _ => return None,
                    }
                }
                _ => return None,
            };
            path.insert_str(0, &step);
            root = root.child_by_field_name(if root.kind() == "attribute" { "object" } else { "value" })?;
        }
        let scope = self.links.scope_index.lookup(node.start_byte())?;
        subtree(self.trees.get(&(scope, text(root)?.to_string()))?, &path)
    }

    /// The shape of `node`, when it is an array in a container.
    pub(super) fn tree_leaf(&self, node: Node) -> Option<Vec<String>> {
        match &self.held_tree(node)?[..] {
            [(path, shape)] if path.is_empty() => shape.clone(),
            _ => None,
        }
    }

    pub(super) fn bind_tree(&mut self, scope_idx: usize, name: &str, tree: Tree) {
        if tree.iter().any(|(path, shape)| !path.is_empty() && shape.is_some()) {
            self.trees.insert((scope_idx, name.to_string()), tree);
        }
    }

    /// Keep the containers that the call at `byte` gives, in the dims of the
    /// caller.
    pub(super) fn give_trees(
        &mut self,
        byte: usize,
        trees: Vec<(Option<usize>, Tree)>,
        mut in_caller: impl FnMut(Vec<String>) -> Option<Vec<String>>,
    ) {
        let trees = trees.into_iter().map(|(at, tree)| (at, map_leaves(tree, &mut in_caller))).collect();
        self.last_trees = Some((byte, trees));
    }

    /// The containers that `call` gave, which was the last expression to run.
    pub(super) fn trees_of_call(&mut self, call: Node) -> Option<Vec<(Option<usize>, Tree)>> {
        let (byte, trees) = self.last_trees.take()?;
        let func = unjitted(call.child_by_field_name("function")?, self);
        let direct = || byte == call.start_byte() && matches!(func.kind(), "identifier" | "attribute") && user_callee(call, self).is_some();
        (byte == call.child_by_field_name("arguments")?.start_byte() || direct()).then_some(trees)
    }
}

/// The text of a plain string literal.
fn key_of(literal: &str) -> Option<&str> {
    let key = crate::layers::string_text(literal)?;
    (!key.contains(['"', '\'', '\\'])).then_some(key)
}

/// The shape of `node`, or else its container. The errors of `node` stay with
/// the statement that reads it.
pub(super) fn value_of(node: Node, ctx: &mut ShapeCtx) -> (Option<Vec<String>>, Option<Tree>) {
    ctx.last_trees = None;
    let shape = shape_of_expression(node, ctx);
    let tree = if shape.is_none() { tree_of(node, ctx) } else { None };
    (shape, tree.filter(|tree| tree.iter().any(|(_, shape)| shape.is_some())))
}

/// The container that `node` gives. A call has run just before.
pub(super) fn tree_of(node: Node, ctx: &mut ShapeCtx) -> Option<Tree> {
    let errors = ctx.errors.len();
    let tree = tree_of_kind(node, ctx);
    ctx.errors.truncate(errors);
    tree
}

fn tree_of_kind(node: Node, ctx: &mut ShapeCtx) -> Option<Tree> {
    let mut tree = Tree::new();
    match node.kind() {
        "parenthesized_expression" => return tree_of(node.named_child(0)?, ctx),
        "identifier" | "attribute" | "subscript" => {
            return ctx.held_tree(node).filter(|tree| !tree[0].0.is_empty()).or_else(|| named_tuple_tree(node, ctx));
        }
        "tuple" | "expression_list" => {
            for (at, item) in literal_elements(node)?.into_iter().enumerate() {
                if item.kind() == "list_splat" {
                    return None;
                }
                add(&mut tree, format!("[{at}]"), item, ctx);
            }
        }
        "dictionary" => {
            if *ctx.writes_dicts.get_or_init(|| writes_dicts(ctx.text)) {
                return None;
            }
            for pair in node.named_children(&mut node.walk()).filter(|pair| pair.kind() != "comment") {
                let key = pair.child_by_field_name("key").filter(|key| pair.kind() == "pair" && key.kind() == "string")?;
                let path = format!("[\"{}\"]", key_of(ctx.text.get(key.byte_range())?)?);
                if subtree(&tree, &path).is_some() {
                    return None;
                }
                add(&mut tree, path, pair.child_by_field_name("value")?, ctx);
            }
        }
        "call" => {
            if let Some(trees) = ctx.trees_of_call(node) {
                return trees.into_iter().find(|(at, _)| at.is_none()).map(|(_, tree)| tree);
            }
            return mapped_tree(node, ctx).or_else(|| constructed_tree(node, ctx));
        }
        _ => return None,
    }
    (!tree.is_empty()).then_some(tree)
}

fn add(tree: &mut Tree, path: String, value: Node, ctx: &mut ShapeCtx) {
    match value_of(value, ctx) {
        (None, Some(inner)) => tree.extend(inner.into_iter().map(|(rest, shape)| (format!("{path}{rest}"), shape))),
        (shape, _) => tree.push((path, shape)),
    }
}

/// `State(pos, vel=v)` for a `NamedTuple` of this file.
fn constructed_tree(call: Node, ctx: &mut ShapeCtx) -> Option<Tree> {
    let class = constructed_module(call, ctx.text, ctx.imports.at(call.start_byte()), ctx.hierarchy)?.class;
    let name = ctx.text.get(call.child_by_field_name("function")?.byte_range())?;
    if !ctx.is_named_tuple(class) || shadowed_locally(call, name, ctx) {
        return None;
    }
    let fields = ctx.hierarchy.fields(class);
    let mut tree = Tree::new();
    let arguments = call.child_by_field_name("arguments")?;
    let given = arguments.named_children(&mut arguments.walk()).filter(|node| node.kind() != "comment").collect::<Vec<_>>();
    for (at, argument) in given.into_iter().enumerate() {
        let (field, value) = match argument.kind() {
            "list_splat" | "dictionary_splat" => return None,
            "keyword_argument" => {
                let name = ctx.text.get(argument.child_by_field_name("name")?.byte_range())?;
                (fields.iter().find(|field| *field == name)?, argument.child_by_field_name("value")?)
            }
            _ => (fields.get(at)?, argument),
        };
        add(&mut tree, format!(".{field}"), value, ctx);
    }
    for field in fields {
        if subtree(&tree, &format!(".{field}")).is_none() {
            tree.push((format!(".{field}"), None));
        }
    }
    // One order, so that two objects compare.
    tree.sort_by_key(|(path, _)| fields.iter().position(|field| subtree(&vec![(path.clone(), None)], &format!(".{field}")).is_some()));
    Some(tree)
}

/// The object of a `NamedTuple` of this file that `node` holds
/// (`object_field_shape`).
fn named_tuple_tree(node: Node, ctx: &mut ShapeCtx) -> Option<Tree> {
    let module = held_object(node, ctx)?.module;
    if module.open || !ctx.is_named_tuple(module.class) {
        return None;
    }
    let hierarchy = ctx.hierarchy;
    let fields = hierarchy.fields(module.class).iter();
    Some(fields.map(|field| (format!(".{field}"), object_field_shape(node, field, ctx))).collect())
}

/// `jax.tree.map(lambda p, g: ..., params, grads)` for containers with the
/// same leaves.
fn mapped_tree(call: Node, ctx: &mut ShapeCtx) -> Option<Tree> {
    let func = call.child_by_field_name("function")?;
    let resolved = resolve_call_target(ctx.text.get(func.byte_range())?, ctx.imports.at(func.start_byte()));
    let parts: Vec<&str> = resolved.parts.iter().map(String::as_str).collect();
    if !matches!(parts[..], ["jax", "tree", "map"] | ["jax", "tree_util", "tree_map"] | ["jax", "tree_map"]) {
        return None;
    }
    let arguments = call.child_by_field_name("arguments")?;
    let given = arguments.named_children(&mut arguments.walk()).filter(|node| node.kind() != "comment").collect::<Vec<_>>();
    let (lambda, given) = given.split_first().filter(|(lambda, _)| lambda.kind() == "lambda")?;
    let trees = given.iter().map(|node| value_of(*node, ctx).1).collect::<Option<Vec<Tree>>>()?;
    let first = trees.first()?;
    if trees.iter().any(|tree| !tree.iter().map(|(path, _)| path).eq(first.iter().map(|(path, _)| path))) {
        return None;
    }
    let scope_idx = ctx.links.scope_index.lookup(call.start_byte())?;
    let leaf = |at: usize| {
        let shapes = trees.iter().map(|tree| tree[at].1.clone()).collect::<Option<Vec<_>>>();
        (first[at].0.clone(), shapes.and_then(|shapes| mapped_leaf(*lambda, shapes, scope_idx, ctx)))
    };
    Some((0..first.len()).map(leaf).collect())
}
