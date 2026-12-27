use std::borrow::Cow;
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use tree_sitter::Node;

use crate::imports::{ImportScopes, is_imported};
use crate::known_functions::{
    parse_shape_value,
    apply_known_function, apply_known_kthvalue_shape,
    apply_known_reduction, apply_known_topk_shape, apply_method_call, classify_known_function,
    fixed_axis, joins_variadic_shape, stack_axis,
    classify_method_call, compute_array_split_shapes, compute_chunk_shapes,
    compute_einops_pack_shape, compute_fixed_axis_split_shapes, compute_split_shapes,
    compute_torch_split_shapes,
    add_to_dim, compute_unbind_shape, multiply_dim, torch_method_reading,
};
use crate::incremental::{
    NodeRef, PrePass, PropPlan, PropagateOutput, Segment, UnitMemo, UnitRun, unit_nodes,
};
use crate::layers::{
    UNPROVEN_DIM, apply_layer_application, apply_layer_kind, classify_inline_constructor,
    strip_self_prefixes,
};
use crate::python_ast::{
    ClassHierarchy, SelfAttrWrite, collect_global_names, dim_symbols, directly_in_class,
    dynamic_attribute, extract_call_arguments, insert_identifiers, insert_target_names, only_wrapped,
    add_int_field_aliases, self_attr_aliases_from_writes, tuple_bound_calls,
};
use crate::resolution::{
    ResolutionCache, bind_call_arguments, resolve_call_target, resolve_imported_function_shape,
    resolve_imported_function_signature,
};

use crate::types::*;

mod flow;
mod inner;
mod layer_dims;
mod library;
mod modules;
pub(crate) mod trees;

pub(crate) use modules::LIBRARIES;
use flow::{Marked, Replay, collect_flow};
use trees::{CallTrees, Tree, map_leaves, subtree, tree_of, value_of};
pub(crate) use layer_dims::has_int_annotation;
use layer_dims::{parameter_annotation, replace_words};
use modules::{
    Field, Module, apply_module, apply_sequence_call, changed_in_place, field_of, imported_class,
    imported_module_of, literal_index, loop_variables, shape_of_indexed_module_call, shape_of_loop_module_call,
};
use inner::{
    called_lambda, comprehension_names, is_builtin_call, is_single_array_argument, lambda_argument,
    scan_lambda_output, shape_of_batched_lambda, shape_of_direct_lambda, shape_of_lambda_call, shape_of_sum,
};

/// With `NDIM_DUMP_SOURCES=<dir>`, each source that a test analyzes goes to
/// that folder. `oracle/check.py` runs them in the real libraries.
#[cfg(test)]
fn dump_test_source(text: &str) {
    use std::hash::{Hash, Hasher};
    let Some(dir) = std::env::var_os("NDIM_DUMP_SOURCES") else {
        return;
    };
    if text.len() > 20_000 {
        return;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    let _ = std::fs::write(PathBuf::from(dir).join(format!("t{:016x}.py", hasher.finish())), text);
}

pub fn analyze_layer_shapes<F>(
    node: Node,
    text: &str,
    search_roots: &[PathBuf],
    read_file: F,
    max_depth: usize,
    cache: Option<&ResolutionCache>,
) -> Result<LayerShapeAnalysis, String>
where
    F: Fn(&PathBuf) -> Option<String>,
{
    #[cfg(test)]
    dump_test_source(text);
    if too_deep(node) {
        return Ok(LayerShapeAnalysis::default());
    }
    if let Some(cache) = cache {
        cache.revalidate(&[]);
    }
    let pre = PrePass::whole_tree(node, text, search_roots, &read_file, max_depth, cache)?;
    finish_analysis(node, text, search_roots, &read_file, max_depth, cache, pre, None)
        .map(LayerShapeAnalysis::without_free_marks)
}

/// The deepest syntax tree that the analysis reads. Each pass over a tree is
/// recursive. CPython refuses a file far below this depth, so that a deeper
/// tree is not a real file, and such a file has no analysis at all.
const MAX_SYNTAX_DEPTH: u32 = 1000;

/// Whether the tree of `node` goes below `MAX_SYNTAX_DEPTH`. This walk uses no
/// stack. One byte of text gives no more than `DEPTH_OF_A_BYTE` levels, so a
/// short node cannot reach the limit and the walk does not enter it. The walk
/// then costs about one step for each statement of the file.
pub(crate) fn too_deep(node: Node) -> bool {
    const DEPTH_OF_A_BYTE: usize = 4;
    let mut cursor = node.walk();
    loop {
        let here = cursor.node();
        let reach = cursor.depth() as usize + 8 + here.byte_range().len() * DEPTH_OF_A_BYTE;
        if reach > MAX_SYNTAX_DEPTH as usize && cursor.goto_first_child() {
            if cursor.depth() > MAX_SYNTAX_DEPTH {
                return true;
            }
            continue;
        }
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() {
                return false;
            }
        }
    }
}

/// `analyze_layer_shapes` without the check of the cache against the disk,
/// for a nested analysis of another file that runs inside one (see
/// `modules`). The relative imports of the document do not apply to it.
fn analyze_tree<F>(
    node: Node,
    text: &str,
    search_roots: &[PathBuf],
    read_file: &F,
    max_depth: usize,
    cache: Option<&ResolutionCache>,
) -> Result<LayerShapeAnalysis, String>
where
    F: Fn(&PathBuf) -> Option<String>,
{
    crate::resolution::with_document(None, || {
        let pre = PrePass::whole_tree(node, text, search_roots, read_file, max_depth, cache)?;
        finish_analysis(node, text, search_roots, read_file, max_depth, cache, pre, None)
    })
}

/// Same result as `analyze_layer_shapes`, with the pre-passes taken from
/// `memo` for each top-level statement that did not change. `memo` becomes
/// the memo for the next call. Without a `cache` there is no way to know a
/// file on disk changed, so nothing is kept.
pub fn analyze_layer_shapes_with_memo<F>(
    node: Node,
    text: &str,
    search_roots: &[PathBuf],
    read_file: F,
    max_depth: usize,
    cache: Option<&ResolutionCache>,
    memo: &mut UnitMemo,
) -> Result<LayerShapeAnalysis, String>
where
    F: Fn(&PathBuf) -> Option<String>,
{
    let Some(cache) = cache else {
        *memo = UnitMemo::default();
        return analyze_layer_shapes(node, text, search_roots, read_file, max_depth, None);
    };
    cache.revalidate(&[]);
    let (pre, mut next) = match memo.prepass(node, text, search_roots, &read_file, max_depth, cache) {
        Ok((pre, next)) => (pre, Some(next)),
        Err(_) if too_deep(node) => {
            *memo = UnitMemo::default();
            return Ok(LayerShapeAnalysis::default());
        }
        Err(_) => (
            PrePass::whole_tree(node, text, search_roots, &read_file, max_depth, Some(cache))?,
            None,
        ),
    };
    let analysis = finish_analysis(
        node,
        text,
        search_roots,
        &read_file,
        max_depth,
        Some(cache),
        pre,
        next.as_mut(),
    );
    *memo = match analysis {
        Ok(_) => next.unwrap_or_default(),
        Err(_) => UnitMemo::default(),
    };
    analysis.map(LayerShapeAnalysis::without_free_marks)
}

#[allow(clippy::too_many_arguments)]
fn finish_analysis<F>(
    node: Node,
    text: &str,
    search_roots: &[PathBuf],
    read_file: &F,
    max_depth: usize,
    cache: Option<&ResolutionCache>,
    pre: PrePass,
    next: Option<&mut UnitMemo>,
) -> Result<LayerShapeAnalysis, String>
where
    F: Fn(&PathBuf) -> Option<String>,
{
    let PrePass {
        mut scopes,
        imports,
        layer_records,
        self_attr_layers,
        writes: self_attr_writes,
        hierarchy,
        plan,
    } = pre;
    let unmark = |dim: &mut String| {
        if has_mark(dim) {
            *dim = if is_variadic_dim(dim) { "...".to_string() } else { UNKNOWN_DIM.to_string() };
        }
    };
    // An annotation dim with the text of a mark would read as marked. The
    // probe function writes marked dims of the caller on purpose.
    for scope in scopes.iter_mut().filter(|s| s.function_name.as_deref() != Some(modules::PROBE_FUNCTION)) {
        for dim in scope.shapes.values_mut().flatten() {
            unmark(dim);
        }
        scope.declared_dims_mut().for_each(unmark);
    }
    let mut aliases = self_attr_aliases_from_writes(&self_attr_writes, text);
    add_int_field_aliases(node, text, &self_attr_writes, &mut aliases);
    let pass = PassInput {
        node,
        text,
        imports: &imports,
        layer_records: &layer_records,
        self_attr_layers: &self_attr_layers,
        aliases: &aliases,
        self_attr_writes: &self_attr_writes,
        hierarchy: &hierarchy,
        search_roots,
        read_file,
        max_depth,
        cache,
    };
    let (applications, errors, assignment_shapes) = match (plan, next) {
        (Some(plan), Some(next)) => propagate_planned(&pass, &mut scopes, plan, next)?,
        _ => propagate_calls(&pass, &mut scopes)?,
    };

    let mut layers = HashMap::new();
    for rec in &layer_records {
        layers.insert(rec.name.clone(), strip_self_prefixes(rec.kind.clone()));
    }

    Ok(LayerShapeAnalysis {
        scopes,
        layers,
        applications,
        errors,
        assignment_shapes,
    })
}

/// A non-annotated assignment whose RHS the analyzer could not shape.
/// `kind` buckets the cause (e.g. `"subscript"`, `"call:jnp.diff"`) so the
/// coverage harness can rank gaps by how often they actually occur.
#[derive(Debug, Clone, PartialEq)]
#[cfg(test)]
pub struct DarkSpot {
    pub line: u32,
    pub kind: String,
}

/// Shape-coverage of a single source file: how many assignments got a shape
/// vs. went dark, and what the dark ones were. Drives the corpus harness that
/// prioritizes which structural gaps / functions to implement next.
#[derive(Debug, Clone, PartialEq)]
#[cfg(test)]
pub struct CoverageReport {
    /// Non-annotated, non-`_` assignments considered.
    pub total: usize,
    pub shaped: usize,
    pub dark: Vec<DarkSpot>,
}

/// Run the analyzer over a file and report which assignments went dark.
#[cfg(test)]
pub fn analyze_coverage<F>(
    node: Node,
    text: &str,
    search_roots: &[PathBuf],
    read_file: F,
    max_depth: usize,
    cache: Option<&ResolutionCache>,
) -> Result<CoverageReport, String>
where
    F: Fn(&PathBuf) -> Option<String>,
{
    let analysis = analyze_layer_shapes(node, text, search_roots, read_file, max_depth, cache)?;
    let shaped: std::collections::HashSet<(u32, &str)> = analysis
        .assignment_shapes
        .iter()
        .map(|r| (r.line, r.name.as_str()))
        .collect();

    let imports = ImportScopes::new(node, text)?;
    let items = collect_assignment_items(node, text)?;

    let mut total = 0;
    let mut shaped_count = 0;
    let mut dark = Vec::new();

    for (lhs, rhs, assignment) in items {
        // Annotated assignments carry a user-written shape — not a gap.
        if assignment.child_by_field_name("type").is_some() {
            continue;
        }
        let names: Vec<String> = match lhs {
            Lhs::Single(name) | Lhs::Augmented(name) => vec![name],
            Lhs::Tuple(targets) => targets
                .iter()
                .flat_map(|t| t.names())
                .map(str::to_string)
                .collect(),
        };
        if names.is_empty() {
            continue; // all `_` targets
        }
        let line = assignment.start_position().row as u32;
        total += 1;
        if names.iter().any(|n| shaped.contains(&(line, n.as_str()))) {
            shaped_count += 1;
        } else {
            dark.push(DarkSpot {
                line,
                kind: dark_spot_kind(rhs, text, imports.at(rhs.start_byte())),
            });
        }
    }

    Ok(CoverageReport {
        total,
        shaped: shaped_count,
        dark,
    })
}

/// Bucket a dark assignment's RHS by cause. Calls are labelled with their
/// (resolved) function name so missing functions surface by name.
#[cfg(test)]
fn dark_spot_kind(rhs: Node, text: &str, import_map: &HashMap<String, ImportPath>) -> String {
    match rhs.kind() {
        "subscript" => "subscript".to_string(),
        "unary_operator" => "unary".to_string(),
        "binary_operator" => "binary_operator".to_string(),
        "attribute" => "attribute".to_string(),
        "call" => {
            let Some(func) = rhs.child_by_field_name("function") else {
                return "call".to_string();
            };
            // Inline-call functions (e.g. `vmap(f)(x)`) have no plain name.
            if func.kind() == "call" {
                return "call:inline".to_string();
            }
            let Ok(raw) = func.utf8_text(text.as_bytes()) else {
                return "call".to_string();
            };
            let resolved = resolve_call_target(raw, import_map);
            let name = if resolved.parts.is_empty() {
                raw.to_string()
            } else {
                resolved.parts.join(".")
            };
            format!("call:{name}")
        }
        other => other.to_string(),
    }
}

fn find_scoped_layer<'a>(
    records: &'a [LayerAssignment],
    scopes: &[FunctionShapeScope],
    index: &ScopeIndex,
    call_byte: usize,
    target: &str,
) -> Option<&'a LayerAssignment> {
    let mut best: Option<(usize, usize)> = None;
    for (i, rec) in records.iter().enumerate() {
        if rec.name != target {
            continue;
        }
        let Some(rec_scope_idx) = index.lookup(rec.byte_position) else {
            continue;
        };
        let rec_scope = &scopes[rec_scope_idx];
        if rec_scope.start_byte <= call_byte && call_byte < rec_scope.end_byte {
            let size = rec_scope.end_byte - rec_scope.start_byte;
            match best {
                None => best = Some((i, size)),
                Some((_, prev)) if size <= prev => best = Some((i, size)),
                _ => {}
            }
        }
    }
    best.map(|(i, _)| &records[i])
}

// ── Recursive shape evaluator (#34) ─────────────────────────────────────
//
// Replaces the flat query-based extraction (extract_calls) with a
// recursive tree walk.
// For each assignment `lhs = rhs`, we call shape_of_expression(rhs) which
// recurses into nested calls, chained methods, unary wraps, parenthesised
// expressions, identifiers, and subscripts.

/// Byte ranges of the values of a name, or `None` (`ShapeCtx::name_values`).
type NameValues = Option<Vec<(usize, usize)>>;

type ObjectFields = HashMap<((usize, usize), bool, String), Option<Option<Vec<String>>>>;

/// Context shared across recursive shape_of_expression calls within a single
/// propagate_calls pass.
struct ShapeCtx<'a> {
    text: &'a str,
    imports: &'a ImportScopes,
    layer_records: &'a [LayerAssignment],
    /// `self.<attr>` → layer bindings keyed by defining class range, from
    /// constructor assignments in `__init__`. Used to resolve
    /// `jax.vmap(self.<attr>)(x)` (issue #35) and direct `self.<attr>(x)` calls.
    self_attr_layers: &'a HashMap<String, Vec<ScopedSelfAttrLayer>>,
    /// `<attr>` → identifier bindings keyed by defining class range, from
    /// `self.<attr> = <ident>` assignments. Used to canonicalize symbolic
    /// dims (`self.dt_rank` ≡ `dt_rank`) before storage, resolved by the
    /// call-site byte via `self_attr_alias_at` — mirrors `self_attr_layers`.
    aliases: &'a HashMap<String, Vec<ScopedSelfAttrAlias>>,
    /// Every `self.<attr>` write of the file (`ShapeCtx::layer_at`).
    attr_writes: &'a [SelfAttrWrite<'a>],
    /// The dims of layer constructors written with their values: per place of
    /// the constructor and dim text (`ShapeCtx::layer_at`).
    layer_dims: std::cell::RefCell<HashMap<(usize, String), String>>,
    root: Node<'a>,
    hierarchy: &'a ClassHierarchy,
    /// Workspace/site-packages search roots, for resolving imported helper
    /// functions on disk (cross-file return-type tracing).
    search_roots: &'a [PathBuf],
    read_file: &'a dyn Fn(&PathBuf) -> Option<String>,
    max_depth: usize,
    cache: Option<&'a ResolutionCache>,
    scopes: &'a mut [FunctionShapeScope],
    /// Every `name = vmap(...)` of the file, per name. `ShapeCtx::vmap_target`
    /// decides which one a read of the name means.
    vmap_targets: &'a mut HashMap<String, Vec<VmapInfo>>,
    applications: &'a mut Vec<LayerApplication>,
    errors: &'a mut Vec<ShapeError>,
    /// Per-assignment shape records for inlay hints (issue #28).
    assignment_shapes: &'a mut Vec<AssignmentShape>,
    /// Monotonic counter for synthetic variable names used to bind inline
    /// expression shapes so that known-function / method-call helpers can
    /// look them up by name.
    synthetic_counter: usize,
    /// Side-channel map for synthetic bindings. Entries here are visible
    /// to `resolve_shape` lookups but are NOT persisted to
    /// `scopes[...].shapes`, preventing __synth_* keys from leaking
    /// into the LSP's inlay hints.
    synthetics: HashMap<usize, HashMap<String, Vec<String>>>,
    /// Source text of each synthetic binding, to show the user's own
    /// expression where an error message names a synthetic.
    synthetic_text: HashMap<String, String>,
    /// Real dimension behind an integer name unpacked from `x.shape`
    /// (`a, b, c = x.shape`), so `reshape(a * b, c)` shows `b*s`. Dropped
    /// when the name is rebound.
    scalar_dims: HashMap<(usize, String), String>,
    /// The integer defaults of the parameters that the call of a specialized
    /// scope leaves out. `default_read` says that a rule used one, so the
    /// result holds only for this call.
    call_defaults: HashMap<(usize, String), String>,
    default_read: Cell<bool>,
    /// A chain loop whose steps give different shapes ran: the line in the
    /// loop shows no hint, and the name after the loop has the last shape.
    varied_chain: bool,
    /// The module instances whose method body runs now, innermost last.
    instances: Vec<Submodule>,
    /// Names whose current binding is a homogeneous tuple carry (`init = (h,
    /// c)`, a scan carry, a seeded carry parameter): the one shape stands for
    /// every element. Any other name with a shape is an array only when
    /// `name_is_array` proves it. Dropped when the name is rebound. The value
    /// is the number of items of the tuple, each an array: 0 when the number
    /// is not known or an item may be a tuple.
    tuple_carries: HashMap<(usize, String), usize>,
    /// The items of the other tuples: a parameter with a tuple annotation, or a
    /// name whose items differ in shape. Such a name has no shape itself.
    tuple_items: HashMap<(usize, String), TupleItems>,
    /// The names that hold a container of arrays (`trees`).
    trees: HashMap<(usize, String), Tree>,
    last_trees: Option<CallTrees>,
    writes_dicts: OnceCell<bool>,
    /// The byte ranges of the values that plain assignments give a name in a
    /// scope, in source order. `None` when another form binds the name.
    name_values: RefCell<HashMap<(usize, String), NameValues>>,
    /// `function_definition` node for each entry of `scopes` (aligned by
    /// index; `None` for the module scope at index 0), precomputed once so
    /// lazy call-site parameter seeding (`specialize_callee_call`) can find
    /// a callee's own body/return statements without re-walking the whole
    /// tree per call site.
    scope_function_nodes: &'a [Option<Node<'a>>],
    /// Stack of scope indices currently being lazily specialized (lazy
    /// call-site parameter seeding) — a recursion/cycle guard. Re-entering a
    /// scope already on this stack (direct or mutual recursion) aborts that
    /// specialization with `None` rather than looping forever; depth is
    /// additionally capped at `MAX_SPECIALIZATION_DEPTH`.
    active_specializations: Vec<usize>,
    /// The values of `self` fields that are open now (`self_tensor_shape`).
    field_reads: Vec<usize>,
    /// How many `shape_of_expression` calls are open.
    expression_depth: usize,
    /// What `MAX_STATEMENT_STEPS` leaves for the statement that runs.
    steps_left: usize,
    /// Results of the checks that follow a name to its bindings (see
    /// `checked_name`).
    name_checks: RefCell<HashMap<(NameCheck, usize, String), bool>>,
    /// Whether a check that runs met a name that it already follows.
    name_cycle: Cell<bool>,
    /// Scope indices that have already had a successful specialization (see
    /// `specialize_callee_call`). The first one leaves its local shapes in the
    /// scope, for the statements that are read after it.
    specialized_scopes: std::collections::HashSet<usize>,
    /// What each known call made of the body of its callee (`join_body_runs`).
    body_runs: Vec<BodyRun>,
    /// The hints of the last run that added nothing to `body_runs`, and
    /// whether that run read a default.
    silent_hints: (Vec<AssignmentShape>, bool),
    /// The function that a call runs now, when it has several return
    /// statements, and what the ones up to here give (`flow::Event::Return`).
    returned: Option<(usize, Vec<SpecializedReturn>)>,
    /// The module that a call which runs now gives a parameter of its callee.
    param_modules: HashMap<(usize, String), Submodule>,
    /// The number, `None`, `True`, or `False` that a call which runs now gives a
    /// parameter of its callee; empty for a number that the file does not show.
    /// Also a tuple of integers.
    param_values: HashMap<(usize, String), String>,
    /// The argument, as its byte range, that a call which runs now gives a
    /// parameter that its callee never binds again (`given_argument`).
    param_args: HashMap<(usize, String), (usize, usize)>,
    /// Snapshot of every scope's `shapes` map taken ONCE, before any
    /// assignment is processed and before any specialization ever runs —
    /// i.e. exactly the jaxtyping/scalar-type annotations `extract_
    /// jaxtyping_shapes` produced, call-site-independent by construction.
    ///
    /// This is the correctness-critical piece of lazy call-site parameter
    /// seeding: `specialize_callee_call` must always start a fresh
    /// specialization from THIS baseline, never from the live (mutable)
    /// `scopes[...].shapes` — the live map may already carry a PRIOR call
    /// site's seeded params/locals (first-call-wins write-back), and
    /// blindly cloning it as the new starting point would leak that other
    /// call site's argument shapes into this one (`x.entry(name).or_insert`
    /// is a no-op once `x` is already present). Also used to decide,
    /// call-site-independently, whether a callee is "fully annotated" (safe
    /// for `bind_user_function_args`'s body-tracing path) vs. needs seeding.
    original_shapes: &'a [HashMap<String, Vec<String>>],
    /// Lexical links between function scopes (closures reading variables of
    /// the enclosing function).
    links: &'a ScopeLinks<'a>,
    submodules: &'a Submodules,
    /// Names some `global` statement of the file mentions, found on first use.
    global_names: std::cell::OnceCell<HashSet<String>>,
    /// Class bodies by byte range, and where each class starts.
    classes: ScopeIndex,
    class_starts: Vec<usize>,
    /// Plain assignments at module level (class bodies excluded) seen so far,
    /// per name, so a function can read the name as a module global.
    module_writes: HashMap<String, ModuleWrites>,
    /// Names some class body binds. Class bodies share scope 0 with the
    /// module, so a global of one of these names is not told apart from it.
    class_body_names: std::cell::OnceCell<HashSet<String>>,
    /// Per scope and name: where the top-level statement of the scope starts,
    /// when no function around it binds the name (`module_global`).
    global_scopes: std::cell::RefCell<HashMap<(usize, String), Option<usize>>>,
    /// Per name: the end of each module-level assignment (`module_global`).
    module_values: std::cell::RefCell<HashMap<String, Option<Vec<usize>>>>,
    /// How the module scope binds each name, found on first use.
    module_index: std::cell::OnceCell<ModuleIndex>,
    /// The names the jaxtyping annotations of the file use as dims, found on
    /// first use. A constant of such a name stays a name (`integer_constant`).
    annotation_symbols: std::cell::OnceCell<HashSet<String>>,
    /// The names that some line of the file assigns a value that starts with
    /// `(`, found on first use. Only such a name can hold a tuple literal.
    tuple_names: std::cell::OnceCell<HashSet<String>>,
    /// The names that some line of the file assigns a lambda (`named_lambda`).
    lambda_names: std::cell::OnceCell<HashSet<String>>,
    /// The names that can hold an integer constant (`can_be_constant`).
    constant_names: std::cell::OnceCell<HashSet<String>>,
    /// The names that can hold a module of this file (`name_module`): a line
    /// assigns them `Class(...`, or a parameter has the annotation `Class`.
    module_holders: std::cell::OnceCell<HashSet<String>>,
    /// The dims of a field per class, whether the class is open, and field
    /// (`object_field`).
    object_fields: RefCell<ObjectFields>,
    /// The fields that one class writes more than once (`instance_field_value`).
    rewritten_fields: std::cell::OnceCell<HashSet<String>>,
    /// Whether the text has `.numpy(` (`shape_of_known_method`).
    converts_to_numpy: std::cell::OnceCell<bool>,
    /// Names assigned an integer literal so far, to try them as constant dims.
    int_names: HashSet<String>,
    /// Per scope owner (a node id), name, and number of names that the value can
    /// still follow: the integer the name stands for.
    int_consts: std::cell::RefCell<HashMap<(usize, String, usize), Option<String>>>,
    /// Closure scopes currently being evaluated at a call made from inside
    /// their enclosing function, so a name they do not bind resolves to the
    /// enclosing function's live shapes: Python reads those at call time.
    /// Outside these scopes (the whole-file pass evaluates a closure body at
    /// its definition) enclosing variables stay unknown.
    call_time: Vec<usize>,
    /// Names a lambda or comprehension being evaluated binds to something
    /// that is not a known array, per scope: a lookup finds nothing for them,
    /// whatever an enclosing scope or the module holds under the same name.
    inner_masked: Vec<(usize, String)>,
    /// Per binder node (a lambda or comprehension) and name: bound to a Python
    /// number, or to an array, while the body is evaluated.
    inner_scalars: HashSet<(usize, String)>,
    inner_arrays: HashSet<(usize, String)>,
}

/// The module-level assignments of one name seen so far.
struct ModuleWrites {
    count: usize,
    /// The shape every write left the name with. `None` once a write left it
    /// unknown or two writes disagreed.
    shape: Option<Vec<String>>,
}

/// A class that defines a method, and the scope of the method.
type MethodScope = ((usize, usize), usize);

/// Lexical facts about function scopes. `locals`, `poisoned`, and `captures`
/// are computed only for closures, methods in a function, and the functions
/// that enclose them (every other entry stays empty).
struct ScopeLinks<'t> {
    scope_index: ScopeIndex,
    /// Enclosing function scope. `None` for module-level functions and for
    /// methods, whose class body sits between them and the function.
    parent: Vec<Option<usize>>,
    /// Names the scope binds itself: parameters, assignment targets, loop and
    /// `with` targets, imports, nested `def`/`class` names, `global` names.
    /// A `nonlocal` name is not local.
    locals: Vec<HashSet<String>>,
    /// Names a nested closure or method rebinds through `nonlocal`. A call can change
    /// them at any time, so lookups in this scope treat them as unknown.
    poisoned: Vec<HashSet<String>>,
    /// The scope mentions a name that an enclosing function binds.
    captures: Vec<bool>,
    /// Another function of the same name is defined in the same function or
    /// class body, or at module level.
    redefined: Vec<bool>,
    /// The names of each scope that may not mean a function: see
    /// `ScopeLinks::hiding`. Filled on the first look, as most scopes of an
    /// edit replay from the memo.
    hiding: Vec<OnceCell<HashSet<String>>>,
    root: Node<'t>,
    imports: &'t ImportScopes,
    function_nodes: &'t [Option<Node<'t>>],
    class_index: ScopeIndex,
    class_ranges: &'t [(usize, usize)],
    text: &'t str,
    /// The class whose body holds the definition of each scope.
    class_of: Vec<Option<(usize, usize)>>,
    methods: HashMap<String, Vec<MethodScope>>,
}

impl ScopeLinks<'_> {
    /// Names that scope `idx` (0 is the module) binds other than by `def`, so
    /// a bare name there may not mean the function. A `global` name is here,
    /// a `nonlocal` name is not. `f = jax.jit(f)` after `def f` is not here:
    /// the name still means a function with that signature.
    fn hiding(&self, idx: usize, scopes: &[FunctionShapeScope]) -> &HashSet<String> {
        self.hiding[idx].get_or_init(|| {
            let mut bindings = Bindings::default();
            let body = self.function_nodes[idx].map_or(Some(self.root), |f| f.child_by_field_name("body"));
            if let Some(body) = body {
                collect_bindings(body, self.text, &mut bindings);
            }
            let mut names = bindings.bound;
            if let Some(body) = body {
                let functions = &bindings.functions;
                names.retain(|name| {
                    !functions.contains(name) || !only_wrapped(body, name, self.text, self.imports)
                });
            }
            names.extend(bindings.global);
            names.retain(|name| !bindings.nonlocal.contains(name));
            names.extend(scopes[idx].all_params.iter().cloned());
            if idx == 0 && self.text.contains("global") {
                collect_global_names(self.root, self.text, &mut names);
            }
            names
        })
    }

    /// The function around scope `idx`, also when a class body stands between
    /// them. Scope 0 and a function of the module have none.
    fn enclosing(&self, idx: usize) -> Option<usize> {
        self.parent[idx].or_else(|| {
            let class = self.class_of[idx]?;
            self.scope_index.lookup(class.0).filter(|&scope| scope != 0)
        })
    }

    /// Whether the body of `class` binds `name` other than by `def`.
    fn class_binds(&self, class: (usize, usize), name: &str) -> bool {
        let body = self
            .root
            .descendant_for_byte_range(class.0, class.1)
            .and_then(|node| node.child_by_field_name("body"));
        let mut own = Bindings::default();
        if let Some(body) = body {
            collect_bindings(body, self.text, &mut own);
        }
        own.bound.contains(name)
    }
}

struct ScopeLevel<'c> {
    scope: usize,
    shapes: &'c HashMap<String, Vec<String>>,
    synthetics: Option<&'c HashMap<String, Vec<String>>>,
    locals: &'c HashSet<String>,
    poisoned: &'c HashSet<String>,
}

/// Borrowed view of one scope's shapes plus its synthetic bindings, followed
/// by the enclosing scopes a closure evaluated at call time can see.
/// Passed to the apply helpers as `&dyn ShapeLookup` so no merged map is
/// ever cloned (#43).
struct ScopeShapes<'c> {
    here: ScopeLevel<'c>,
    outer: Vec<ScopeLevel<'c>>,
    /// Where a name no scope binds may be a module global of this scope.
    globals: (&'c ShapeCtx<'c>, usize),
}

impl ShapeLookup for ScopeShapes<'_> {
    fn shape(&self, name: &str) -> Option<&Vec<String>> {
        let ctx = self.globals.0;
        if !ctx.inner_masked.is_empty()
            && !self.here.shapes.contains_key(name)
            && ctx.inner_masked.iter().any(|(scope, n)| *scope == self.globals.1 && n == name)
        {
            return None;
        }
        for level in std::iter::once(&self.here).chain(&self.outer) {
            if level.poisoned.contains(name) {
                return None;
            }
            if let Some(shape) = level.shapes.get(name) {
                // A tuple carry is no array.
                let carry = !ctx.tuple_carries.is_empty()
                    && ctx.tuple_carries.contains_key(&(level.scope, name.to_string()));
                return (!carry).then_some(shape);
            }
            if let Some(shape) = level.synthetics.and_then(|s| s.get(name)) {
                return Some(shape);
            }
            if level.locals.contains(name) {
                return None;
            }
        }
        self.globals.0.module_global(name, self.globals.1)
    }

    fn tuple(&self, name: &str) -> Option<TupleItems> {
        self.globals.0.tuple_of(name, self.globals.1)
    }
}

/// Canonicalize every dim of a shape through the `self.<attr> = <ident>`
/// alias map (no-op when the map is empty or no dim mentions `self.`).
/// `byte` is the call/assignment site used to pick the enclosing class's
/// alias binding when the same attr is aliased differently across classes.
fn normalize_shape(
    shape: Vec<String>,
    aliases: &HashMap<String, Vec<ScopedSelfAttrAlias>>,
    hierarchy: &ClassHierarchy,
    byte: usize,
) -> Vec<String> {
    shape
        .into_iter()
        .map(|d| fold_literal_marks(bounded_dim(normalize_dim(&without_shape_mark(d), aliases, hierarchy, byte))))
        .collect()
}

/// Resolve `self.<attr>`'s aliased identifier through the class enclosing
/// `byte`, then its bases. Mirrors `ShapeCtx::self_attr_layer_at`.
fn resolve_alias_at<'a>(
    aliases: &'a HashMap<String, Vec<ScopedSelfAttrAlias>>,
    hierarchy: &ClassHierarchy,
    attr: &str,
    byte: usize,
) -> Option<&'a str> {
    hierarchy
        .resolve(aliases.get(attr)?, byte, |e| (e.class_start, e.class_end))
        .map(|e| e.value.as_str())
}

/// Replace each `self.<attr>` token in a dim expression with its aliased value
/// (e.g. `self.dt_rank + self.d_state` → `dt_rank + d_state` when both attrs
/// were assigned from same-named identifiers). Tokens whose attribute has no
/// alias (in the class enclosing `byte`) are left untouched.
fn normalize_dim(
    dim: &str,
    aliases: &HashMap<String, Vec<ScopedSelfAttrAlias>>,
    hierarchy: &ClassHierarchy,
    byte: usize,
) -> String {
    if !dim.contains("self.") {
        return dim.to_string();
    }
    let bytes = dim.as_bytes();
    let mut result = String::with_capacity(dim.len());
    let mut i = 0;
    while i < dim.len() {
        if dim[i..].starts_with("self.") {
            let attr_start = i + 5;
            let mut j = attr_start;
            while j < dim.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if let Some(val) = resolve_alias_at(aliases, hierarchy, &dim[attr_start..j], byte) {
                result.push_str(val);
                i = j;
                continue;
            }
        }
        let ch = dim[i..].chars().next().unwrap();
        result.push(ch);
        i += ch.len_utf8();
    }
    result
}

impl<'a> ShapeCtx<'a> {
    /// Add `error`, unless a value that it reads has a variadic dim. The rules
    /// count and index the dims of a shape, and such a shape has a rank that
    /// the file does not give, so the error is not proven.
    fn report(&mut self, error: ShapeError) {
        if !self.reads_variadic_dim(error.range) {
            self.push_error(error);
        }
    }

    /// Add an error of a layer. A layer reads the input from its last axis, so
    /// only an error about the rank depends on a variadic dim.
    fn report_layer(&mut self, error: ShapeError) {
        if error.message.contains("rank") || error.message.contains("at least") {
            self.report(error);
        } else {
            self.push_error(error);
        }
    }

    /// Add `error` with the names its source reads (`ShapeError::reads`).
    fn push_error(&mut self, mut error: ShapeError) {
        error.message = without_shape_mark(error.message);
        if let Some(node) = self.error_source(error.range) {
            let mut names = HashSet::new();
            insert_value_names(node, self.text, &mut names);
            let scope = self.links.scope_index.lookup(node.start_byte());
            let mut reads: HashSet<String> = HashSet::new();
            for name in &names {
                if let Some(shape) = scope.and_then(|scope| self.resolve_shape(name, scope)) {
                    reads.extend(
                        shape.iter().flat_map(|dim| dim_symbols(dim)).map(|word| {
                            word.strip_prefix(FREE_DIM).unwrap_or(word).to_string()
                        }),
                    );
                }
            }
            reads.extend(names);
            error.reads = reads.into_iter().collect();
            error.reads.sort_unstable();
        }
        self.errors.push(error);
    }

    /// The node of the source of an error at `range`. The range of a method
    /// call holds its arguments, not its receiver.
    fn error_source(&self, range: tree_sitter::Range) -> Option<Node<'a>> {
        let node = self.root.descendant_for_byte_range(range.start_byte, range.end_byte)?;
        Some(match node.parent() {
            Some(call) if node.kind() == "argument_list" => call,
            _ => node,
        })
    }

    /// The value of `result`. An error is reported as a mismatch of `variable`.
    fn check<T>(
        &mut self,
        result: Result<T, String>,
        variable: impl Into<String>,
        range: tree_sitter::Range,
    ) -> Option<T> {
        result.map_err(|message| self.report(ShapeError::mismatch(variable, message, range))).ok()
    }

    fn reads_variadic_dim(&self, range: tree_sitter::Range) -> bool {
        let Some(node) = self.error_source(range) else {
            return false;
        };
        let mut names = HashSet::new();
        insert_identifiers(node, self.text, &mut names);
        let Some(scope) = self.links.scope_index.lookup(node.start_byte()) else {
            return false;
        };
        names.iter().any(|name| {
            self.resolve_shape(name, scope).is_some_and(|shape| shape.iter().any(|dim| is_variadic_dim(dim)))
        })
    }

    /// Give the next statement of the file its steps. A statement in the body
    /// of a call runs on the steps of the statement with the call.
    fn start_statement(&mut self) {
        if self.active_specializations.is_empty() {
            self.steps_left = MAX_STATEMENT_STEPS;
        }
    }

    /// The values of `name` in `scope` from the statements before `limit`,
    /// without the rebindings that keep the value (`gives_back`).
    /// Only the full scope (`usize::MAX`) is kept for the next call.
    fn name_values(&self, scope: usize, name: &str, limit: usize) -> NameValues {
        let key = (scope, name.to_string());
        if limit == usize::MAX
            && let Some(known) = self.name_values.borrow().get(&key)
        {
            return known.clone();
        }
        let body = match self.scope_function_nodes[scope] {
            Some(function) => function.child_by_field_name("body"),
            None => Some(self.root),
        };
        let (mut values, mut bound) = (Vec::new(), false);
        let found: NameValues = body
            .filter(|body| {
                let kept = |statement: Node| self.gives_back(statement, name);
                collect_name_values_until(*body, name, self.text, &mut values, &mut bound, limit, &kept)
            })
            .map(|_| values.iter().map(|value| (value.start_byte(), value.end_byte())).collect());
        if limit == usize::MAX {
            self.name_values.borrow_mut().insert(key, found.clone());
        }
        found
    }

    /// Whether the assignment `statement` proves that `name` keeps its tree and
    /// its shapes: `m = eqx.apply_updates(m, u)`, or `(m, n), s = step((m, n), s)`
    /// for a function of this file that gives the parameter back.
    fn gives_back(&self, statement: Node, name: &str) -> bool {
        self.is_update(statement, name) || self.step_gives_back(statement, name).is_some()
    }

    /// `name = eqx.apply_updates(name, ...)`, also of optax.
    fn is_update(&self, statement: Node, name: &str) -> bool {
        let text = |node: Node| self.text.get(node.byte_range());
        let is_update = || {
            let (target, call) = (statement.child_by_field_name("left")?, statement.child_by_field_name("right")?);
            let function = call.child_by_field_name("function").and_then(text).filter(|f| f.ends_with("apply_updates"))?;
            let first = find_positional_arg_node(call.child_by_field_name("arguments")?, 0)?;
            let resolved = resolve_call_target(function, self.imports.at(call.start_byte()));
            let library = resolved.parts.len() == 2 && matches!(resolved.parts[0].as_str(), "equinox" | "optax");
            (library && text(target) == Some(name) && text(first) == Some(name)).then_some(())
        };
        statement.kind() == "assignment" && is_update().is_some()
    }

    fn step_gives_back(&self, statement: Node, name: &str) -> Option<()> {
        let text = |node: Node| self.text.get(node.byte_range());
        let items = |node: Node<'a>| -> Vec<Node<'a>> {
            node.named_children(&mut node.walk()).filter(|item| item.kind() != "comment").collect()
        };
        let is_tuple = |node: &Node| matches!(node.kind(), "pattern_list" | "tuple_pattern" | "tuple" | "expression_list");
        let statement = self.root.descendant_for_byte_range(statement.start_byte(), statement.end_byte())?;
        let call = statement.child_by_field_name("right").filter(|call| call.kind() == "call" && statement.kind() == "assignment")?;
        let callee = call.child_by_field_name("function").filter(|callee| callee.kind() == "identifier")?;
        let scope = find_callee_scope(text(callee)?, call.start_byte(), self.links, self.scopes)?;
        let function = self.scope_function_nodes[scope].filter(|_| !self.is_transformed(scope))?;
        let source = text(function)?;
        if source.starts_with("async") {
            return None;
        }
        let body = function.child_by_field_name("body")?;
        let mut returns = Vec::new();
        collect_own_return_exprs(body, &mut returns);
        let [mut returned] = returns[..] else {
            return None;
        };
        // The returned item at the place of `name`, down to a parameter.
        let mut target = statement.child_by_field_name("left")?;
        while is_tuple(&returned) && is_tuple(&target) {
            let (values, targets) = (items(returned), items(target));
            let mut holding = targets.iter().enumerate().filter(|(_, target)| mentions_name(**target, self.text, &|other| other == name));
            let (at, _) = holding.next()?;
            if holding.next().is_some() || values.len() != targets.len() || values.iter().any(|value| value.kind() == "list_splat") {
                return None;
            }
            (returned, target) = (values[at], targets[at]);
        }
        let mut names = vec![target];
        while let Some(node) = names.pop() {
            match node.kind() {
                "identifier" => {}
                _ if is_tuple(&node) => names.extend(items(node)),
                _ => return None,
            }
        }
        let param = text(returned).filter(|_| returned.kind() == "identifier")?;
        // The argument is written as the target.
        let args = extract_call_arguments(call.child_by_field_name("arguments")?, self.text).ok()?;
        let (_, argument) = bound_parameters(function, self.text, &args).into_iter().find(|(name, _)| name == param)?;
        let squeezed = |text: &str| text.split_whitespace().collect::<String>();
        let (mut values, mut bound) = (Vec::new(), false);
        let updates = |statement: Node| self.is_update(statement, param);
        let keeps = squeezed(argument) == squeezed(text(target)?)
            && !self.links.poisoned[scope].contains(param)
            && collect_name_values_until(body, param, self.text, &mut values, &mut bound, usize::MAX, &updates);
        (keeps && !bound).then_some(())
    }

    /// Whether the value at `range` is `name` itself after a call that gives
    /// the module back: `model.to(device)`, `model.eval()`,
    /// `eqx.nn.inference_mode(model)`.
    fn keeps_module(&self, range: (usize, usize), name: &str) -> bool {
        let text = |node: Node| self.text.get(node.byte_range());
        let Some(call) = self.root.descendant_for_byte_range(range.0, range.1).filter(|node| node.kind() == "call")
        else {
            return false;
        };
        let (Some(function), Some(arguments)) = (call.child_by_field_name("function"), call.child_by_field_name("arguments"))
        else {
            return false;
        };
        if function.kind() == "attribute" && function.child_by_field_name("object").and_then(text) == Some(name) {
            let method = function.child_by_field_name("attribute").and_then(text);
            return matches!(
                method,
                Some("to" | "cuda" | "cpu" | "eval" | "train" | "half" | "float" | "double" | "requires_grad_")
            );
        }
        let callee = text(function).and_then(|callee| callee.rsplit('.').next());
        matches!(callee, Some("inference_mode" | "tree_inference"))
            && arguments.named_child(0).and_then(text) == Some(name)
    }

    /// The layer that the plain name `target` holds at the call at
    /// `call_byte`. Python scope and statement order decide: a parameter or a
    /// local of a scope between hides an outer layer, a call uses the last
    /// binding before it, and a name with a binding that is not proven to
    /// reach the call (two branches, a later binding in the same loop, a
    /// second binding of an outer name) holds no known layer.
    fn local_layer(&self, call_byte: usize, target: &str) -> Option<&'a LayerAssignment> {
        let index = &self.links.scope_index;
        let last = find_scoped_layer(self.layer_records, self.scopes, index, call_byte, target)?;
        let call_scope = index.lookup(call_byte)?;
        let layer_scope = index.lookup(last.byte_position)?;
        let mut scope = call_scope;
        while scope != layer_scope {
            if self.scopes[scope].all_params.iter().any(|param| param == target)
                || self.links.hiding(scope, self.scopes).contains(target)
            {
                return None;
            }
            if scope == 0 {
                break;
            }
            scope = self.links.enclosing(scope).unwrap_or(0);
        }
        let at = self.root.descendant_for_byte_range(call_byte, call_byte)?;
        if bound_in_expression(at, target, self.text)
            || self.scopes[layer_scope].all_params.iter().any(|param| param == target)
        {
            return None;
        }
        // The body of a class is a scope of its own, and `global` or
        // `nonlocal` lets any function write the name.
        let mut around = at.parent();
        let mut loop_end = None;
        while let Some(node) = around {
            match node.kind() {
                "class_definition" if self.links.class_binds((node.start_byte(), node.end_byte()), target) => {
                    return None;
                }
                "function_definition" | "class_definition" | "module" | "lambda" => break,
                "for_statement" | "while_statement" => loop_end = Some(node.end_byte()),
                _ => {}
            }
            around = node.parent();
        }
        let declared = |line: &str| {
            let line = line.trim_start();
            (line.starts_with("global ") || line.starts_with("nonlocal ")) && dim_symbols(line).any(|word| word == target)
        };
        if (self.text.contains("global ") || self.text.contains("nonlocal ")) && self.text.lines().any(declared) {
            return None;
        }
        let record_of = |(start, end): (usize, usize)| {
            let arguments = self.root.descendant_for_byte_range(start, end)?.child_by_field_name("arguments")?;
            self.layer_records
                .iter()
                .find(|record| record.name == target && record.byte_position == arguments.start_byte())
        };
        let moved = |values: Vec<(usize, usize)>| -> Vec<(usize, usize)> {
            values.into_iter().filter(|value| !self.keeps_module(*value, target)).collect()
        };
        if layer_scope != call_scope {
            // The function can run between two bindings of the outer name.
            let [only] = moved(self.name_values(layer_scope, target, usize::MAX)?)[..] else {
                return None;
            };
            return record_of(only);
        }
        // A binding of another form after the call, and outside each loop
        // around the call, does not reach it.
        let values = match self.name_values(layer_scope, target, usize::MAX) {
            Some(values) => values,
            None => self.name_values(layer_scope, target, loop_end.unwrap_or(call_byte))?,
        };
        let values = moved(values);
        let before: Vec<(usize, usize)> = values.iter().copied().filter(|value| value.1 <= call_byte).collect();
        let binding = *before.last()?;
        let value = self.root.descendant_for_byte_range(binding.0, binding.1)?;
        let mut block = value.parent();
        while let Some(node) = block.filter(|node| !matches!(node.kind(), "block" | "module")) {
            block = node.parent();
        }
        let reaches = block.is_some_and(|block| block.start_byte() <= call_byte && call_byte < block.end_byte());
        if !reaches && before.len() > 1 {
            // Each binding gives the same layer, or each one keeps the shape.
            let records: Option<Vec<&LayerAssignment>> = before.iter().map(|value| record_of(*value)).collect();
            let same = records.is_some_and(|records| {
                records.iter().all(|record| record.kind == records[0].kind)
                    || records.iter().all(|record| matches!(record.kind, LayerKind::ShapePreserving { .. }))
            });
            if !same {
                return None;
            }
        }
        if let Some(end) = loop_end
            && values.iter().any(|value| value.1 > call_byte && value.1 <= end)
        {
            // A later binding in a loop around the call arrives on the next pass.
            return None;
        }
        record_of(binding)
    }

    /// Resolve `self.<attr>` to the layer bound in the class enclosing `byte`,
    /// else in its bases (MRO order). Unrelated classes never match, and a
    /// base the file does not define ends the search with None.
    fn self_attr_layer_at(&self, attr: &str, byte: usize) -> Option<LayerKind> {
        let entries = self.self_attr_layers.get(attr)?;
        let found = self.hierarchy.resolve(entries, byte, |e| (e.class_start, e.class_end))?;
        // Two different layers for one field (the branches of an `if`): the
        // file does not say which one a call gets.
        // Layers that all keep the shape are the exception. A write of another
        // value (`self.fc = make_head()`) also leaves the field unknown.
        let class = (found.class_start, found.class_end);
        let own: Vec<&ScopedSelfAttrLayer> =
            entries.iter().filter(|e| (e.class_start, e.class_end) == class).collect();
        let keeps_shape = own.iter().all(|e| matches!(e.kind, LayerKind::ShapePreserving { .. }));
        let writes = self.attr_writes.iter().filter(|write| write.class == class && write.attr == attr).count();
        if (!keeps_shape && own.iter().any(|e| e.kind != found.kind)) || writes > own.len() {
            return None;
        }
        Some(self.layer_at(&found.kind, found.byte))
    }

    /// The annotated shape of `self.<field>` in the class enclosing `byte`,
    /// else in its bases. Same lookup as `self_attr_layer_at`.
    fn field_shape(&self, field: &str, byte: usize) -> Option<Vec<String>> {
        let sites: Vec<&ShapeDimensionSite> = self.scopes[0]
            .dimension_sites
            .iter()
            .filter(|site| site.binding.as_deref() == Some(field))
            .collect();
        let declarations: Vec<(usize, (usize, usize))> = sites
            .iter()
            .enumerate()
            .filter(|(_, site)| site.axis == 0)
            .map(|(i, site)| (i, self.hierarchy.class_at(site.range.start_byte)))
            .collect();
        let (first, _) = *self.hierarchy.resolve(&declarations, byte, |d| d.1)?;
        let shape = sites[first..]
            .iter()
            .enumerate()
            .take_while(|(axis, site)| site.axis == *axis)
            .map(|(_, site)| bounded_dim(site.value.clone()));
        Some(shape.collect())
    }

    /// The dims of the annotation that each class `module` can be gives `field`.
    /// `None` when a class before the annotation in MRO order binds the name in
    /// another way (a method, a property, a value, `self.<field> = ...`), when
    /// the annotation allows `None`, and when the file writes the field of an
    /// object that is not `self`. `Some(None)` for an annotation such as
    /// `jax.Array`, which has no dims.
    fn object_field(&self, module: &Submodule, field: &str) -> Option<Option<Vec<String>>> {
        let key = (module.class, module.open, field.to_string());
        if let Some(known) = self.object_fields.borrow().get(&key) {
            return known.clone();
        }
        let methods = self.links.methods.get(field);
        let lookup = |class: (usize, usize)| {
            let declared = self.hierarchy.fields(class).iter().filter(|name| *name == field).count();
            if declared == 0 {
                let bound = self.hierarchy.binds_attr(class, field)
                    || methods.is_some_and(|m| m.iter().any(|m| m.0 == class))
                    || self.attr_writes.iter().any(|write| write.attr == field && write.class == class);
                return bound.then_some(None);
            }
            let annotation = class_field_annotation(self.root, class, field, self.text)
                .filter(|_| declared == 1 && methods.is_none_or(|m| m.iter().all(|m| m.0 != class)));
            let plain = annotation.is_some_and(|annotation| !annotation.contains("None") && !annotation.contains("Optional"));
            if annotation.is_some_and(|annotation| matches!(annotation, "jax.Array" | "Array" | "np.ndarray" | "jnp.ndarray" | "torch.Tensor" | "Tensor")) {
                return Some(Some(None));
            }
            // `field_shape` alone goes on to a base when this class writes `field: int`.
            let own = |site: &ShapeDimensionSite| {
                site.binding.as_deref() == Some(field) && self.hierarchy.class_at(site.range.start_byte) == class
            };
            let array = plain && self.scopes[0].dimension_sites.iter().any(own);
            Some(array.then(|| self.field_shape(field, class.0)).flatten().map(Some))
        };
        let found = match module.open {
            true => self.hierarchy.resolve_each(module.class, lookup).filter(|all| all.iter().all(|shape| *shape == all[0])),
            false => self.hierarchy.mro(module.class).iter().find_map(|&class| lookup(class)).flatten().map(|shape| vec![shape]),
        };
        let found = found.and_then(|mut all| (!self.writes_object_field(field)).then(|| all.swap_remove(0)));
        self.object_fields.borrow_mut().insert(key, found.clone());
        found
    }

    /// Whether the file binds or deletes the attribute `field` of anything but
    /// `self`: `batch.images = other`, `setattr(batch, "images", other)`.
    fn writes_object_field(&self, field: &str) -> bool {
        let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
        self.text.match_indices(field).any(|(at, _)| {
            let bytes = self.text.as_bytes();
            let before = self.text[..at].trim_end().as_bytes().last();
            if bytes.get(at + field.len()).is_some_and(|b| is_word(*b)) || !matches!(before, Some(b'.' | b'"' | b'\'')) {
                return false;
            }
            let Some(node) = self.root.descendant_for_byte_range(at, at + field.len()) else {
                return false;
            };
            if before != Some(&b'.') {
                let call = node.parent().and_then(|string| string.parent()?.parent());
                return call.is_some_and(|call| {
                    call.kind() == "call"
                        && !self.text[call.byte_range()].starts_with("getattr")
                        && dynamic_attribute(call, self.text) == Some(field)
                });
            }
            let Some(mut target) = node.parent().filter(|parent| parent.kind() == "attribute") else {
                return false;
            };
            if target.child_by_field_name("object").and_then(|object| self.text.get(object.byte_range())) == Some("self") {
                return false;
            }
            while let Some(parent) = target.parent() {
                match parent.kind() {
                    "pattern_list" | "tuple_pattern" | "list_pattern" | "list_splat_pattern" | "parenthesized_expression"
                    | "tuple" | "list" | "expression_list" | "as_pattern_target" => target = parent,
                    "assignment" | "augmented_assignment" | "for_statement" | "for_in_clause" => {
                        return parent.child_by_field_name("left").is_some_and(|left| left.id() == target.id());
                    }
                    kind => return matches!(kind, "delete_statement" | "as_pattern"),
                }
            }
            false
        })
    }

    /// Whether `class` has `NamedTuple` as its one base.
    fn is_named_tuple(&self, class: (usize, usize)) -> bool {
        let bases = self
            .root
            .descendant_for_byte_range(class.0, class.1)
            .and_then(|class| self.text.get(class.child_by_field_name("superclasses")?.byte_range()));
        matches!(bases, Some("(NamedTuple)" | "(typing.NamedTuple)"))
    }

    /// The expression that the constructor call of `module` gives `field`.
    /// `Some(None)` when the annotation has to stand for the value: the class has
    /// another constructor, the call is not known or stands in another scope than
    /// `owner`, or a name of the expression has two bindings. `None` when the call
    /// has a star, which can give any value: `Batch(*[x[0] for x in batch])`.
    fn constructor_value(&self, module: &Submodule, field: &str, owner: usize) -> Option<Option<Node<'a>>> {
        let star = |arg: &CallArgument| {
            matches!(arg, CallArgument::Positional { value } | CallArgument::Keyword { value, .. } if value.len() > 1 && value.starts_with('*'))
        };
        if module.ctor_args.iter().any(star) {
            return None;
        }
        let mut positional = self.is_named_tuple(module.class) || self.hierarchy.mro_is_closed(module.class);
        for &class in self.hierarchy.mro(module.class) {
            let builds = |name: &str| self.links.methods.get(name).is_some_and(|m| m.iter().any(|m| m.0 == class));
            let source = &self.text[class.0..class.1];
            let written = self.attr_writes.iter().any(|write| write.attr == field && write.class == class);
            if written || source.contains("converter") || ["__init__", "__new__", "__post_init__"].into_iter().any(builds) {
                return Some(None);
            }
            positional &= !["kw_only", "KW_ONLY", "init="].into_iter().any(|word| source.contains(word));
        }
        let value = || {
            let mut call = self.root.descendant_for_byte_range(module.byte, module.byte)?;
            while call.kind() != "call" {
                call = call.parent()?;
            }
            let arguments = call.child_by_field_name("arguments")?;
            let at = self.dataclass_fields(module.class).iter().position(|name| name == field).filter(|_| positional);
            find_keyword_arg_node(arguments, field, self.text.as_bytes())
                .and_then(|keyword| keyword.child_by_field_name("value"))
                .or_else(|| find_positional_arg_node(arguments, at?))
                .filter(|value| self.is_settled(*value))
        };
        let is_call = !module.ctor_args.iter().any(|arg| matches!(arg, CallArgument::Positional { value } if value == "*"));
        let known = is_call && !module.ctor_args.is_empty() && self.links.scope_index.lookup(module.byte) == Some(owner);
        Some(known.then(value).flatten().filter(|value| !matches!(value.kind(), "list_splat" | "dictionary_splat")))
    }

    /// Whether each name in `node` has at most one binding.
    fn is_settled(&self, node: Node) -> bool {
        match node.kind() {
            "identifier" => {
                let name = &self.text[node.byte_range()];
                if is_imported(self.imports.at(node.start_byte()), name) || self.hierarchy.class_named(name).is_some() {
                    return true;
                }
                match nearest_binding(node, name, self) {
                    (_, NameBinding::Unbound) => true,
                    (_, NameBinding::Values(values)) => values.len() <= 1,
                    (owner, NameBinding::Opaque) => {
                        owner.kind() == "function_definition" && sole_typed_parameter(owner, name, self).is_some()
                            || find_callee_scope(name, node.start_byte(), self.links, self.scopes).is_some()
                    }
                }
            }
            "attribute" => node.child_by_field_name("object").is_some_and(|object| self.is_settled(object)),
            "keyword_argument" => node.child_by_field_name("value").is_some_and(|value| self.is_settled(value)),
            "lambda" => false,
            _ => node.named_children(&mut node.walk()).all(|child| self.is_settled(child)),
        }
    }

    /// The `self.<attr>` field of the class enclosing `byte`, else of its
    /// bases. Same lookup as `self_attr_layer_at`.
    fn submodule_at(&self, attr: &str, byte: usize) -> Option<&SubmoduleField> {
        self.hierarchy
            .resolve(self.submodules.fields.get(attr)?, byte, |e| {
                (e.class_start, e.class_end)
            })
    }

    /// Scope of the method that calling `module` runs: `__call__`, or
    /// `forward`, of the class or its nearest base that defines one. None when
    /// a class between them rebinds a field the method reads, since the
    /// method would then see the other binding.
    fn module_callee(&self, module: &Submodule) -> Option<usize> {
        if module.open {
            let family = self.hierarchy.family(module.class);
            let calls = |class: (usize, usize)| {
                self.hierarchy.binds_attr(class, "__call__") || self.links.methods.get("__call__").is_some_and(|m| m.iter().any(|m| m.0 == class))
            };
            return self.open_method(module.class, if family.into_iter().any(calls) { "__call__" } else { "forward" });
        }
        let method = self
            .hierarchy
            .resolve(&self.submodules.callables, module.class.0, |m| {
                (m.class_start, m.class_end)
            })?;
        let defining = (method.class_start, method.class_end);
        (!self.rebinds_before(module.class, defining)).then_some(method.scope)
    }

    /// Scope of the method `name` that `class` gives, when an instance of `class`
    /// or of any subclass runs a method with the same annotations: the shape of
    /// each parameter by position, and of the return.
    fn open_method(&self, class: (usize, usize), name: &str) -> Option<usize> {
        let methods = self.links.methods.get(name)?;
        let runs = self.hierarchy.resolve_each(class, |c| {
            if self.hierarchy.binds_attr(c, name) || self.class_writes(name, c) {
                return Some(None);
            }
            methods.iter().find(|m| m.0 == c).map(|m| Some(m.1))
        })?;
        let same = |a: Option<&Vec<String>>, b: Option<&Vec<String>>| match (a, b) {
            (Some(a), Some(b)) => shapes_canonically_equal(a, b),
            (a, b) => a.is_none() && b.is_none(),
        };
        let same_items = |a: Option<&TupleItems>, b: Option<&TupleItems>| match (a, b) {
            (Some(a), Some(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a.as_ref(), b.as_ref())),
            (a, b) => a.is_none() && b.is_none(),
        };
        let base = *runs.first()?;
        let agrees = |scope: usize| {
            let (own, other) = (&self.scopes[base], &self.scopes[scope]);
            let params = own.all_params.len().max(other.all_params.len());
            let annotated = |at: usize| {
                let of = |idx: usize| self.scopes[idx].all_params.get(at);
                let shape = |idx: usize| of(idx).and_then(|param| self.original_shapes[idx].get(param));
                let items = |idx: usize| of(idx).and_then(|param| self.scopes[idx].tuple_params.get(param));
                same(shape(base), shape(scope)) && same_items(items(base), items(scope))
            };
            matches!(self.scope_function_nodes[scope].map(|node| method_kind(node, self.text)), Some(MethodKind::Instance))
                && other.all_params.first().map(String::as_str) == Some("self")
                && !self.links.redefined[scope]
                && !self.is_transformed(scope)
                && (other.return_shape.is_some() || other.return_items.is_some())
                && (1..params).all(annotated)
                && same(own.return_shape.as_ref(), other.return_shape.as_ref())
                && same_items(own.return_items.as_ref(), other.return_items.as_ref())
        };
        runs.into_iter().all(agrees).then_some(base)
    }

    /// Whether a class before `defining` in the MRO of `class` rebinds a field
    /// that `defining` writes.
    fn rebinds_before(&self, class: (usize, usize), defining: (usize, usize)) -> bool {
        let rebinds = |class: (usize, usize)| {
            self.submodules
                .fields
                .keys()
                .chain(self.self_attr_layers.keys())
                .chain(self.aliases.keys())
                .any(|attr| self.class_writes(attr, class) && self.class_writes(attr, defining))
        };
        let mro = self.hierarchy.mro(class);
        mro.iter().take_while(|&&class| class != defining).any(|&c| rebinds(c))
    }

    /// Scope of the instance method that `module.<name>(...)` runs, with the
    /// guards of `module_callee` and `method_callee`.
    fn module_method(&self, module: &Submodule, name: &str) -> Option<usize> {
        if module.open {
            return self.open_method(module.class, name);
        }
        let methods = self.links.methods.get(name)?;
        let callee = self.hierarchy.resolve_method(module.class, false, |c| {
            if self.hierarchy.binds_attr(c, name) || self.class_writes(name, c) {
                return Some(None);
            }
            methods.iter().find(|m| m.0 == c).map(|m| Some(m.1))
        })?;
        let instance = matches!(method_kind(self.scope_function_nodes[callee]?, self.text), MethodKind::Instance)
            && self.scopes[callee].all_params.first().map(String::as_str) == Some("self");
        let defining = self.links.class_of[callee]?;
        (instance
            && !self.links.redefined[callee]
            && !self.rebinds_before(module.class, defining)
            && !self.is_transformed(callee))
        .then_some(callee)
    }

    /// The method that `receiver.<name>(...)` runs, when `receiver` is the
    /// `self` or `cls` of the enclosing method, or a `super()` call. `None`
    /// when no method of the file is sure to run.
    fn method_callee(
        &self,
        receiver: Node,
        is_super: bool,
        name: &str,
        call_byte: usize,
    ) -> Option<usize> {
        let word = if is_super { "super" } else { &self.text[receiver.byte_range()] };
        if !matches!(word, "self" | "cls" | "super") {
            return None;
        }
        let links = self.links;
        let mut method = links.scope_index.lookup(call_byte)?;
        while links.class_of[method].is_none() {
            if self.scopes[method].all_params.iter().any(|p| p == word) {
                return None;
            }
            method = links.parent[method]?;
        }
        let class = links.class_of[method]?;
        let first = self.scopes[method].all_params.first()?.as_str();
        let kind = method_kind(self.scope_function_nodes[method]?, self.text);
        let on_class = match (word, first, kind) {
            ("self" | "super", "self", MethodKind::Instance) => false,
            ("cls" | "super", "cls", MethodKind::Class) => true,
            _ => return None,
        };
        if is_super {
            let args = receiver.child_by_field_name("arguments")?;
            let mut cursor = args.walk();
            let explicit: Vec<&str> = args
                .named_children(&mut cursor)
                .filter(|arg| arg.kind() != "comment")
                .map(|arg| &self.text[arg.byte_range()])
                .collect();
            match explicit[..] {
                [] => {}
                [of, instance] if instance == first && self.hierarchy.class_named(of) == Some(class) => {}
                _ => return None,
            }
        }

        let methods = links.methods.get(name);
        let callee = self.hierarchy.resolve_method(class, is_super, |c| {
            if self.hierarchy.binds_attr(c, name) || self.class_writes(name, c) {
                return Some(None);
            }
            methods?.iter().find(|m| m.0 == c).map(|m| Some(m.1))
        })?;
        let scope = &self.scopes[callee];
        if links.redefined[callee]
            || (scope.start_byte <= call_byte && call_byte < scope.end_byte)
            || !self.receiver_holds(receiver, word)
            || (is_super && !self.receiver_holds(receiver, first))
        {
            return None;
        }
        let receiver_param = matches!(scope.all_params.first().map(String::as_str), Some("self" | "cls"));
        let kind = method_kind(self.scope_function_nodes[callee]?, self.text);
        match kind {
            MethodKind::Instance if !on_class && receiver_param => Some(callee),
            MethodKind::Class if receiver_param => Some(callee),
            MethodKind::Static if !receiver_param => Some(callee),
            _ => None,
        }
    }

    /// The method that `self(...)` runs: `__call__`, else `forward`, of the
    /// class of the method (as `module_callee`), with the guards of
    /// `method_callee`. A `__call__` of a subclass runs before `forward`.
    fn self_call_callee(&self, receiver: Node, call_byte: usize) -> Option<usize> {
        let at = |m: &ClassMethod| (m.class_start, m.class_end);
        let method = self.hierarchy.resolve(&self.submodules.callables, call_byte, at)?;
        let name = self.scopes[method.scope].function_name.as_deref()?;
        let callee = self.method_callee(receiver, false, name, call_byte)?;
        let class = self.links.class_of[callee]?;
        let family = self.hierarchy.family(class);
        let other_call = self.submodules.callables.iter().any(|m| {
            m.scope != callee
                && self.scopes[m.scope].function_name.as_deref() == Some("__call__")
                && family.contains(&at(m))
        });
        (callee == method.scope && !other_call).then_some(callee)
    }

    /// The value of the write of `self.<attr>` that the instance whose method
    /// runs now keeps, when its `__init__` writes the field more than once:
    /// `self.f = A()`, then `if <condition>: self.f = B()`. Each name of the
    /// condition is a parameter that the constructor call gives an integer.
    /// The result holds for this call only (`default_read`).
    fn instance_field_value(&self, attr: &str, byte: usize) -> Option<Node<'a>> {
        let instance = self.instances.last()?;
        let rewritten = self.rewritten_fields.get_or_init(|| {
            let mut seen = HashSet::new();
            let mut twice = HashSet::new();
            for write in self.attr_writes {
                if !seen.insert((write.attr.as_str(), write.class)) {
                    twice.insert(write.attr.clone());
                }
            }
            twice
        });
        if !rewritten.contains(attr) {
            return None;
        }
        let class = self.hierarchy.class_at(byte);
        let writes: Vec<Node<'a>> = self
            .attr_writes
            .iter()
            .filter(|write| write.attr == attr && write.class == class)
            .map(|write| write.value)
            .collect::<Option<_>>()?;
        if writes.len() < 2 || !self.hierarchy.mro(instance.class).contains(&class) {
            return None;
        }
        let family = self.hierarchy.family(class);
        if self.attr_writes.iter().any(|w| w.attr == attr && w.class != class && family.contains(&w.class)) {
            return None;
        }
        let init = self.hierarchy.resolve(&self.submodules.inits, instance.class.0, |m| (m.class_start, m.class_end))?;
        if (init.class_start, init.class_end) != class || self.scopes[init.scope].all_params.first()? != "self" {
            return None;
        }
        let body = self.scope_function_nodes[init.scope]?.child_by_field_name("body")?;
        // A `return` can leave before a later write.
        if self.text.get(body.byte_range())?.contains("return") {
            return None;
        }
        let text = |node: Node| self.text.get(node.byte_range());
        let statements = |block: Node<'a>| -> Vec<Node<'a>> {
            let mut cursor = block.walk();
            block.named_children(&mut cursor).filter(|n| n.kind() != "comment").collect()
        };
        // `self.<attr> = value` as one statement.
        let write_of = |statement: Node<'a>| -> Option<Node<'a>> {
            let assignment = statement.named_child(0).filter(|_| statement.kind() == "expression_statement")?;
            let left = assignment.child_by_field_name("left").filter(|_| assignment.kind() == "assignment")?;
            let plain = left.kind() == "attribute"
                && left.child_by_field_name("object").and_then(text) == Some("self")
                && left.child_by_field_name("attribute").and_then(text) == Some(attr);
            plain.then(|| assignment.child_by_field_name("right")).flatten()
        };
        let names = self.callee_names(instance);
        let (mut kept, mut seen) = (None, 0);
        for statement in statements(body) {
            let inside = writes.iter().filter(|value| statement.byte_range().contains(&value.start_byte())).count();
            if inside == 0 {
                continue;
            }
            seen += inside;
            match statement.kind() {
                "expression_statement" => kept = Some(write_of(statement)?),
                "if_statement" if inside == 1 && statement.child_by_field_name("alternative").is_none() => {
                    let value = statements(statement.child_by_field_name("consequence")?).into_iter().find_map(write_of)?;
                    let params = &self.scopes[init.scope].all_params;
                    if self.fold_condition(statement.child_by_field_name("condition")?, &names, params, body)? != 0 {
                        kept = Some(value);
                    }
                }
                _ => return None,
            }
        }
        if seen != writes.len() {
            return None;
        }
        self.default_read.set(true);
        kept
    }

    /// The integer value of a condition of `__init__` (1 for true), with the
    /// values of the constructor call for its names. `None` for any other
    /// expression, and for a name that is no parameter or that the body binds.
    fn fold_condition(
        &self,
        node: Node,
        names: &dyn Fn(&str) -> Option<Option<String>>,
        params: &[String],
        body: Node,
    ) -> Option<i64> {
        let text = |node: Node| self.text.get(node.byte_range());
        let fold = |node: Node| self.fold_condition(node, names, params, body);
        let children: Vec<Node> = (0..node.child_count()).filter_map(|i| node.child(i as u32)).collect();
        match node.kind() {
            "integer" => text(node)?.parse().ok(),
            "true" => Some(1),
            "false" => Some(0),
            "identifier" => {
                let name = text(node)?;
                let (mut values, mut bound) = (Vec::new(), false);
                if !params.iter().any(|param| param == name)
                    || !collect_name_values(body, name, self.text, &mut values, &mut bound)
                    || bound
                {
                    return None;
                }
                names(name)??.parse().ok()
            }
            "parenthesized_expression" => fold(node.named_child(0)?),
            "not_operator" => Some((fold(node.child_by_field_name("argument")?)? == 0) as i64),
            "boolean_operator" => {
                let (left, right) = (fold(node.child_by_field_name("left")?)?, fold(node.child_by_field_name("right")?)?);
                match text(node.child_by_field_name("operator")?)? {
                    "and" => Some(if left == 0 { left } else { right }),
                    "or" => Some(if left != 0 { left } else { right }),
                    _ => None,
                }
            }
            "comparison_operator" => {
                let [left, operator, right] = children[..] else {
                    return None;
                };
                let (left, right) = (fold(left)?, fold(right)?);
                let holds = match text(operator)? {
                    "==" => left == right,
                    "!=" => left != right,
                    "<" => left < right,
                    ">" => left > right,
                    "<=" => left <= right,
                    ">=" => left >= right,
                    _ => return None,
                };
                Some(holds as i64)
            }
            _ => None,
        }
    }

    /// Whether no scope from `at` up to the method rebinds `word`, the `self`
    /// or `cls` of the method. `super` must have no binding at all.
    fn receiver_holds(&self, at: Node, word: &str) -> bool {
        if word == "super" {
            return matches!(nearest_binding(at, word, self).1, NameBinding::Unbound);
        }
        let mut up = at.parent();
        while let Some(node) = up {
            match node.kind() {
                "lambda" | "list_comprehension" | "set_comprehension"
                | "dictionary_comprehension" | "generator_expression"
                    if inner_scope_binds(node, word, self.text) =>
                {
                    return false;
                }
                "function_definition" => {
                    let (Some(scope), Some(body)) =
                        (function_scope(node, self), node.child_by_field_name("body"))
                    else {
                        return false;
                    };
                    let (mut values, mut bound) = (Vec::new(), false);
                    if self.links.poisoned[scope].contains(word)
                        || !collect_name_values(body, word, self.text, &mut values, &mut bound)
                        || bound
                    {
                        return false;
                    }
                    if self.links.class_of[scope].is_some() {
                        return true;
                    }
                }
                _ => {}
            }
            up = node.parent();
        }
        false
    }

    /// Whether `class` itself writes `self.<attr>` as a layer, alias, or field.
    fn class_writes(&self, attr: &str, class: (usize, usize)) -> bool {
        let at = |start: usize, end: usize| (start, end) == class;
        self.submodules
            .fields
            .get(attr)
            .is_some_and(|v| v.iter().any(|e| at(e.class_start, e.class_end)))
            || self
                .self_attr_layers
                .get(attr)
                .is_some_and(|v| v.iter().any(|e| at(e.class_start, e.class_end)))
            || self
                .aliases
                .get(attr)
                .is_some_and(|v| v.iter().any(|e| at(e.class_start, e.class_end)))
    }

    /// Looks up a name that means something only inside one instance of
    /// `module`: `None` for any other name, else the value its constructor
    /// call gives it (`Some(None)`: no usable value). A value is an integer or
    /// a plain name.
    ///
    /// The names are the parameters of `__init__` (or, without one, the
    /// dataclass-style fields, in dataclass order) and every attribute the
    /// class writes. Layer dims lose their `self.` prefix at classification,
    /// so `self.features` can appear as `features`. An attribute holds its
    /// value only through `self.<attr> = <parameter>`. An open module can have
    /// another constructor, so no name has a value.
    fn callee_names<'s>(
        &'s self,
        module: &'s Submodule,
    ) -> impl Fn(&str) -> Option<Option<String>> + 's {
        let at = |m: &ClassMethod| (m.class_start, m.class_end);
        let init = self.hierarchy.resolve(&self.submodules.inits, module.class.0, at);
        let params: Vec<String> = match init {
            Some(m) => without_receiver(&self.scopes[m.scope].all_params).to_vec(),
            None => self.dataclass_fields(module.class),
        };
        // Without `__init__` the positional order is the dataclass order,
        // which an undefined base can change.
        let mut positional = init.is_some() || self.hierarchy.mro_is_closed(module.class);
        let mut given: HashMap<String, String> = HashMap::new();
        // A value that the call gives but the file does not prove is no default.
        let mut passed: HashSet<String> = HashSet::new();
        let mut objects: HashMap<String, &str> = HashMap::new();
        let mut position = 0;
        for arg in &module.ctor_args {
            let (name, value) = match arg {
                CallArgument::Positional { value } if value.starts_with('*') => {
                    positional = false;
                    continue;
                }
                CallArgument::Positional { value } => {
                    position += 1;
                    match params.get(position - 1) {
                        Some(name) if positional => (name.as_str(), value),
                        _ => continue,
                    }
                }
                CallArgument::Keyword { name, value } => (name.as_str(), value),
            };
            passed.insert(name.to_string());
            objects.insert(name.to_string(), value);
            let value = normalize_dim(value, self.aliases, self.hierarchy, module.byte);
            if let Some(value) = self.argument_value(&value, module.byte)
                && !value.is_empty()
                && value.chars().all(|c| c.is_alphanumeric() || c == '_')
            {
                given.insert(name.to_string(), value);
            }
        }
        // A parameter that the call leaves out has its default, when that is
        // an integer: `def __init__(self, hidden=32)` or the field `hidden: int = 32`.
        if positional {
            let text = |node: Node| self.text.get(node.byte_range());
            let holder = match init {
                Some(m) => self.scope_function_nodes[m.scope].and_then(|function| function.child_by_field_name("parameters")),
                None => self
                    .root
                    .descendant_for_byte_range(module.class.0, module.class.1.min(self.text.len()))
                    .and_then(|class| class.child_by_field_name("body")),
            };
            let mut class = holder;
            while let Some(node) = class.filter(|node| node.kind() != "class_definition") {
                class = node.parent();
            }
            for node in holder.iter().flat_map(|holder| holder.named_children(&mut holder.walk()).collect::<Vec<_>>()) {
                let node = if node.kind() == "expression_statement" { node.named_child(0).unwrap_or(node) } else { node };
                let name = node.child_by_field_name("name").or_else(|| node.child_by_field_name("left")).and_then(text);
                let value_node = node.child_by_field_name("value").or_else(|| node.child_by_field_name("right"));
                // A module constant that stands before the class: `vocab: int = VOCAB`.
                let value = value_node.and_then(|value| match value.kind() {
                    "identifier" => self.class_body_constant(class?, text(value)?),
                    _ => text(value).map(str::to_string),
                });
                if let (Some(name), Some(value)) = (name, value)
                    && value.parse::<u64>().is_ok()
                    && params.iter().any(|param| param == name)
                    && !passed.contains(name)
                {
                    given.entry(name.to_string()).or_insert(value);
                }
            }
        }
        move |name| {
            if module.open {
                return None;
            }
            if self.submodule_at(name, module.class.0).is_some() {
                let param = resolve_alias_at(self.aliases, self.hierarchy, name, module.class.0);
                return Some(param.and_then(|param| given.get(param).cloned()));
            }
            // `cfg.hidden` of the parameter `cfg`.
            if let Some((object, field)) = name.split_once('.') {
                if !params.iter().any(|p| p == object) {
                    return None;
                }
                let default = || {
                    let function = self.scope_function_nodes[init?.scope]?;
                    let default = layer_dims::parameter(function, object, self.text)?.child_by_field_name("value")?;
                    constructed_module(default, self.text, self.imports.at(default.start_byte()), self.hierarchy)
                };
                let config = match objects.get(object) {
                    Some(value) => argument_module(value, module.byte, self),
                    None if positional => default(),
                    None => None,
                };
                return Some(config.and_then(|config| self.config_integer(&config, field)));
            }
            params.iter().any(|p| p == name).then(|| given.get(name).cloned())
        }
    }

    /// The integer that the constructor call of `config` gives its dataclass
    /// field `field`, also by the default, when the file never writes `field`.
    fn config_integer(&self, config: &Submodule, field: &str) -> Option<String> {
        let written = self.text.contains("setattr")
            || self.text.contains("__dict__")
            || self.writes_object_field(field)
            || self.attr_writes.iter().any(|write| write.attr == field && self.hierarchy.mro(config.class).contains(&write.class));
        let held = (!written && !config.open).then(|| self.callee_names(config)(field))??;
        held.filter(|value| value.parse::<u64>().is_ok())
    }

    /// Dataclass-style fields of `class` and its bases defined in the file,
    /// bases first.
    fn dataclass_fields(&self, class: (usize, usize)) -> Vec<String> {
        let mut fields: Vec<String> = Vec::new();
        for base in self.hierarchy.mro(class).iter().rev() {
            for name in self.hierarchy.fields(*base) {
                if !fields.contains(name) {
                    fields.push(name.clone());
                }
            }
        }
        fields
    }

    /// Insert a shape under a synthetic name and return that name.
    /// Used when an inline expression (e.g. a nested call) produces a shape
    /// but has no variable binding of its own. The helpers in
    /// `known_functions` look up arguments by name in `shapes`, so we need
    /// a name. `byte` is the originating expression's byte position, used to
    /// resolve `self.<attr>` aliases against the enclosing class.
    fn bind_synthetic(&mut self, shape: Vec<String>, scope_idx: usize, byte: usize, text: &str) -> String {
        self.bind_synthetic_value(Some(shape), None, scope_idx, byte, text)
    }

    fn bind_synthetic_value(
        &mut self,
        shape: Option<Vec<String>>,
        tree: Option<Tree>,
        scope_idx: usize,
        byte: usize,
        text: &str,
    ) -> String {
        let name = format!("__synth_{}", self.synthetic_counter);
        self.synthetic_counter += 1;
        self.synthetic_text.insert(name.clone(), text.to_string());
        if let Some(tree) = tree {
            self.bind_tree(scope_idx, &name, tree);
        }
        let Some(shape) = shape else {
            return name;
        };
        let shape = normalize_shape(shape, self.aliases, self.hierarchy, byte);
        self.synthetics
            .entry(scope_idx)
            .or_default()
            .insert(name.clone(), shape);
        name
    }

    /// Bind a user-visible shape and, when `line` is `Some` (a non-annotated
    /// assignment), record it for per-reassignment inlay hints (issue #28).
    /// `byte` is the assignment's byte position, used to resolve
    /// `self.<attr>` aliases against the enclosing class.
    fn record_binding(
        &mut self,
        scope_idx: usize,
        name: &str,
        shape: Vec<String>,
        line: Option<u32>,
        byte: usize,
    ) {
        self.scalar_dims.remove(&(scope_idx, name.to_string()));
        if !self.tuple_carries.is_empty() {
            self.tuple_carries.remove(&(scope_idx, name.to_string()));
        }
        if !self.tuple_items.is_empty() {
            self.tuple_items.remove(&(scope_idx, name.to_string()));
        }
        if !self.trees.is_empty() {
            self.trees.remove(&(scope_idx, name.to_string()));
        }
        let shape = normalize_shape(shape, self.aliases, self.hierarchy, byte);
        if shape.len() > MAX_RANK
            || shape.iter().any(|dim| has_internal_name(dim) || dim.contains(UNPROVEN_DIM))
        {
            self.evict_binding(scope_idx, name);
            return;
        }
        if let Some(line) = line {
            self.assignment_shapes.push(AssignmentShape {
                line,
                name: name.to_string(),
                shape: shape.clone(),
            });
        }
        self.scopes[scope_idx].shapes.insert(name.to_string(), shape);
    }

    /// Drop a stale binding when a reassignment's RHS can't be shaped.
    /// Keeping the old shape would make every downstream use reason from
    /// stale data and report confident false diagnostics (issue #46).
    /// The integer that a call which runs now gives the parameter `name`.
    fn given_integer(&self, scope_idx: usize, name: &str) -> Option<&String> {
        self.param_values.get(&(scope_idx, name.to_string())).filter(|value| value.parse::<i64>().is_ok())
    }

    /// The argument for the parameter `name` of the function `owner`, which a
    /// call runs now.
    fn given_argument(&self, owner: Node, name: &str) -> Option<Node<'a>> {
        if self.param_args.is_empty() || owner.kind() != "function_definition" {
            return None;
        }
        let &(start, end) = self.param_args.get(&(function_scope(owner, self)?, name.to_string()))?;
        self.root.descendant_for_byte_range(start, end)
    }

    /// Whether an annotation of the file uses `name` as a dim.
    fn is_annotation_symbol(&self, name: &str) -> bool {
        self.annotation_symbols
            .get_or_init(|| {
                let declared = self.original_shapes.iter().flat_map(|s| s.values().flatten());
                let returned = self.scopes.iter().flat_map(|s| s.declared_dims());
                declared
                    .chain(returned)
                    .flat_map(|dim| dim_symbols(dim))
                    .map(str::to_string)
                    .collect()
            })
            .contains(name)
    }

    /// Whether a size argument of the `reshape` at `args` is a name that an
    /// annotation uses as a dim, with no proven dim of its own. The variable
    /// is not the dim (jaxtyping does not bind `n: int` to `"n 4"`), so the
    /// `-1` of the call must not cancel one against the other: the shape comes
    /// from `reshape_by_names`.
    fn infers_from_dim_name(&self, known: &KnownFunction, args: Node, values: &[CallArgument], scope_idx: usize) -> bool {
        if !matches!(known, KnownFunction::Reshape) {
            return false;
        }
        let texts = values.iter().map(|arg| match arg {
            CallArgument::Positional { value } | CallArgument::Keyword { value, .. } => value.as_str(),
        });
        let source = self.text.get(args.byte_range()).unwrap_or("");
        // A size that is one name can stand for a tuple: read its value too.
        let inner = source.strip_prefix('(').and_then(|rest| rest.strip_suffix(')')).unwrap_or(source);
        let named = !inner.contains(['(', '[']);
        // A field (`self.heads`) is a size of the class, not a variable.
        fn variables(text: &str) -> impl Iterator<Item = &str> + '_ {
            let is_word = |c: char| c.is_alphanumeric() || c == '_';
            text.char_indices()
                .filter(move |&(at, c)| is_word(c) && !text[..at].ends_with(|before: char| is_word(before) || before == '.'))
                .map(move |(at, _)| &text[at..at + text[at..].find(|c: char| !is_word(c)).unwrap_or(text.len() - at)])
        }
        std::iter::once(source).chain(texts.filter(|_| named)).any(|text| {
            text.contains("-1")
                && variables(text).any(|name| {
                    let key = (scope_idx, name.to_string());
                    self.is_annotation_symbol(name) && !self.scalar_dims.contains_key(&key) && !self.call_defaults.contains_key(&key)
                })
        })
    }

    /// The value of the one plain write `self.<field> = value` of the class
    /// around `byte`. `None` for a field with two writes or a write of
    /// another form.
    fn self_field_value(&self, field: &str, byte: usize) -> Option<Node<'a>> {
        let class = self.hierarchy.class_at(byte);
        if class == (0, usize::MAX) {
            return None;
        }
        let mut writes = self.attr_writes.iter().filter(|write| write.attr == field && write.class == class);
        let only = writes.next()?;
        writes.next().is_none().then_some(only.value).flatten()
    }

    /// The value of the one `self.register_buffer("<field>", value)` of the
    /// class around `byte`.
    fn registered_buffer(&self, field: &str, byte: usize) -> Option<Node<'a>> {
        let class = self.hierarchy.class_at(byte);
        let body = self.text.get(class.0..class.1.min(self.text.len()))?;
        let found: Vec<usize> = ['"', '\'']
            .iter()
            .flat_map(|quote| {
                let call = format!("self.register_buffer({quote}{field}{quote}");
                body.match_indices(&call).map(|(at, _)| at).collect::<Vec<_>>()
            })
            .collect();
        let [at] = found[..] else {
            return None;
        };
        if class == (0, usize::MAX) || self.attr_writes.iter().any(|write| write.attr == field && write.class == class) {
            return None;
        }
        let mut node = self.root.descendant_for_byte_range(class.0 + at, class.0 + at)?;
        while node.kind() != "call" {
            node = node.parent()?;
        }
        find_positional_arg_node(node.child_by_field_name("arguments")?, 1)
    }

    /// Whether the class around `byte` declares `<field>: int`, `float`, or
    /// `bool` in its body.
    fn is_scalar_field(&self, field: &str, byte: usize) -> bool {
        let class = self.hierarchy.class_at(byte);
        let Some(body) = self
            .root
            .descendant_for_byte_range(class.0, class.1.min(self.text.len()))
            .filter(|_| class != (0, usize::MAX))
            .and_then(|node| node.child_by_field_name("body"))
        else {
            return false;
        };
        let text = |node: Node| self.text.get(node.byte_range());
        body.named_children(&mut body.walk()).any(|statement| {
            statement.named_child(0).filter(|node| node.kind() == "assignment").is_some_and(|assignment| {
                assignment.child_by_field_name("left").and_then(text) == Some(field)
                    && matches!(assignment.child_by_field_name("type").and_then(text), Some("int" | "float" | "bool"))
            })
        })
    }

    fn evict_binding(&mut self, scope_idx: usize, name: &str) {
        self.scalar_dims.remove(&(scope_idx, name.to_string()));
        if !self.tuple_carries.is_empty() {
            self.tuple_carries.remove(&(scope_idx, name.to_string()));
        }
        if !self.tuple_items.is_empty() {
            self.tuple_items.remove(&(scope_idx, name.to_string()));
        }
        if !self.trees.is_empty() {
            self.trees.remove(&(scope_idx, name.to_string()));
        }
        self.scopes[scope_idx].shapes.remove(name);
    }

    /// Whether `byte` is in a class body with no function between it and the
    /// class, given the function scope the byte is in.
    fn in_class_body(&self, byte: usize, scope: Option<usize>) -> bool {
        let Some(class) = self.classes.lookup(byte) else {
            return false;
        };
        match scope {
            Some(0) => true,
            Some(function) => self.class_starts[class] > self.scopes[function].start_byte,
            None => false,
        }
    }

    /// Fold the shape a module-level assignment of `name` just left into the
    /// record `module_global_shape` reads.
    fn note_module_write(&mut self, name: &str) {
        let now = self.scopes[0]
            .shapes
            .get(name)
            .filter(|_| !self.tuple_carries.contains_key(&(0, name.to_string())))
            .cloned();
        let entry = self
            .module_writes
            .entry(name.to_string())
            .or_insert_with(|| ModuleWrites {
                count: 0,
                shape: now.clone(),
            });
        entry.count += 1;
        if entry.shape != now {
            entry.shape = None;
        }
    }

    /// The shape a function (scope `scope_idx`) sees for `name` when it reads
    /// a module global. Python reads the value at call time, so this holds
    /// only when no write can differ from the others: every module-level
    /// write is a plain assignment that stands before the top-level statement
    /// holding the function, all of them left the same shape, and the name
    /// still has it in scope 0. No function around the reader may bind the
    /// name, and no `global` statement or class body may write it.
    fn module_global(&self, name: &str, scope_idx: usize) -> Option<&Vec<String>> {
        let writes = self.module_writes.get(name)?;
        let shape = writes.shape.as_ref()?;
        if scope_idx == 0 || self.scopes[0].shapes.get(name) != Some(shape) {
            return None;
        }
        let function = self.scope_function_nodes.get(scope_idx).copied().flatten()?;
        let before = *self
            .global_scopes
            .borrow_mut()
            .entry((scope_idx, name.to_string()))
            .or_insert_with(|| self.global_unbound_before(function, scope_idx, name));
        let before = before?;
        let ends = self
            .module_values
            .borrow_mut()
            .entry(name.to_string())
            .or_insert_with(|| self.module_value_ends(function, name))
            .clone()?;
        (ends.len() == writes.count && ends.iter().all(|&end| end <= before)).then_some(shape)
    }

    /// Start of the top-level statement around `function` when no function
    /// around the reader binds `name`.
    fn global_unbound_before(&self, function: Node, scope_idx: usize, name: &str) -> Option<usize> {
        let mut owner = function;
        let mut idx = scope_idx;
        let mut top = function;
        loop {
            if !matches!(name_binding(owner, idx, name, self), NameBinding::Unbound) {
                return None;
            }
            loop {
                let parent = owner.parent()?;
                if parent.kind() == "module" {
                    return Some(top.start_byte());
                }
                top = parent;
                owner = parent;
                if owner.kind() == "function_definition" {
                    idx = function_scope(owner, self)?;
                    break;
                }
            }
        }
    }

    /// End byte of every module-level assignment of `name`, when they are all
    /// plain assignments and no class body binds the name.
    fn module_value_ends(&self, function: Node, name: &str) -> Option<Vec<usize>> {
        let mut root = function;
        while let Some(parent) = root.parent() {
            root = parent;
        }
        let NameBinding::Values(values) = name_binding(root, 0, name, self) else {
            return None;
        };
        (!self.class_body_binds(root, name)).then(|| values.iter().map(|v| v.end_byte()).collect())
    }

    fn class_body_binds(&self, root: Node, name: &str) -> bool {
        self.class_body_names
            .get_or_init(|| {
                let mut names = HashSet::new();
                collect_class_body_names(root, self.text, &mut names);
                names
            })
            .contains(name)
    }

    /// The element shape of the tuple carry `name`. `resolve_shape` gives no
    /// shape for it, because a tuple is no array.
    fn carry_element(&self, name: &str, scope_idx: usize) -> Option<Vec<String>> {
        let key = (scope_idx, name.to_string());
        if let Some(items) = self.tuple_items.get(&key) {
            return shared_item(items).cloned();
        }
        self.tuple_carries.contains_key(&key).then(|| self.scopes[scope_idx].shapes.get(name).cloned())?
    }

    /// The items of the tuple that `name` holds, when their number is known.
    fn tuple_of(&self, name: &str, scope_idx: usize) -> Option<TupleItems> {
        let key = (scope_idx, name.to_string());
        if let Some(items) = self.tuple_items.get(&key) {
            return Some(items.clone());
        }
        let len = *self.tuple_carries.get(&key).filter(|len| **len > 0)?;
        Some(vec![self.scopes[scope_idx].shapes.get(name).cloned(); len])
    }

    /// Bind `name` to a tuple. It shows no hint, because it is no array.
    fn bind_tuple(&mut self, scope_idx: usize, name: &str, items: TupleItems, byte: usize) {
        if let Some(shape) = shared_item(&items).cloned() {
            self.record_binding(scope_idx, name, shape, None, byte);
            if self.scopes[scope_idx].shapes.contains_key(name) {
                self.tuple_carries.insert((scope_idx, name.to_string()), items.len());
            }
            return;
        }
        self.evict_binding(scope_idx, name);
        let usable = |dim: &String| !has_internal_name(dim) && !dim.contains(UNPROVEN_DIM);
        let items: TupleItems = items
            .into_iter()
            .map(|item| item.map(|shape| normalize_shape(shape, self.aliases, self.hierarchy, byte)))
            .map(|item| item.filter(|shape| shape.len() <= MAX_RANK && shape.iter().all(usable)))
            .collect();
        if items.iter().any(Option::is_some) {
            self.tuple_items.insert((scope_idx, name.to_string()), items);
        }
    }

    /// Look up a shape by name in the given scope, checking both real
    /// user-visible shapes and the synthetic side-channel.
    fn resolve_shape(&self, name: &str, scope_idx: usize) -> Option<Vec<String>> {
        self.scope_shapes(scope_idx).shape(name).cloned()
    }

    /// Zero-copy `ShapeLookup` over a scope's shapes plus its synthetic
    /// bindings, for passing to the apply helpers.
    fn scope_shapes(&self, scope_idx: usize) -> ScopeShapes<'_> {
        let mut outer = Vec::new();
        let mut cur = scope_idx;
        while self.call_time.contains(&cur)
            && let Some(parent) = self.links.parent[cur]
        {
            outer.push(self.scope_level(parent));
            cur = parent;
        }
        ScopeShapes {
            here: self.scope_level(scope_idx),
            outer,
            globals: (self, scope_idx),
        }
    }

    /// The `vmap` that the bare name `name` means at `at`: the scope that owns
    /// the name binds it to that one call and to nothing else.
    fn vmap_target(&self, name: &str, at: Node) -> Option<VmapInfo> {
        let recorded = self.vmap_targets.get(name)?;
        let (_, NameBinding::Values(values)) = nearest_binding(at, name, self) else {
            return None;
        };
        let [value] = values.as_slice() else {
            return None;
        };
        recorded.iter().find(|info| info.site == value.start_byte()).cloned()
    }

    fn scope_level(&self, scope_idx: usize) -> ScopeLevel<'_> {
        ScopeLevel {
            scope: scope_idx,
            shapes: &self.scopes[scope_idx].shapes,
            synthetics: self.synthetics.get(&scope_idx),
            locals: &self.links.locals[scope_idx],
            poisoned: &self.links.poisoned[scope_idx],
        }
    }

    /// Whether a call made in `call_scope` runs a closure of `parent` at a
    /// moment when `parent`'s live shapes are what the closure sees: the call
    /// is in `parent` itself, or in a closure being evaluated at its own call
    /// that sits (transitively) inside `parent`.
    fn call_sees_live(&self, call_scope: usize, parent: usize) -> bool {
        let mut cur = call_scope;
        while cur != parent {
            match self.links.parent[cur] {
                Some(up) if self.call_time.contains(&cur) => cur = up,
                _ => return false,
            }
        }
        true
    }
}

/// The shape that all items share.
fn shared_item(items: &[Option<Vec<String>>]) -> Option<&Vec<String>> {
    let first = items.first()?.as_ref()?;
    items.iter().all(|item| item.as_ref() == Some(first)).then_some(first)
}

/// Recursively compute the shape of an expression node.
///
/// Returns `Some(shape)` if the shape could be determined, `None` if not
/// (silently skipped — unrecognised function, missing variable shape, etc.).
/// On error (dimension mismatch etc.) records a `ShapeError` and returns `None`.
fn shape_of_expression(node: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    if ctx.expression_depth >= MAX_EXPRESSION_DEPTH || ctx.steps_left == 0 {
        return None;
    }
    ctx.steps_left -= 1;
    ctx.expression_depth += 1;
    let shape = shape_of_expression_kind(node, ctx);
    ctx.expression_depth -= 1;
    shape
}

fn shape_of_expression_kind(node: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let shape = match node.kind() {
        "call" => shape_of_call(node, ctx).or_else(|| shape_of_named_module_call(node, ctx)),
        "identifier" => shape_of_identifier(node, ctx),
        "attribute" => shape_of_attribute(node, ctx),
        "unary_operator" => shape_of_unary(node, ctx),
        "parenthesized_expression" => {
            // Transparent — recurse into the inner expression.
            let inner = node.named_child(0)?;
            shape_of_expression(inner, ctx)
        }
        "subscript" => shape_of_subscript(node, ctx),
        "binary_operator" => shape_of_binary_operator(node, ctx),
        "comparison_operator" => shape_of_comparison(node, ctx),
        // `a if c else b`: one of the two may not run, so its errors prove nothing.
        "conditional_expression" => {
            let errors = ctx.errors.len();
            let value = shape_of_expression(node.named_child(0)?, ctx);
            let other = value.as_ref().and_then(|_| shape_of_expression(node.named_child(2)?, ctx));
            ctx.errors.truncate(errors);
            value.filter(|value| other.as_ref() == Some(value))
        }
        _ => None,
    };
    let no_size = |dim: &String| dim.contains(UNPROVEN_DIM) || dim.parse::<i64>().is_ok_and(|size| size < 0);
    shape
        .and_then(bounded_shape)
        .map(|shape| shape.into_iter().map(fold_literal_marks).collect::<Vec<_>>())
        .filter(|shape| !shape.iter().any(no_size))
}

/// A bare tuple literal (e.g. `(mean0, var0)`, whether inline in a call's
/// argument list or the RHS of a plain single-name assignment like
/// `init = (mean0, var0)`). Representable as a single `Vec<String>` shape
/// only when every element resolves to the *same* shape — the common case
/// for a homogeneous `scan` carry (e.g. per-feature EMA `(mean, var)`
/// stats, or an LSTM `(h, c)` pair with equal hidden sizes). Mirrors the
/// existing approximation for RNN `(h, c)` state in `tuple_rhs_shapes`'s
/// `Rnn`/`RnnCell` arms, where every nested name shares one shape.
/// Heterogeneous tuples aren't representable this way and stay `Ok(None)`.
fn shape_of_tuple(node: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let scope_idx = ctx.links.scope_index.lookup(node.start_byte())?;
    let mut elems = Vec::with_capacity(node.named_child_count());
    for i in 0..node.named_child_count() {
        let child = node.named_child(i as u32)?;
        elems.push(carry_shape(child, scope_idx, ctx)?);
    }
    let (first, rest) = elems.split_first()?;
    if rest.iter().all(|s| s == first) {
        Some(first.clone())
    } else {
        None
    }
}

/// The shared element shape of a tuple carry (a tuple literal, or a name bound
/// to one), else the shape of `node` as an array.
fn carry_shape(node: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    match node.kind() {
        "parenthesized_expression" => carry_shape(node.named_child(0)?, scope_idx, ctx),
        "tuple" => shape_of_tuple(node, ctx),
        "identifier" if is_tuple_value(node, scope_idx, ctx) => {
            ctx.carry_element(node.utf8_text(ctx.text.as_bytes()).ok()?, scope_idx)
        }
        _ => shape_of_expression(node, ctx),
    }
}

/// Look up a bare identifier in the current scope's shapes.
/// Checks the user-visible scope.shapes first, then falls back to the
/// synthetic side-channel (for inline expression bindings).
fn shape_of_identifier(node: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let name = node.utf8_text(ctx.text.as_bytes()).ok()?;
    let scope_idx = ctx.links.scope_index.lookup(node.start_byte())?;
    ctx.resolve_shape(name, scope_idx)
}

/// Whether a function, a lambda, or a comprehension around `at` binds `name`
/// itself: as a parameter or by an assignment, a loop, a `def`. An import of
/// the name inside the function binds the same module.
fn shadowed_locally(at: Node, name: &str, ctx: &ShapeCtx) -> bool {
    let mut up = at.parent();
    while let Some(owner) = up {
        up = owner.parent();
        match owner.kind() {
            "function_definition" => {
                let Some(idx) = function_scope(owner, ctx) else {
                    return true;
                };
                if ctx.scopes[idx].all_params.iter().any(|param| param == name)
                    || owner
                        .child_by_field_name("body")
                        .is_some_and(|body| modules::binders(body, ctx.text, false).contains_key(name))
                {
                    return true;
                }
            }
            "lambda" | "list_comprehension" | "set_comprehension" | "dictionary_comprehension"
            | "generator_expression"
                if inner_scope_binds(owner, name, ctx.text) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn function_scope(function: Node, ctx: &ShapeCtx) -> Option<usize> {
    let is_scope = |idx: &usize| ctx.scope_function_nodes[*idx].is_some_and(|f| f.id() == function.id());
    // The scope at the start of the body is the scope of the function.
    let by_byte = function
        .child_by_field_name("body")
        .and_then(|body| ctx.links.scope_index.lookup(body.start_byte()))
        .filter(is_scope);
    by_byte.or_else(|| (0..ctx.scope_function_nodes.len()).find(is_scope))
}

/// Whether a lambda or a comprehension binds `name` itself: as a parameter,
/// or as the target of one of its `for` clauses.
fn inner_scope_binds(node: Node, name: &str, text: &str) -> bool {
    let mut cursor = node.walk();
    node.named_children(&mut cursor).any(|child| match child.kind() {
        "lambda_parameters" => mentions_name(child, text, &|other| other == name),
        "for_in_clause" => child
            .child_by_field_name("left")
            .is_some_and(|left| mentions_name(left, text, &|other| other == name)),
        _ => false,
    })
}

/// Whether a lambda or a comprehension of the statement around `at` binds `name`.
fn bound_in_expression(at: Node, name: &str, text: &str) -> bool {
    let mut up = at.parent();
    while let Some(owner) = up {
        up = owner.parent();
        match owner.kind() {
            "function_definition" | "class_definition" | "module" => return false,
            "lambda" | "list_comprehension" | "set_comprehension" | "dictionary_comprehension"
            | "generator_expression"
                if inner_scope_binds(owner, name, text) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Names bound directly in a class body, for every class that is not inside
/// a function (the others do not write scope 0).
fn collect_class_body_names(node: Node, text: &str, out: &mut HashSet<String>) {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        match child.kind() {
            "function_definition" => {}
            "class_definition" => {
                if let Some(body) = child.child_by_field_name("body") {
                    let mut bindings = Bindings::default();
                    collect_bindings(body, text, &mut bindings);
                    out.extend(bindings.bound);
                    out.extend(bindings.functions);
                    collect_class_body_names(body, text, out);
                }
            }
            _ => collect_class_body_names(child, text, out),
        }
    }
}

/// A standalone `attribute` node (not the `function` field of a call).
///
/// Handles `self.<field>` (issue #31): class fields carrying jaxtyping
/// annotations are extracted into the module scope (scope 0) by
/// `extract_jaxtyping_shapes`, so we resolve `self.<field>` to that shape.
///
/// Other attribute chains like `x.reshape(3,4).sum(axis=1)` are handled in
/// `shape_of_call`, where the parse produces a `call` whose `function` is the
/// attribute. `obj.field` has a shape when `obj` holds an object of a class of
/// this file (`object_field_shape`). Any other attribute has no shape rule,
/// except the `x.T` / `x.mT` torch tensor properties (see below).
fn shape_of_attribute(node: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let obj = node.child_by_field_name("object")?;
    let field = node
        .child_by_field_name("attribute")?
        .utf8_text(ctx.text.as_bytes())
        .ok()?;

    if obj.kind() == "identifier" && obj.utf8_text(ctx.text.as_bytes()).ok()? == "self" {
        if ctx.module_writes.contains_key(field) {
            return None;
        }
        return ctx.field_shape(field, node.start_byte()).or_else(|| self_tensor_shape(field, node.start_byte(), ctx));
    }

    if let Some(shape) = ctx.tree_leaf(node) {
        return Some(shape);
    }
    if matches!(obj.kind(), "identifier" | "attribute" | "call")
        && let Some(shape) = object_field_shape(obj, field, ctx)
    {
        return Some(shape);
    }

    // `x.T` (torch): reverses every dim (deprecated for rank > 2 but still
    // defined that way). `x.mT`: swaps only the last two dims, requires
    // rank >= 2.
    if field == "T" {
        let mut shape = shape_of_expression(obj, ctx)?;
        // The axes of a variadic dim are reversed too.
        if shape.is_empty() || shape.iter().any(|dim| is_variadic_dim(dim)) {
            return None;
        }
        shape.reverse();
        return Some(shape);
    }
    // torch: `x.sort(dim=1).values` and `.indices` of a pair.
    if matches!(field, "values" | "indices") && obj.kind() == "call" && is_torch_pair_call(obj, ctx) {
        let scope_idx = ctx.links.scope_index.lookup(obj.start_byte())?;
        let mut items = torch_pair_items(obj, scope_idx, ctx)?;
        return items.get_mut(usize::from(field == "indices"))?.take();
    }
    if field == "mT" {
        let mut shape = shape_of_expression(obj, ctx)?;
        if shape.len() < 2 {
            return None;
        }
        let len = shape.len();
        shape.swap(len - 1, len - 2);
        return Some(shape);
    }

    None
}

/// The shape of `<object>.<field>`, when the name `object` holds an object of a
/// class of this file (`name_module`): the value that the constructor call gives
/// the field, or else the annotation of the field.
///
/// A name in the annotation is a size of this one object. It is free and has
/// `OWNER_MARK` with the object, so it equals no other dim: neither the same
/// field name of another object, nor a variable or a dim of that name.
fn object_field_shape(object: Node, field: &str, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let found = object_field(object, field, ctx)?;
    let shape = found.value.and_then(|value| shape_without_errors(value, ctx));
    found.shape(shape)
}

/// `object_field_shape` for a reader that cannot evaluate an expression.
fn known_field_shape(object: Node, field: &str, ctx: &ShapeCtx) -> Option<Vec<String>> {
    let found = object_field(object, field, ctx)?;
    let shape = match found.value {
        Some(value) if value.kind() == "identifier" => {
            let scope = ctx.links.scope_index.lookup(value.start_byte())?;
            Some(ctx.resolve_shape(ctx.text.get(value.byte_range())?, scope)?)
        }
        Some(_) => return None,
        None => None,
    };
    found.shape(shape)
}

/// What the file says about a field of an object.
struct ObjectField<'t> {
    /// The value that the constructor call gives the field.
    value: Option<Node<'t>>,
    declared: Option<Vec<String>>,
    /// `declared` with the marks of the object.
    marked: Option<Vec<String>>,
}

impl ObjectField<'_> {
    /// The shape of the field, for the shape of `value`.
    fn shape(self, value: Option<Vec<String>>) -> Option<Vec<String>> {
        let Some(shape) = value.filter(|shape| !shape.iter().any(|dim| is_variadic_dim(dim))) else {
            return self.marked;
        };
        let Some(annotation) = self.declared else {
            return Some(shape);
        };
        let axes = aligned_axes(&annotation, &shape)?;
        let conflict = |(dim, at): (&String, &Option<usize>)| {
            at.is_some_and(|at| dim.parse::<usize>().is_ok() && dims_conflict(dim, &shape[at]))
        };
        (!annotation.iter().zip(&axes).any(conflict)).then_some(shape)
    }
}

fn object_field<'t>(object: Node, field: &str, ctx: &ShapeCtx<'t>) -> Option<ObjectField<'t>> {
    let HeldObject { module, owner, made_in, name } = held_object(object, ctx)?;
    let declared = ctx.object_field(&module, field)?;
    let value = ctx.constructor_value(&module, field, made_in)?;
    // A reader takes `n` for the variable `n` of the scope.
    let mark = |word: &str| {
        let variable = || !matches!(nearest_binding(object, word, ctx).1, NameBinding::Unbound);
        let shown = |hidden: bool| if hidden { HIDDEN_NAME } else { "" };
        word.starts_with(char::is_alphabetic)
            .then(|| format!("{FREE_DIM}{word}{OWNER_MARK}{owner}_{name}{}", shown(variable())))
    };
    let of_object = |dim: &String| match dim {
        dim if is_variadic_dim(dim) => "...".to_string(),
        dim if dim.parse::<usize>().is_ok() => dim.clone(),
        dim if is_named_size(dim) => bounded_dim(replace_words(dim, &mark)),
        _ => UNKNOWN_DIM.to_string(),
    };
    let marked = declared.as_ref().map(|dims| dims.iter().map(of_object).collect());
    Some(ObjectField { value, declared, marked })
}

/// An object of a class of this file.
struct HeldObject {
    module: Submodule,
    /// The scope of the name that holds it.
    owner: usize,
    /// The scope where its constructor call is read.
    made_in: usize,
    /// A name for the object in `OWNER_MARK`.
    name: String,
}

/// The object that `node` gives: a name (`name_module`), a call
/// (`constructed_module`, `returned_module`), or a field of an object.
fn held_object(node: Node, ctx: &ShapeCtx) -> Option<HeldObject> {
    let class_is_hidden = |module: &Submodule| {
        let class = ctx.root.descendant_for_byte_range(module.class.0, module.class.1)?.child_by_field_name("name")?;
        Some(shadowed_locally(node, ctx.text.get(class.byte_range())?, ctx))
    };
    let held = match node.kind() {
        "identifier" => {
            let name = ctx.text.get(node.byte_range())?;
            let given = ctx.param_modules.keys().any(|(_, param)| param == name);
            if !given && !module_holders(ctx).contains(name) || is_imported(ctx.imports.at(node.start_byte()), name) {
                return None;
            }
            let module = name_module(node, name, ctx)?;
            let owner = match nearest_binding(node, name, ctx).0 {
                function if function.kind() == "function_definition" => function_scope(function, ctx)?,
                _ => 0,
            };
            // The argument of a call is made in a scope that runs now.
            let given = given && ctx.param_modules.contains_key(&(owner, name.to_string()));
            let made_in = if given { ctx.links.scope_index.lookup(module.byte)? } else { owner };
            HeldObject { module, owner, made_in, name: name.to_string() }
        }
        "call" => {
            let module = constructed_module(node, ctx.text, ctx.imports.at(node.start_byte()), ctx.hierarchy)
                .or_else(|| returned_module(node, ctx))?;
            let owner = ctx.links.scope_index.lookup(node.start_byte())?;
            HeldObject { module, owner, made_in: owner, name: format!("call{}", node.start_byte()) }
        }
        "attribute" => {
            let object = node.child_by_field_name("object")?;
            let field = ctx.text.get(node.child_by_field_name("attribute")?.byte_range())?;
            let HeldObject { module, owner, made_in, name } = held_object(object, ctx)?;
            let class = module.class;
            let declares = |field: &str| ctx.hierarchy.fields(class).iter().filter(|name| *name == field).count() == 1;
            if module.open || !declares(field) || ctx.links.methods.get(field).is_some_and(|m| m.iter().any(|m| m.0 == class)) {
                return None;
            }
            let annotation = class_field_annotation(ctx.root, class, field, ctx.text)?;
            let imports = ctx.imports.at(class.0);
            let declared = annotated_module(annotation, class.0, imports, ctx.hierarchy).filter(|_| !ctx.writes_object_field(field))?;
            let value = ctx.constructor_value(&module, field, made_in)?;
            let given = value.and_then(|value| held_object(value, ctx));
            let name = format!("{name}__{field}");
            match given {
                Some(given) => HeldObject { module: given.module, owner, made_in: given.made_in, name },
                None => HeldObject { module: declared, owner, made_in, name },
            }
        }
        _ => return None,
    };
    (!class_is_hidden(&held.module)?).then_some(held)
}

/// The items of the tuple that the name `node` holds, when its class is a
/// `NamedTuple` of this file (`object_field_shape`).
fn named_tuple_items(node: Node, ctx: &mut ShapeCtx) -> Option<TupleItems> {
    let name = ctx.text.get(node.byte_range()).filter(|name| module_holders(ctx).contains(*name))?;
    let class = name_module(node, name, ctx).filter(|module| !module.open)?.class;
    if !ctx.is_named_tuple(class) {
        return None;
    }
    let hierarchy = ctx.hierarchy;
    Some(hierarchy.fields(class).iter().map(|field| object_field_shape(node, field, ctx)).collect())
}

/// The shape of `self.<field>` from the one value that its class gives it:
/// `self.table = torch.zeros(10, 16)`, `self.weight = nn.Parameter(...)`, or
/// `self.register_buffer("mask", ...)`.
fn self_tensor_shape(field: &str, byte: usize, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let value = ctx.self_field_value(field, byte).or_else(|| ctx.registered_buffer(field, byte))?;
    // `nn.Parameter(value)` holds the value.
    let callee = |call: Node| ctx.text.get(call.child_by_field_name("function")?.byte_range());
    let value = match value.kind() {
        "call" if callee(value).is_some_and(|name| name.rsplit('.').next() == Some("Parameter")) => {
            find_positional_arg_node(value.child_by_field_name("arguments")?, 0)?
        }
        _ => value,
    };
    shape_without_errors(value, ctx)
}

/// The shape of `value`, the value of a field, which its own statement checks.
/// `None` when `value` reads itself.
fn shape_without_errors(value: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    if ctx.field_reads.contains(&value.start_byte()) {
        return None;
    }
    ctx.field_reads.push(value.start_byte());
    let errors = ctx.errors.len();
    let shape = shape_of_expression(value, ctx);
    ctx.errors.truncate(errors);
    ctx.field_reads.pop();
    shape
}

/// `p[i]` for a tuple `p`: a tuple carry, a call of this file whose one
/// `return` is a tuple literal, or a torch call that gives a (values, indices)
/// pair. `None` when `value` is no such tuple.
fn tuple_element(node: Node, value: Node, ctx: &mut ShapeCtx) -> Option<Option<Vec<String>>> {
    let scope_idx = ctx.links.scope_index.lookup(value.start_byte())?;
    let items = match value.kind() {
        "identifier" => {
            let name = ctx.text.get(value.byte_range())?;
            if let Some(items) = ctx.tuple_items.get(&(scope_idx, name.to_string())) {
                return Some(tuple_index(node, value, items.len(), ctx.text).and_then(|at| items[at].clone()));
            }
            if let Some(items) = named_tuple_items(value, ctx) {
                return Some(tuple_index(node, value, items.len(), ctx.text).and_then(|at| items[at].clone()));
            }
            let element = ctx.carry_element(name, scope_idx)?;
            let len = ctx.tuple_carries.get(&(scope_idx, name.to_string())).copied().unwrap_or(0);
            return Some(tuple_index(node, value, len, ctx.text).map(|_| element));
        }
        "call" if is_torch_pair_call(value, ctx) => match elementwise_max_min(value, scope_idx, ctx) {
            true => return None,
            false => torch_pair_items(value, scope_idx, ctx),
        },
        "call" if let Some((known, resolved)) = known_tuple_function(value, ctx) => {
            known_tuple_items(&known, &resolved, value, scope_idx, ctx)
        }
        "call" => {
            let callee = user_callee(value, ctx).filter(|callee| returns_tuple(callee, ctx))?;
            user_tuple_items(value, &callee, scope_idx, ctx)
        }
        _ => return None,
    };
    Some(items.and_then(|mut items| {
        let at = tuple_index(node, value, items.len(), ctx.text)?;
        items[at].take()
    }))
}

/// Whether `call` is a torch call that gives a (values, indices) pair:
/// `torch.sort(x)`, `x.max(dim=1)`, `x.topk(3)`. The pair rule of
/// `tuple_rhs_shapes` decides whether it is one.
fn is_torch_pair_call(call: Node, ctx: &ShapeCtx) -> bool {
    let Some(func) = call.child_by_field_name("function") else {
        return false;
    };
    let text = |n: Node| ctx.text.get(n.byte_range()).unwrap_or("");
    let pair = |name: &str| matches!(name, "sort" | "max" | "min" | "topk" | "kthvalue" | "median" | "mode");
    let resolved = resolve_call_target(text(func), ctx.imports.at(func.start_byte()));
    if resolved.parts.first().is_some_and(|root| root == "torch") {
        return resolved.parts.len() == 2 && pair(&resolved.parts[1]);
    }
    func.kind() == "attribute"
        && func.child_by_field_name("attribute").is_some_and(|method| pair(text(method)))
        && func
            .child_by_field_name("object")
            .is_some_and(|object| matches!(method_backend(ctx), FileBackend::Torch) || is_torch_value(object, ctx, &mut Vec::new()))
}

/// Whether the torch call `call` is `max(x, y)` of two tensors, which gives one
/// tensor and no pair.
fn elementwise_max_min(call: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> bool {
    let is_max_min = call
        .child_by_field_name("function")
        .and_then(|function| ctx.text.get(function.byte_range()))
        .is_some_and(|name| name.ends_with("max") || name.ends_with("min"));
    // An `int` name has the shape `[]`: it is a `dim`.
    is_max_min && torch_pair_items(call, scope_idx, ctx).is_none() && shape_of_expression(call, ctx).is_some()
}

fn torch_pair_items(call: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<Vec<Option<Vec<String>>>> {
    tuple_rhs_shapes(call, &[TupleTarget::Name(None), TupleTarget::Name(None)], scope_idx, ctx)
}

/// Unary operator: propagate the operand's shape unchanged.
/// Subsumes issue #32: `-x`, `+x`, `~x` all preserve shape.
fn shape_of_unary(node: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    // The unary_operator node has one named child: the operand.
    let operand = node.named_child(0)?;
    shape_of_expression(operand, ctx)
}

/// Subscript / indexing: `x[0]`, `x[i:j]`, `x[:, :d]`, `x[..., None]`.
///
/// Walks the index list against the value's shape, numpy-style:
/// - proven integer → drops that axis (rank −1);
/// - one list of integers, with no other integer or list → that axis has the
///   length of the list;
/// - slice → keeps the axis with the size of `ShapeCtx::slice_size`. A size that
///   is not known is a free dim, so the rank and the other axes stay;
/// - `None` / newaxis → inserts a size-1 axis;
/// - `...` (ellipsis) → expands to the un-indexed middle axes, unchanged;
/// - axes past the last index are kept unchanged (implicit full slices).
///
/// Any other index can be an array or a mask, so the shape is unknown. So is a
/// negative step on a torch tensor, which torch refuses.
fn shape_of_subscript(node: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    if let Some(shape) = ctx.tree_leaf(node) {
        return Some(shape);
    }
    let value_node = node.child_by_field_name("value")?;
    if let Some((open, mut sizes)) = grid_sizes(node, value_node, ctx) {
        return match sizes.len() {
            1 => Some(sizes),
            _ if open => None,
            count => {
                sizes.insert(0, count.to_string());
                Some(sizes)
            }
        };
    }
    if let Some(element) = tuple_element(node, value_node, ctx) {
        return element;
    }
    let input_shape = shape_of_expression(value_node, ctx);
    if let Some(element) = tuple_layer_element(node, value_node, ctx) {
        return element;
    }
    subscript_shape(node, value_node, input_shape?, ctx)
}

/// The shape of the subscript `node` on a value of `input_shape`.
/// `value_node` is the child of `node` that holds the value.
fn subscript_shape(node: Node, value_node: Node, input_shape: Vec<String>, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let rank = input_shape.len();

    // Index nodes are every named child except the value.
    let mut indices = Vec::new();
    for i in 0..node.named_child_count() {
        let child = node.named_child(i as u32)?;
        if child.id() != value_node.id() && child.kind() != "comment" {
            indices.push(child);
        }
    }

    // Axes consumed by indices that map onto an input axis (everything except
    // `None`/newaxis and the ellipsis itself). The ellipsis fills the rest.
    let new_axes: Vec<bool> = indices
        .iter()
        .map(|index| index.kind() == "none" || is_library_attribute(*index, "newaxis", ctx))
        .collect();
    let consuming = indices
        .iter()
        .zip(&new_axes)
        .filter(|(n, new_axis)| n.kind() != "ellipsis" && !**new_axis)
        .count();
    let ellipsis_axes = rank.saturating_sub(consuming);

    let mut out: Vec<String> = Vec::new();
    let mut axis = 0usize;
    let (mut integers, mut lists) = (0usize, 0usize);
    let variadic = input_shape.iter().position(|dim| is_variadic_dim(dim));
    let mut past_ellipsis = false;

    // Integer arrays next to each other broadcast to one shape, which goes
    // where the first of them is.
    let mut arrays: Option<(usize, usize, Vec<String>)> = None;

    for (position, idx) in indices.iter().enumerate() {
        // Before the variadic dim, the axis counts from the start, and after an
        // ellipsis from the end. Elsewhere only a slice of all items is proven.
        let unplaced = variadic.is_some_and(|at| if past_ellipsis { axis <= at } else { axis >= at });
        let none = new_axes[position];
        let before = none && !past_ellipsis && variadic == Some(axis);
        if unplaced && !before && !matches!(idx.kind(), "slice" | "ellipsis") {
            return None;
        }
        match idx.kind() {
            _ if none => out.push("1".to_string()),
            "ellipsis" => {
                past_ellipsis = true;
                for _ in 0..ellipsis_axes {
                    out.push(input_shape.get(axis)?.clone());
                    axis += 1;
                }
            }
            "slice" => {
                let orig = input_shape.get(axis)?;
                let scope = ctx.links.scope_index.lookup(idx.start_byte()).filter(|_| !ctx.param_values.is_empty());
                let given = |part: &str| ctx.given_integer(scope?, part).cloned();
                let written = slice_parts(*idx, ctx.text);
                let values = written.map(given);
                let parts = [0, 1, 2].map(|at| values[at].as_deref().unwrap_or(written[at]));
                if ctx.is_negative_step(parts[2], idx.start_byte())
                    && is_torch_value(value_node, ctx, &mut Vec::new())
                {
                    return None;
                }
                let size = ctx.slice_size(parts, orig, idx.start_byte())?;
                if unplaced && size != *orig {
                    return None;
                }
                out.push(size);
                axis += 1;
            }
            "list" => {
                input_shape.get(axis)?;
                let length = integer_list_length(*idx, ctx)?;
                out.push(length.to_string());
                axis += 1;
                lists += 1;
            }
            _ if is_integer_expr(*idx, ctx, &mut Vec::new()) => {
                input_shape.get(axis)?; // bounds-check: over-indexing → None
                axis += 1;
                integers += 1;
            }
            _ if is_integer_array(*idx, ctx, 0) => {
                input_shape.get(axis)?;
                let index_shape = shape_of_expression(*idx, ctx)?;
                if index_shape.iter().any(|dim| is_variadic_dim(dim)) {
                    return None;
                }
                arrays = Some(match arrays.take() {
                    None => (out.len(), position, index_shape),
                    Some((at, last, shape)) if last + 1 == position => {
                        let both = apply_elementwise_shape(&shape, &index_shape, BinaryOp::Add).ok()??;
                        (at, position, both)
                    }
                    Some(_) => return None,
                });
                axis += 1;
            }
            // A mask of `k` axes stands for `k` axes, and its result has the
            // size of its true items.
            _ if is_mask(*idx, ctx, &mut Vec::new()) => {
                let mask = shape_of_expression(*idx, ctx)?;
                let masked = input_shape.get(axis..axis + mask.len()).filter(|_| !mask.is_empty() && variadic.is_none())?;
                if mask.iter().zip(masked).any(|(dim, size)| is_variadic_dim(dim) || dims_conflict(dim, size)) {
                    return None;
                }
                out.push(UNKNOWN_DIM.to_string());
                axis += mask.len();
                lists += 1;
            }
            _ => return None,
        }
    }
    // With a list or an array, an integer is an array index too, and several
    // array indices broadcast.
    if lists > 1 || (lists == 1 && integers > 0) || (arrays.is_some() && lists + integers > 0) {
        return None;
    }
    if let Some((at, _, shape)) = arrays {
        out.splice(at..at, shape);
    }

    // Trailing axes not addressed by any index stay as implicit full slices.
    while axis < rank {
        out.push(input_shape[axis].clone());
        axis += 1;
    }

    Some(out)
}

/// The size of each axis of `np.mgrid[0:h, 0:w]` or `np.ogrid[...]` (with
/// `true` for `ogrid`): the size of `arange(start, stop, step)`, and a step
/// `5j` is the count 5. A bound must be an integer or a plain name, and the
/// step an integer.
fn grid_sizes(node: Node, value: Node, ctx: &ShapeCtx) -> Option<(bool, Vec<String>)> {
    let open = match ctx.text.get(value.byte_range())? {
        text if text.ends_with("mgrid") && is_library_attribute(value, "mgrid", ctx) => false,
        text if text.ends_with("ogrid") && is_library_attribute(value, "ogrid", ctx) => true,
        _ => return None,
    };
    let scope_idx = ctx.links.scope_index.lookup(node.start_byte())?;
    let mut cursor = node.walk();
    let mut sizes = Vec::new();
    for index in node.named_children(&mut cursor).filter(|child| child.id() != value.id() && child.kind() != "comment") {
        if index.kind() != "slice" {
            return None;
        }
        let [start, stop, step] = slice_parts(index, ctx.text);
        if let Some(count) = step.strip_suffix('j') {
            sizes.push(count.parse::<u64>().ok()?.to_string());
            continue;
        }
        let bound = |text: &str| text.parse::<i64>().is_ok() || (!text.is_empty() && text.chars().all(|c| c.is_alphanumeric() || c == '_'));
        let start = if start.is_empty() { "0" } else { start };
        let step = if step.is_empty() { "1" } else { step };
        if !bound(start) || !bound(stop) || step.parse::<i64>().ok().is_none_or(|step| step == 0) {
            return None;
        }
        let args: Vec<CallArgument> =
            [start, stop, step].iter().map(|value| CallArgument::Positional { value: value.to_string() }).collect();
        let shape = apply_known_function(&KnownFunction::Arange, &args, &ctx.scope_shapes(scope_idx)).ok()??;
        let [size] = <[String; 1]>::try_from(ctx.with_free_argument_dims(shape, &args, index.start_byte())).ok()?;
        sizes.push(size);
    }
    (!sizes.is_empty()).then_some((open, sizes))
}

/// The arrays of `yy, xx = np.mgrid[0:h, 0:w]` (each `[h, w]`) and of
/// `oy, ox = np.ogrid[0:h, 0:w]` (`[h, 1]` and `[1, w]`).
fn grid_items(node: Node, ctx: &ShapeCtx) -> Option<Vec<Vec<String>>> {
    let (open, sizes) = grid_sizes(node, node.child_by_field_name("value")?, ctx)?;
    if sizes.len() < 2 {
        return None;
    }
    Some(
        (0..sizes.len())
            .map(|axis| match open {
                true => (0..sizes.len()).map(|at| if at == axis { sizes[at].clone() } else { "1".to_string() }).collect(),
                false => sizes.clone(),
            })
            .collect(),
    )
}

/// Whether `node` is the attribute `name` of numpy or jax.numpy through the
/// imports (`np.newaxis`, `jnp.mgrid`), or a name imported from them.
fn is_library_attribute(node: Node, name: &str, ctx: &ShapeCtx) -> bool {
    if !matches!(node.kind(), "attribute" | "identifier") {
        return false;
    }
    let Some(text) = ctx.text.get(node.byte_range()).filter(|text| text.ends_with(name)) else {
        return false;
    };
    let resolved = resolve_call_target(text, ctx.imports.at(node.start_byte()));
    match resolved.parts.split_last() {
        Some((last, module)) => last == name && (module == ["numpy"] || module == ["jax", "numpy"]),
        None => false,
    }
}

/// The text of the start, the stop, and the step of a `slice` node. An absent
/// part is empty.
fn slice_parts<'t>(slice: Node, text: &'t str) -> [&'t str; 3] {
    let mut parts = [""; 3];
    let mut part = 0;
    for i in 0..slice.child_count() {
        let Some(child) = slice.child(i as u32) else {
            continue;
        };
        if child.kind() == ":" {
            part += 1;
        } else if child.kind() != "comment"
            && let Some(slot) = parts.get_mut(part)
        {
            *slot = child.utf8_text(text.as_bytes()).unwrap_or("").trim();
        }
    }
    parts
}

/// Find the operator text between left and right children of a binary_operator node.
fn find_binary_op_text<'a>(
    node: Node<'a>,
    left_node: &Node<'a>,
    right_node: &Node<'a>,
    text: &str,
) -> Option<String> {
    for i in 0..node.child_count() {
        let child = node.child(i as u32)?;
        if !child.is_named()
            && child.start_byte() >= left_node.end_byte()
            && child.end_byte() <= right_node.start_byte()
            && let Ok(t) = child.utf8_text(text.as_bytes()) {
                return Some(t.trim().to_string());
            }
    }
    None
}

/// Binary operator: applies the matmul or elementwise shape rule to the
/// operand nodes directly.
/// A binary-op operand: a provable scalar (`2`, `math.sqrt(k)`, a name only
/// ever bound to scalars) or an array with a resolved shape. Scalars
/// broadcast trivially against any array. An operand that is neither stays
/// unknown: it could be an array that broadcasts.
enum BinopOperand {
    Scalar,
    Shaped(Vec<String>),
}

fn binop_operand(node: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<BinopOperand> {
    let shaped = match node.kind() {
        "integer" | "float" => return Some(BinopOperand::Scalar),
        "identifier" => {
            let name = node.utf8_text(ctx.text.as_bytes()).ok()?;
            ctx.resolve_shape(name, scope_idx)
        }
        // Nested expressions (calls, parenthesized binops, unary ops, …)
        // recurse through the main evaluator.
        _ => shape_of_expression(node, ctx),
    };
    match shaped {
        Some(shape) => Some(BinopOperand::Shaped(shape)),
        None => is_scalar_expr(node, ctx, &mut Vec::new()).then_some(BinopOperand::Scalar),
    }
}

/// How one scope binds one name.
enum NameBinding<'t> {
    /// The scope never binds the name, so a read looks further out.
    Unbound,
    /// Bound in a way that says nothing about the value (loop target, `with`,
    /// import, `global`, tuple unpacking, a non-scalar parameter, ...).
    Opaque,
    /// Bound only by plain assignments of these expressions, plus an
    /// annotated scalar parameter when `scalar_param`.
    Values(Vec<Node<'t>>),
}

/// Collects the expressions assigned to `name` in `node`'s own scope. False
/// when any other form binds it. Nested `def`, `class` and `lambda` bodies are
/// not entered; a nested `def` or `class` of that name binds it here.
pub(crate) fn collect_name_values<'t>(
    node: Node<'t>,
    name: &str,
    text: &str,
    values: &mut Vec<Node<'t>>,
    bound: &mut bool,
) -> bool {
    collect_name_values_until(node, name, text, values, bound, usize::MAX, &|_| false)
}

/// `collect_name_values` for the statements that start before byte `limit`,
/// without the assignments that `kept` accepts.
fn collect_name_values_until<'t>(
    node: Node<'t>,
    name: &str,
    text: &str,
    values: &mut Vec<Node<'t>>,
    bound: &mut bool,
    limit: usize,
    kept: &dyn Fn(Node) -> bool,
) -> bool {
    let mentions = |n: Node| mentions_name(n, text, &|other| other == name);
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.start_byte() >= limit {
            break;
        }
        match child.kind() {
            "function_definition" | "class_definition" => {
                if child
                    .child_by_field_name("name")
                    .is_some_and(|n| n.utf8_text(text.as_bytes()) == Ok(name))
                {
                    return false;
                }
                continue;
            }
            "lambda" => continue,
            "import_from_statement"
                if child.named_children(&mut child.walk()).any(|c| c.kind() == "wildcard_import") =>
            {
                return false;
            }
            "global_statement" | "nonlocal_statement" | "import_statement"
            | "import_from_statement" | "future_import_statement" | "delete_statement"
            | "case_pattern" | "type_alias_statement" => {
                if mentions(child) {
                    return false;
                }
                continue;
            }
            "assignment" | "augmented_assignment" | "for_statement" => {
                if let Some(left) = child.child_by_field_name("left") {
                    let mut targets = HashSet::new();
                    insert_target_names(left, text, &mut targets);
                    if targets.contains(name) && !kept(child) {
                        let plain = left.kind() == "identifier" && child.kind() != "for_statement";
                        let value = child.child_by_field_name("right");
                        // `a, b = A(), B()` binds each name as `a = A()` does.
                        let item = value
                            .filter(|_| child.kind() == "assignment")
                            .and_then(|right| tuple_bound_calls(left, right, text))
                            .and_then(|pairs| pairs.into_iter().find(|(target, _)| target == name));
                        let value = match item {
                            Some((_, call)) => Some(call),
                            None => value.filter(|_| plain),
                        };
                        match value {
                            Some(value) => {
                                values.push(value);
                                *bound = true;
                            }
                            _ => return false,
                        }
                    }
                }
            }
            "named_expression" | "as_pattern" => {
                let target = child
                    .child_by_field_name("name")
                    .or_else(|| child.child_by_field_name("alias"));
                if target.is_some_and(mentions) {
                    return false;
                }
            }
            _ => {}
        }
        if !collect_name_values_until(child, name, text, values, bound, limit, kept) {
            return false;
        }
    }
    true
}

/// Binding of `name` in `owner`, a `function_definition` (scope `scope_idx`)
/// or the `module` (scope 0).
fn name_binding<'t>(
    owner: Node<'t>,
    scope_idx: usize,
    name: &str,
    ctx: &ShapeCtx,
) -> NameBinding<'t> {
    if scope_idx == 0 {
        return module_binding(owner, name, ctx);
    }
    let mut values = Vec::new();
    let mut bound = false;
    if ctx.links.poisoned[scope_idx].contains(name) {
        return NameBinding::Opaque;
    }
    if ctx.scopes[scope_idx].all_params.iter().any(|param| param == name) {
        // A scalar-typed parameter is seeded rank 0 (see `extract_jaxtyping_shapes`).
        if ctx.original_shapes[scope_idx].get(name).is_none_or(|shape| !shape.is_empty()) {
            return NameBinding::Opaque;
        }
        bound = true;
    }
    let Some(body) = owner.child_by_field_name("body") else {
        return NameBinding::Opaque;
    };
    if !collect_name_values(body, name, ctx.text, &mut values, &mut bound) {
        return NameBinding::Opaque;
    }
    if !bound {
        return NameBinding::Unbound;
    }
    NameBinding::Values(values)
}

/// How the module scope binds the names it binds: what `collect_name_values`
/// finds for one name, found for all of them in one walk, so that a file with
/// many globals is read once, not once for each.
#[derive(Default)]
struct ModuleIndex {
    /// `from m import *` may bind any name.
    wildcard: bool,
    /// Names bound in a way that says nothing about the value.
    opaque: HashSet<String>,
    /// Names bound only by plain assignments, and the expressions assigned.
    values: HashMap<String, Vec<NodeRef>>,
}

fn index_module(node: Node, text: &str, index: &mut ModuleIndex) {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        match child.kind() {
            "function_definition" | "class_definition" => {
                if let Some(Ok(name)) = child
                    .child_by_field_name("name")
                    .map(|n| n.utf8_text(text.as_bytes()))
                {
                    index.opaque.insert(name.to_string());
                }
                continue;
            }
            "lambda" => continue,
            "import_from_statement"
                if child.named_children(&mut child.walk()).any(|c| c.kind() == "wildcard_import") =>
            {
                index.wildcard = true;
                continue;
            }
            "global_statement" | "nonlocal_statement" | "import_statement"
            | "import_from_statement" | "future_import_statement" | "delete_statement"
            | "case_pattern" | "type_alias_statement" => {
                insert_identifiers(child, text, &mut index.opaque);
                continue;
            }
            "assignment" | "augmented_assignment" | "for_statement" => {
                if let Some(left) = child.child_by_field_name("left") {
                    let mut targets = HashSet::new();
                    insert_target_names(left, text, &mut targets);
                    let plain = left.kind() == "identifier" && child.kind() != "for_statement";
                    let value = child.child_by_field_name("right").filter(|_| plain);
                    for target in targets {
                        match value {
                            Some(value) => index.values.entry(target).or_default().push(NodeRef::of(value)),
                            None => {
                                index.opaque.insert(target);
                            }
                        }
                    }
                }
            }
            "named_expression" | "as_pattern" => {
                if let Some(target) = child
                    .child_by_field_name("name")
                    .or_else(|| child.child_by_field_name("alias"))
                {
                    insert_identifiers(target, text, &mut index.opaque);
                }
            }
            _ => {}
        }
        index_module(child, text, index);
    }
}

/// The names that a `global` statement of the file names.
fn global_writes<'c>(root: Node, ctx: &'c ShapeCtx) -> &'c HashSet<String> {
    ctx.global_names.get_or_init(|| {
        let mut names = HashSet::new();
        if ctx.text.contains("global") {
            collect_global_names(root, ctx.text, &mut names);
        }
        names
    })
}

fn module_binding<'t>(root: Node<'t>, name: &str, ctx: &ShapeCtx) -> NameBinding<'t> {
    let index = ctx.module_index.get_or_init(|| {
        let mut index = ModuleIndex::default();
        index_module(root, ctx.text, &mut index);
        index
    });
    if index.wildcard || index.opaque.contains(name) || global_writes(root, ctx).contains(name) {
        return NameBinding::Opaque;
    }
    let Some(refs) = index.values.get(name) else {
        return NameBinding::Unbound;
    };
    match refs.iter().map(|r| r.find(root)).collect::<Option<Vec<_>>>() {
        Some(values) => NameBinding::Values(values),
        None => NameBinding::Opaque,
    }
}

/// Whether the identifier at `at` is bound only to provable scalars in the
/// scope that owns it: every binding is a plain assignment of a scalar, or a
/// scalar-typed parameter. Flow-insensitive on purpose, so a reassignment in
/// a loop or branch cannot make an earlier read wrong. `visiting` breaks
/// cycles (`e = e * 2`), which cannot add a non-scalar value.
fn name_is_scalar(
    at: Node,
    name: &str,
    ctx: &ShapeCtx,
    visiting: &mut Vec<(usize, String)>,
) -> bool {
    match nearest_binding(at, name, ctx) {
        (_, NameBinding::Unbound) => false,
        (owner, NameBinding::Opaque) => {
            ctx.inner_scalars.contains(&(owner.id(), name.to_string()))
                || !ctx.param_values.is_empty()
                    && owner.kind() == "function_definition"
                    && function_scope(owner, ctx)
                        .and_then(|scope| ctx.param_values.get(&(scope, name.to_string())))
                        .is_some_and(|value| value != "None" && !value.starts_with('('))
                // The target of a loop over `range`.
                || name_is_integer(at, name, ctx, visiting)
        }
        (owner, NameBinding::Values(values)) => {
            let key = (owner.id(), name.to_string());
            checked_name(NameCheck::Scalar, key, true, ctx, visiting, |visiting| {
                values.iter().all(|v| is_scalar_expr(*v, ctx, visiting))
            })
        }
    }
}

#[derive(PartialEq, Eq, Hash)]
enum NameCheck {
    Scalar,
    Integer,
    Torch,
    Array,
    Generator,
    Mask,
}

/// The result of `check` for a name, with the memo that keeps a chain such as
/// `b = a + a; c = b + b` linear: each name runs its check one time. A name on
/// `visiting` gives `on_cycle`. A result that used `on_cycle` depends on the
/// path to it, so it stays out of the memo. A chain deeper than
/// `MAX_EXPRESSION_DEPTH` gives `false`: not proven.
fn checked_name(
    kind: NameCheck,
    key: (usize, String),
    on_cycle: bool,
    ctx: &ShapeCtx,
    visiting: &mut Vec<(usize, String)>,
    check: impl FnOnce(&mut Vec<(usize, String)>) -> bool,
) -> bool {
    if visiting.contains(&key) {
        ctx.name_cycle.set(true);
        return on_cycle;
    }
    // A chain of names deeper than an expression proves nothing, so that a
    // long chain cannot use up the stack. The result depends on the path, so
    // it stays out of the memo like a cycle.
    if visiting.len() >= MAX_EXPRESSION_DEPTH {
        ctx.name_cycle.set(true);
        return false;
    }
    let memo_key = (kind, key.0, key.1.clone());
    if let Some(known) = ctx.name_checks.borrow().get(&memo_key) {
        return *known;
    }
    let outer_cycle = ctx.name_cycle.replace(false);
    visiting.push(key);
    let result = check(visiting);
    visiting.pop();
    if !ctx.name_cycle.get() {
        ctx.name_checks.borrow_mut().insert(memo_key, result);
    }
    ctx.name_cycle.set(ctx.name_cycle.get() || outer_cycle);
    result
}

/// The innermost scope around `at` that binds `name`, with its binding.
/// `Opaque` when a scope on the way is not modelled, `Unbound` when no scope
/// binds the name (it is a builtin, an import, or undefined).
fn nearest_binding<'t>(at: Node<'t>, name: &str, ctx: &ShapeCtx) -> (Node<'t>, NameBinding<'t>) {
    let mut in_function = false;
    let mut up = at.parent();
    while let Some(owner) = up {
        up = owner.parent();
        let scope_idx = match owner.kind() {
            "function_definition" => {
                in_function = true;
                let Some(found) = function_scope(owner, ctx) else {
                    return (owner, NameBinding::Opaque);
                };
                found
            }
            // A class body is a scope of its own, which this does not model.
            "class_definition" if !in_function => return (owner, NameBinding::Opaque),
            "module" => 0,
            // A lambda or a comprehension that binds the name hides the
            // scopes around it. `inner_scalars` and `inner_arrays` say what
            // it holds while its body is evaluated.
            "lambda" | "list_comprehension" | "set_comprehension" | "dictionary_comprehension"
            | "generator_expression"
                if inner_scope_binds(owner, name, ctx.text) =>
            {
                return (owner, NameBinding::Opaque);
            }
            _ => continue,
        };
        match name_binding(owner, scope_idx, name, ctx) {
            NameBinding::Unbound => {}
            binding => return (owner, binding),
        }
    }
    (at, NameBinding::Unbound)
}

/// Whether `node` is provably a scalar: a number, a `math` function or
/// constant, `len`/`float`/`int`, `x.shape[<integer>]`, a numpy or jax
/// elementwise function of scalars, a name only ever bound to scalars, or
/// arithmetic on those. Everything else, including every unresolved name or
/// call, is not provable: it could be an array that broadcasts.
fn is_scalar_expr(
    node: Node,
    ctx: &ShapeCtx,
    visiting: &mut Vec<(usize, String)>,
) -> bool {
    let text = |n: Node| n.utf8_text(ctx.text.as_bytes()).unwrap_or("");
    match node.kind() {
        "integer" | "float" | "true" | "false" => true,
        "parenthesized_expression" => node
            .named_child(0)
            .is_some_and(|inner| is_scalar_expr(inner, ctx, visiting)),
        "unary_operator" => node
            .child_by_field_name("argument")
            .is_some_and(|operand| is_scalar_expr(operand, ctx, visiting)),
        "binary_operator" => {
            node.child_by_field_name("operator").is_some_and(|op| op.kind() != "@")
                && ["left", "right"].iter().all(|side| {
                    node.child_by_field_name(side)
                        .is_some_and(|operand| is_scalar_expr(operand, ctx, visiting))
                })
        }
        "identifier" => name_is_scalar(node, text(node), ctx, visiting),
        // `self.eps`: a field that the class declares a number, or that gets
        // one scalar value.
        "attribute" if text(node).strip_prefix("self.").is_some_and(|field| !field.contains('.')) => {
            let field = &text(node)[5..];
            let key = (usize::MAX, text(node).to_string());
            if visiting.contains(&key) {
                return false;
            }
            if ctx.is_scalar_field(field, node.start_byte()) {
                return true;
            }
            visiting.push(key);
            let scalar = ctx
                .self_field_value(field, node.start_byte())
                .is_some_and(|value| is_scalar_expr(value, ctx, visiting));
            visiting.pop();
            scalar
        }
        "attribute" => {
            let resolved = resolve_call_target(text(node), ctx.imports.at(node.start_byte()));
            let parts: Vec<&str> = resolved.parts.iter().map(String::as_str).collect();
            matches!(
                parts.as_slice(),
                ["math" | "numpy" | "torch", "pi" | "e" | "inf" | "nan"]
                    | ["jax", "numpy", "pi" | "e" | "inf" | "nan"]
                    | ["math", "tau"]
            ) || ctx.is_int_config_read(node)
        }
        "subscript" => {
            let index = node.named_child(1).filter(|_| node.named_child_count() == 2);
            let is_integer = |n: Node| n.kind() == "integer";
            node.child_by_field_name("value").is_some_and(|value| {
                value.kind() == "attribute"
                    && value
                        .child_by_field_name("attribute")
                        .is_some_and(|attr| text(attr) == "shape")
            }) && index.is_some_and(|index| {
                is_integer(index)
                    || index.kind() == "unary_operator"
                        && index.child_by_field_name("argument").is_some_and(is_integer)
            })
        }
        "call" => {
            let Some(function) = node.child_by_field_name("function") else {
                return false;
            };
            let function_text = text(function);
            let resolved = resolve_call_target(function_text, ctx.imports.at(node.start_byte()));
            if function.kind() == "identifier" {
                return matches!(function_text, "len" | "float" | "int")
                    && resolved.parts == [function_text]
                    && matches!(nearest_binding(node, function_text, ctx).1, NameBinding::Unbound);
            }
            let Some((name, module)) = resolved.parts.split_last() else {
                return false;
            };
            // Python's `math` functions return a float for any argument.
            if module == ["math"] {
                return matches!(
                    name.as_str(),
                    "sqrt" | "exp" | "expm1" | "log" | "log2" | "log10" | "log1p" | "sin" | "cos"
                        | "tan" | "asin" | "acos" | "atan" | "atan2" | "sinh" | "cosh" | "tanh"
                        | "asinh" | "acosh" | "atanh" | "pow" | "fabs" | "hypot" | "degrees"
                        | "radians" | "erf" | "erfc" | "gamma" | "lgamma"
                );
            }
            // numpy / jax elementwise functions of scalars return a 0-d value.
            // torch's reject Python scalars, so they stay unknown, and so do
            // the axis-reducing `jax.nn` ones, which reject a 0-d input.
            module.first().map(String::as_str) != Some("torch")
                && is_shape_preserving_call(&resolved)
                && !matches!(name.as_str(), "softmax" | "log_softmax" | "standardize")
                && node.child_by_field_name("arguments").is_some_and(|arguments| {
                    arguments.named_child_count() > 0
                        && arguments.named_children(&mut arguments.walk()).all(|arg| {
                            !matches!(arg.kind(), "keyword_argument" | "list_splat" | "dictionary_splat")
                                && is_scalar_expr(arg, ctx, visiting)
                        })
                })
        }
        _ => false,
    }
}

/// The number of items of a list of proven integers that is not empty.
fn integer_list_length(list: Node, ctx: &ShapeCtx) -> Option<usize> {
    let mut cursor = list.walk();
    let items: Vec<Node> = list.named_children(&mut cursor).filter(|n| n.kind() != "comment").collect();
    let integers = !items.is_empty() && items.iter().all(|item| is_integer_expr(*item, ctx, &mut Vec::new()));
    integers.then_some(items.len())
}

/// Whether `node` is provably a Python integer: a literal, `len`, `int`,
/// `x.shape[<integer>]`, a name that holds only integers, or arithmetic on
/// those that keeps an integer. A `bool` or a float is not one: as an index,
/// neither drops an axis.
fn is_integer_expr(node: Node, ctx: &ShapeCtx, visiting: &mut Vec<(usize, String)>) -> bool {
    match node.kind() {
        "integer" => true,
        "parenthesized_expression" => {
            node.named_child(0).is_some_and(|inner| is_integer_expr(inner, ctx, visiting))
        }
        "unary_operator" => node
            .child_by_field_name("argument")
            .is_some_and(|operand| is_integer_expr(operand, ctx, visiting)),
        "binary_operator" => {
            node.child_by_field_name("operator")
                .is_some_and(|op| matches!(op.kind(), "+" | "-" | "*" | "//" | "%"))
                && ["left", "right"].iter().all(|side| {
                    node.child_by_field_name(side)
                        .is_some_and(|operand| is_integer_expr(operand, ctx, visiting))
                })
        }
        "identifier" => ctx
            .text
            .get(node.byte_range())
            .is_some_and(|name| name_is_integer(node, name, ctx, visiting)),
        "subscript" => is_scalar_expr(node, ctx, &mut Vec::new()),
        "call" => is_builtin_call(node, "len", ctx) || is_builtin_call(node, "int", ctx),
        _ => false,
    }
}

/// Whether every binding of `name`, in the scope that owns it, gives an
/// integer. Flow-insensitive, like `name_is_scalar`.
fn name_is_integer(
    at: Node,
    name: &str,
    ctx: &ShapeCtx,
    visiting: &mut Vec<(usize, String)>,
) -> bool {
    let (owner, binding) = nearest_binding(at, name, ctx);
    if matches!(binding, NameBinding::Unbound) {
        return false;
    }
    let key = (owner.id(), name.to_string());
    checked_name(NameCheck::Integer, key, true, ctx, visiting, |visiting| {
        owner_binds_integer(owner, name, ctx, visiting)
    })
}

fn owner_binds_integer(
    owner: Node,
    name: &str,
    ctx: &ShapeCtx,
    visiting: &mut Vec<(usize, String)>,
) -> bool {
    let bound_in = |node: Node, ctx: &ShapeCtx, visiting: &mut Vec<(usize, String)>| {
        let mut found = false;
        only_integer_bindings(node, name, ctx, visiting, &mut found) && found
    };
    match owner.kind() {
        "module" => {
            !global_writes(owner, ctx).contains(name) && bound_in(owner, ctx, visiting)
        }
        "function_definition" => {
            let Some(scope) = function_scope(owner, ctx) else {
                return false;
            };
            let Some(body) = owner.child_by_field_name("body") else {
                return false;
            };
            if ctx.links.poisoned[scope].contains(name) {
                return false;
            }
            if ctx.scopes[scope].all_params.iter().any(|param| param == name) {
                let mut found = false;
                return (has_int_annotation(owner, name, ctx.text)
                    || ctx.given_argument(owner, name).is_some_and(|given| is_integer_expr(given, ctx, visiting)))
                    && only_integer_bindings(body, name, ctx, visiting, &mut found);
            }
            bound_in(body, ctx, visiting)
        }
        "list_comprehension" | "set_comprehension" | "dictionary_comprehension"
        | "generator_expression" => {
            let mut cursor = owner.walk();
            owner.named_children(&mut cursor).filter(|n| n.kind() == "for_in_clause").any(|clause| {
                let field = |field| clause.child_by_field_name(field);
                field("left").zip(field("right")).is_some_and(|(left, right)| loop_gives_integer(left, right, name, ctx))
            })
        }
        _ => false,
    }
}

/// Whether a loop `for <left> in <right>` puts an integer in `name`: a target
/// of `range`, or the first target of `enumerate`.
fn loop_gives_integer(left: Node, right: Node, name: &str, ctx: &ShapeCtx) -> bool {
    let is_name = |node: Node| ctx.text.get(node.byte_range()) == Some(name);
    let reversed = is_builtin_call(right, "reversed", ctx).then(|| right.child_by_field_name("arguments")?.named_child(0)).flatten();
    if is_builtin_call(reversed.unwrap_or(right), "range", ctx) {
        return left.kind() == "identifier" && is_name(left);
    }
    let mut cursor = left.walk();
    let targets: Vec<Node> = left.named_children(&mut cursor).collect();
    is_builtin_call(right, "enumerate", ctx)
        && matches!(left.kind(), "pattern_list" | "tuple_pattern")
        && targets.first().is_some_and(|first| first.kind() == "identifier" && is_name(*first))
        && !targets[1..].iter().any(|target| mentions_name(*target, ctx.text, &|other| other == name))
}

/// Whether each binding of `name` in the scope of `node` gives an integer: a
/// plain or an augmented assignment, or a loop. `found` says that one exists.
/// Nested `def`, `class`, and `lambda` bodies are other scopes.
fn only_integer_bindings(
    node: Node,
    name: &str,
    ctx: &ShapeCtx,
    visiting: &mut Vec<(usize, String)>,
    found: &mut bool,
) -> bool {
    let mentions = |n: Node| mentions_name(n, ctx.text, &|other| other == name);
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        match child.kind() {
            "function_definition" | "class_definition" => {
                if child.child_by_field_name("name").is_some_and(mentions) {
                    return false;
                }
                continue;
            }
            "lambda" => continue,
            "import_from_statement"
                if child.named_children(&mut child.walk()).any(|c| c.kind() == "wildcard_import") =>
            {
                return false;
            }
            "global_statement" | "nonlocal_statement" | "import_statement"
            | "import_from_statement" | "future_import_statement" | "delete_statement"
            | "case_pattern" | "type_alias_statement" => {
                if mentions(child) {
                    return false;
                }
                continue;
            }
            "assignment" | "augmented_assignment" | "for_statement" => {
                if let Some(left) = child.child_by_field_name("left") {
                    let mut targets = HashSet::new();
                    insert_target_names(left, ctx.text, &mut targets);
                    if targets.contains(name) {
                        let right = child.child_by_field_name("right");
                        let integer = match child.kind() {
                            "for_statement" => {
                                right.is_some_and(|right| loop_gives_integer(left, right, name, ctx))
                            }
                            _ => {
                                left.kind() == "identifier"
                                    && child.child_by_field_name("type").is_none_or(|t| {
                                        ctx.text.get(t.byte_range()) == Some("int")
                                    })
                                    && right.is_some_and(|right| is_integer_expr(right, ctx, visiting))
                            }
                        };
                        if !integer {
                            return false;
                        }
                        *found = true;
                    }
                }
            }
            "named_expression" | "as_pattern" => {
                let target = child
                    .child_by_field_name("name")
                    .or_else(|| child.child_by_field_name("alias"));
                if target.is_some_and(mentions) {
                    return false;
                }
            }
            _ => {}
        }
        if !only_integer_bindings(child, name, ctx, visiting, found) {
            return false;
        }
    }
    true
}

/// Whether `node` is proven a torch tensor: the result of a `torch` call, a
/// parameter annotated with `Tensor`, a name that holds only such values, or a
/// method, a subscript, or arithmetic on one.
fn is_torch_value(node: Node, ctx: &ShapeCtx, visiting: &mut Vec<(usize, String)>) -> bool {
    let text = |n: Node| ctx.text.get(n.byte_range()).unwrap_or("");
    match node.kind() {
        "parenthesized_expression" => {
            node.named_child(0).is_some_and(|inner| is_torch_value(inner, ctx, visiting))
        }
        "unary_operator" => node
            .child_by_field_name("argument")
            .is_some_and(|operand| is_torch_value(operand, ctx, visiting)),
        "binary_operator" => ["left", "right"].iter().any(|side| {
            node.child_by_field_name(side)
                .is_some_and(|operand| is_torch_value(operand, ctx, visiting))
        }),
        "subscript" => node
            .child_by_field_name("value")
            .is_some_and(|value| is_torch_value(value, ctx, visiting)),
        "identifier" => name_is_torch(node, text(node), ctx, visiting),
        "call" => {
            let Some(function) = node.child_by_field_name("function") else {
                return false;
            };
            let resolved = resolve_call_target(text(function), ctx.imports.at(node.start_byte()));
            resolved.parts.first().is_some_and(|root| root == "torch")
                || function.kind() == "attribute"
                    && function.child_by_field_name("attribute").is_none_or(|m| text(m) != "numpy")
                    && function
                        .child_by_field_name("object")
                        .is_some_and(|object| is_torch_value(object, ctx, visiting))
        }
        _ => false,
    }
}

fn name_is_torch(
    at: Node,
    name: &str,
    ctx: &ShapeCtx,
    visiting: &mut Vec<(usize, String)>,
) -> bool {
    let (owner, binding) = nearest_binding(at, name, ctx);
    if owner.kind() == "function_definition"
        && parameter_annotation(owner, name, ctx.text).is_some_and(|type_| type_.contains("Tensor"))
    {
        return true;
    }
    let NameBinding::Values(values) = binding else {
        return ctx.given_argument(owner, name).is_some_and(|given| is_torch_value(given, ctx, visiting));
    };
    if values.is_empty() {
        return false;
    }
    let key = (owner.id(), name.to_string());
    checked_name(NameCheck::Torch, key, false, ctx, visiting, |visiting| {
        values.iter().all(|value| is_torch_value(*value, ctx, visiting))
    })
}

fn binary_mismatch_axes(
    left: &[String],
    right: &[String],
    op: BinaryOp,
) -> Option<(usize, usize)> {
    if matches!(op, BinaryOp::MatMul) {
        if left.len() < 2 || right.len() < 2 {
            return None;
        }
        let left_batch_len = left.len() - 2;
        let right_batch_len = right.len() - 2;
        for k in (1..=left_batch_len.max(right_batch_len)).rev() {
            let left_axis = left_batch_len.checked_sub(k);
            let right_axis = right_batch_len.checked_sub(k);
            if let (Some(left_axis), Some(right_axis)) = (left_axis, right_axis) {
                let left_dim = &left[left_axis];
                let right_dim = &right[right_axis];
                if dims_conflict(left_dim, right_dim) && left_dim != "1" && right_dim != "1" {
                    return Some((left_axis, right_axis));
                }
            }
        }
        let left_axis = left.len() - 1;
        let right_axis = right.len() - 2;
        return dims_conflict(&left[left_axis], &right[right_axis])
            .then_some((left_axis, right_axis));
    }

    let rank = left.len().max(right.len());
    for i in 0..rank {
        let left_axis = (i + left.len()).checked_sub(rank);
        let right_axis = (i + right.len()).checked_sub(rank);
        if let (Some(left_axis), Some(right_axis)) = (left_axis, right_axis) {
            let left_dim = &left[left_axis];
            let right_dim = &right[right_axis];
            if dims_conflict(left_dim, right_dim) && left_dim != "1" && right_dim != "1" {
                return Some((left_axis, right_axis));
            }
        }
    }
    None
}

fn annotation_dimension_range(
    scope: &FunctionShapeScope,
    operand: Node,
    axis: usize,
    value: &str,
    text: &str,
) -> Option<tree_sitter::Range> {
    if operand.kind() != "identifier" {
        return None;
    }
    let binding = operand.utf8_text(text.as_bytes()).ok()?;
    // A lambda or comprehension that binds the name hides the annotation.
    let mut inner = operand.parent();
    while let Some(node) = inner.filter(|node| node.kind() != "function_definition") {
        if inner_scope_binds(node, binding, text) {
            return None;
        }
        inner = node.parent();
    }
    scope
        .dimension_sites
        .iter()
        .rev()
        .find(|site| {
            site.binding.as_deref() == Some(binding)
                && site.axis == axis
                && site.range.end_byte <= operand.start_byte()
                && dims_canonically_equal(&site.value, value)
        })
        .map(|site| site.range)
}

fn transpose_fix(
    node: Node,
    right_node: Node,
    left_shape: &[String],
    right_shape: &[String],
    left_name: &str,
    right_name: &str,
) -> Option<ShapeFix> {
    if right_shape.len() != 2
        || !matches!(
            right_node.kind(),
            "identifier" | "attribute" | "call" | "subscript" | "parenthesized_expression"
        )
    {
        return None;
    }
    let mut transposed = right_shape.to_vec();
    transposed.reverse();
    matches!(
        apply_matmul_shape(left_shape, &transposed, left_name, right_name),
        Ok(Some(_))
    )
    .then_some(ShapeFix::AppendTranspose {
        expression_range: node.range(),
        operand_range: right_node.range(),
    })
}

/// `a < b`, `a == b`: the two operands broadcast. A chain (`a < b < c`), an
/// `in` or `is` test, and a conflict of the shapes have no shape.
fn shape_of_comparison(node: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let (left_node, right_node) = (node.named_child(0)?, node.named_child(1)?);
    let op = find_binary_op_text(node, &left_node, &right_node, ctx.text)?;
    if node.named_child_count() != 2 || !matches!(op.as_str(), "<" | ">" | "<=" | ">=" | "==" | "!=") {
        return None;
    }
    let scope_idx = ctx.links.scope_index.lookup(node.start_byte())?;
    match (binop_operand(left_node, scope_idx, ctx)?, binop_operand(right_node, scope_idx, ctx)?) {
        (BinopOperand::Scalar, BinopOperand::Scalar) => None,
        (BinopOperand::Scalar, BinopOperand::Shaped(shape)) | (BinopOperand::Shaped(shape), BinopOperand::Scalar) => Some(shape),
        (BinopOperand::Shaped(left), BinopOperand::Shaped(right)) => {
            apply_elementwise_shape(&left, &right, BinaryOp::Add).ok()?
        }
    }
}

fn shape_of_binary_operator(node: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let left_node = node.child_by_field_name("left")?;
    let right_node = node.child_by_field_name("right")?;

    // Determine the operator text.
    let op_text = find_binary_op_text(node, &left_node, &right_node, ctx.text)?;

    let op = match op_text.as_str() {
        "@" => BinaryOp::MatMul,
        "+" => BinaryOp::Add,
        "-" => BinaryOp::Sub,
        "*" => BinaryOp::Mul,
        "/" => BinaryOp::Div,
        "**" => BinaryOp::Elementwise("**"),
        "//" => BinaryOp::Elementwise("//"),
        "%" => BinaryOp::Elementwise("%"),
        "&" => BinaryOp::Elementwise("&"),
        "|" => BinaryOp::Elementwise("|"),
        "^" => BinaryOp::Elementwise("^"),
        _ => return None,
    };

    let scope_idx = ctx.links.scope_index.lookup(node.start_byte())?;
    let left = binop_operand(left_node, scope_idx, ctx)?;
    let right = binop_operand(right_node, scope_idx, ctx)?;

    let (left_shape, right_shape) = match (left, right) {
        // Scalar literals broadcast: the result keeps the array side's shape.
        // (Scalar @ array is invalid Python; skip silently.)
        (BinopOperand::Scalar, BinopOperand::Shaped(s))
        | (BinopOperand::Shaped(s), BinopOperand::Scalar) => {
            return (op != BinaryOp::MatMul).then_some(s);
        }
        (BinopOperand::Scalar, BinopOperand::Scalar) => return None,
        (BinopOperand::Shaped(l), BinopOperand::Shaped(r)) => (l, r),
    };

    let left_name = left_node.utf8_text(ctx.text.as_bytes()).unwrap_or("?");
    let right_name = right_node.utf8_text(ctx.text.as_bytes()).unwrap_or("?");
    let result = match op {
        BinaryOp::MatMul => apply_matmul_shape(&left_shape, &right_shape, left_name, right_name),
        _ => apply_elementwise_shape(&left_shape, &right_shape, op),
    };

    match result {
        Ok(shape) => shape,
        Err(message) => {
            // We don't have a natural variable name here — use the full
            // expression text as the "variable" in the error.
            let var_text = node.utf8_text(ctx.text.as_bytes()).unwrap_or("?").to_string();
            // Both operand nodes are in hand here, so attach the right-hand
            // operand's own range as related information (convention: the
            // right operand is "the other one" relative to the left, which
            // the mismatch message already names first).
            let related_message = format!(
                "other operand `{}`: shape [{}]",
                right_name,
                right_shape.join(", ")
            );
            // The statement has the error. The annotation of the dim of the
            // right operand, when it has one, is the related place.
            let annotations = binary_mismatch_axes(&left_shape, &right_shape, op).and_then(|(left_axis, right_axis)| {
                let scope = &ctx.scopes[scope_idx];
                annotation_dimension_range(scope, left_node, left_axis, &left_shape[left_axis], ctx.text)?;
                annotation_dimension_range(scope, right_node, right_axis, &right_shape[right_axis], ctx.text)
            });
            let related_range = annotations.unwrap_or(right_node.range());
            let mut error = ShapeError::mismatch(var_text, message, node.range())
                .with_related(related_range, related_message);
            if matches!(op, BinaryOp::MatMul)
                && let Some(fix) = transpose_fix(
                    node,
                    right_node,
                    &left_shape,
                    &right_shape,
                    left_name,
                    right_name,
                )
            {
                error = error.with_fix(fix);
            }
            // Two dims that the annotations write are right of a variadic dim.
            if annotations.is_some() {
                ctx.push_error(error);
            } else {
                ctx.report(error);
            }
            None
        }
    }
}

/// Which array library the file uses, judged from its imports alone.
#[derive(PartialEq)]
enum FileBackend {
    Torch,
    NumpyLike,
    Unknown,
}

fn file_backend(import_map: &HashMap<String, ImportPath>) -> FileBackend {
    let (mut torch, mut other) = (false, false);
    for import in import_map.values() {
        match import.module.first().unwrap_or(&import.name).as_str() {
            "torch" => torch = true,
            "jax" | "numpy" | "flax" | "equinox" | "haiku" | "optax" => other = true,
            _ => {}
        }
    }
    match (torch, other) {
        (true, false) => FileBackend::Torch,
        (false, true) => FileBackend::NumpyLike,
        _ => FileBackend::Unknown,
    }
}

/// Whether the file imports jax (or a library on jax), and neither numpy nor
/// torch.
fn imports_only_jax(import_map: &HashMap<String, ImportPath>) -> bool {
    let mut jax = false;
    for import in import_map.values() {
        match import.module.first().unwrap_or(&import.name).as_str() {
            "jax" | "flax" | "equinox" | "haiku" | "optax" => jax = true,
            "numpy" | "torch" => return false,
            _ => {}
        }
    }
    jax
}

/// `x.transpose(i, j)` swaps two dims in torch but is a full axes permutation
/// in numpy/jax. `dim0`/`dim1` keywords only exist in torch. With two
/// positional dims and no known backend, the result is kept only when both
/// readings give the same shape.
fn apply_method_call_for_backend(
    known: &KnownFunction,
    receiver: &str,
    args: &[CallArgument],
    import_map: &HashMap<String, ImportPath>,
    backend: FileBackend,
    shapes: &dyn ShapeLookup,
) -> Result<Option<Vec<String>>, String> {
    // `ndarray.sort()` sorts in place and returns `None`, a torch tensor gives
    // a tuple, and only a jax array gives a sorted copy.
    if matches!(known, KnownFunction::Sort) && !imports_only_jax(import_map) {
        return Ok(None);
    }
    if let Some(torch) = torch_method_reading(known) {
        return apply_method_readings(&torch, known, receiver, args, backend, shapes);
    }
    if !matches!(known, KnownFunction::Transpose) {
        return apply_method_call(known, receiver, args, shapes);
    }
    let torch_keywords = args.iter().any(|arg| {
        matches!(arg, CallArgument::Keyword { name, .. } if name == "dim0" || name == "dim1")
    });
    if torch_keywords {
        return apply_method_call(&KnownFunction::SwapAxes, receiver, args, shapes);
    }
    let positional_count = args
        .iter()
        .filter(|a| matches!(a, CallArgument::Positional { .. }))
        .count();
    if positional_count != 2 {
        return apply_method_call(known, receiver, args, shapes);
    }
    match backend {
        FileBackend::Torch => apply_method_call(&KnownFunction::SwapAxes, receiver, args, shapes),
        FileBackend::NumpyLike => apply_method_call(known, receiver, args, shapes),
        FileBackend::Unknown => {
            let swapped = apply_method_call(&KnownFunction::SwapAxes, receiver, args, shapes);
            let permuted = apply_method_call(known, receiver, args, shapes);
            match (swapped, permuted) {
                (Ok(Some(a)), Ok(Some(b))) if a == b => Ok(Some(a)),
                _ => Ok(None),
            }
        }
    }
}

/// A method that torch reads in another way than numpy/jax, such as `x.max(y)`
/// or `x.sum(1, True)`. With no known backend, the result is kept only when
/// both readings agree, and an error only when both readings fail.
fn apply_method_readings(
    torch: &KnownFunction,
    known: &KnownFunction,
    receiver: &str,
    args: &[CallArgument],
    backend: FileBackend,
    shapes: &dyn ShapeLookup,
) -> Result<Option<Vec<String>>, String> {
    match backend {
        FileBackend::Torch => apply_method_call(torch, receiver, args, shapes),
        FileBackend::NumpyLike => apply_method_call(known, receiver, args, shapes),
        FileBackend::Unknown => {
            let torch = apply_method_call(torch, receiver, args, shapes);
            let numpy = apply_method_call(known, receiver, args, shapes);
            match (torch, numpy) {
                (Ok(Some(a)), Ok(Some(b))) if a == b => Ok(Some(a)),
                (Err(error), Err(_)) => Err(error),
                _ => Ok(None),
            }
        }
    }
}

/// The backend of a method call on an array that nothing else proves.
/// `.numpy()` makes numpy arrays in a file that imports only torch.
fn method_backend(ctx: &ShapeCtx) -> FileBackend {
    match file_backend(ctx.imports.file()) {
        FileBackend::Torch if *ctx.converts_to_numpy.get_or_init(|| ctx.text.contains(".numpy(")) => FileBackend::Unknown,
        backend => backend,
    }
}

/// `receiver.<method>(args)` by the rule of `known`. An error names `variable`.
fn shape_of_known_method(
    known: KnownFunction,
    receiver: &str,
    variable: String,
    args: Vec<CallArgument>,
    args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let args = if matches!(known, KnownFunction::Clamp) {
        without_scalar_bounds(args, args_node, false, ctx)
    } else {
        args
    };
    let args = with_size_names(&known, true, args, args_node, scope_idx, ctx)?;
    if ctx.infers_from_dim_name(&known, args_node, &args, scope_idx) {
        return ctx.reshape_by_names(receiver, &args, args_node, scope_idx);
    }
    let backend = method_backend(ctx);
    let fixed = ctx.argument_shapes(Some(receiver), &args, scope_idx, args_node);
    let shapes = WithShapes { inner: &ctx.scope_shapes(scope_idx), fixed };
    let result =
        apply_method_call_for_backend(&known, receiver, &args, ctx.imports.file(), backend, &shapes);
    let shape = ctx.check(result, variable, args_node.range())??;
    Some(ctx.with_free_argument_dims(shape, &args, args_node.start_byte()))
}

/// `f` for the callee `jax.jit(f)` or `equinox.filter_jit(f)`, else `callee`.
fn unjitted<'t>(callee: Node<'t>, ctx: &ShapeCtx) -> Node<'t> {
    let inner = || {
        let function = callee.child_by_field_name("function").filter(|_| callee.kind() == "call")?;
        let resolved = resolve_call_target(ctx.text.get(function.byte_range())?, ctx.imports.at(callee.start_byte()));
        let is_jit = matches!(resolved.parts.iter().map(String::as_str).collect::<Vec<_>>()[..], ["jax", "jit"] | ["equinox", "filter_jit"]);
        find_positional_arg_node(callee.child_by_field_name("arguments").filter(|_| is_jit)?, 0)
    };
    inner().unwrap_or(callee)
}

/// Resolve a `call` node's shape.
///
/// This is the main dispatch point that handles:
/// 1. Chained method calls (e.g. `x.reshape(3,4).sum(axis=1)`)
/// 2. Free function calls (e.g. `jnp.exp(...)`)
/// 3. Layer applications
/// 4. vmap bindings and calls
/// 5. User-defined function propagation
/// 6. Known-function resolution
fn shape_of_call(node: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let call_byte = node.start_byte();
    let scope_idx = ctx.links.scope_index.lookup(call_byte)?;

    let func_node = unjitted(node.child_by_field_name("function")?, ctx);
    let args_node = node.child_by_field_name("arguments")?;

    if let Some(lambda) = called_lambda(func_node) {
        return shape_of_direct_lambda(lambda, args_node, scope_idx, ctx);
    }
    if func_node.kind() == "identifier"
        && let Some(lambda) = named_lambda(func_node, scope_idx, ctx)
    {
        return shape_of_direct_lambda(lambda, args_node, scope_idx, ctx);
    }
    if func_node.kind() == "identifier"
        && let Some(shape) = shape_of_sum(node, scope_idx, ctx)
    {
        return Some(shape);
    }
    if func_node.kind() == "identifier"
        && let Some(result) = shape_of_loop_module_call(node, func_node, args_node, scope_idx, ctx)
    {
        return result;
    }
    if func_node.kind() == "identifier"
        && ctx.text.get(func_node.byte_range()) == Some("self")
        && let Some(callee_idx) = ctx.self_call_callee(func_node, call_byte)
    {
        let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
        let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
        let name = ctx.scopes[callee_idx].function_name.clone()?;
        let call = UserCall { name: &name, display: "self".to_string(), args: &args, args_node, call_byte };
        return apply_user_function(callee_idx, call, scope_idx, ctx).flatten();
    }
    if func_node.kind() == "subscript"
        && let Some(result) = shape_of_indexed_module_call(node, func_node, args_node, scope_idx, ctx)
    {
        return result;
    }
    if func_node.kind() == "subscript"
        && let Some(shape) = shape_of_named_module_call(node, ctx)
    {
        return Some(shape);
    }

    // jax: `x.at[index].set(value)` and the other updates give an array of
    // the shape of `x`.
    if func_node.kind() == "attribute"
        && let Some(index) = func_node.child_by_field_name("object").filter(|object| object.kind() == "subscript")
        && let Some(at) = index.child_by_field_name("value").filter(|value| value.kind() == "attribute")
        && at.child_by_field_name("attribute").and_then(|name| ctx.text.get(name.byte_range())) == Some("at")
    {
        let update = ctx.text.get(func_node.child_by_field_name("attribute")?.byte_range())?;
        let array = shape_of_expression(at.child_by_field_name("object")?, ctx)?;
        return match update {
            "set" | "add" | "subtract" | "multiply" | "mul" | "divide" | "power" | "min" | "max" | "apply" => Some(array),
            // `x.at[index].get()` is `x[index]`.
            "get" => subscript_shape(index, at, array, ctx),
            _ => None,
        };
    }

    // ── Call-of-a-call ──
    // `jax.vmap(self.layer)(x)` (inline vmap, issue #35) or a layer
    // constructed and applied in one expression like `nn.Dense(64)(x)`
    // (the dominant flax style).
    if func_node.kind() == "call" {
        if let Some(shape) = shape_of_inline_vmap(func_node, args_node, scope_idx, ctx) {
            return Some(shape);
        }
        if let Some(result) = shape_of_inline_grad(func_node, args_node, scope_idx, ctx) {
            return result;
        }
        return shape_of_inline_layer(func_node, args_node, scope_idx, ctx)
            .or_else(|| shape_of_inline_module(func_node, args_node, scope_idx, ctx));
    }

    // ── Chained method calls ──
    // In tree-sitter Python, `x.reshape(3,4).sum(axis=1)` parses as a
    // single `call` node whose `function` is an `attribute` like
    // `x.reshape(3,4).sum`.  The attribute's `object` is a `call`
    // (`x.reshape(3,4)`) and its `attribute` is `sum`.
    //
    // We handle this by resolving the object (receiver) recursively,
    // then treating the outer call as a method call on that receiver.

    let mut generator = None;
    if func_node.kind() == "attribute" {
        let attr_node = func_node;
        let obj_node = attr_node.child_by_field_name("object")?;
        let method_name_node = attr_node.child_by_field_name("attribute")?;
        let method_name = method_name_node
            .utf8_text(ctx.text.as_bytes())
            .ok()?
            .to_string();
        generator = library::generator_method(obj_node, &method_name, ctx);

        if obj_node.kind() == "identifier"
            && ctx.text.get(obj_node.byte_range()) == Some("self")
            && let Some(value) = ctx.instance_field_value(&method_name, attr_node.start_byte())
        {
            return apply_instance_field(value, &method_name, args_node, call_byte, scope_idx, ctx);
        }

        // Direct self-attribute layer call: `self.conv1(x)` / `self.fc(h)`,
        // the dominant equinox/torch forward-method style. `self.<attr>`
        // resolves to a layer built in `__init__`; apply it directly (the
        // layer rule already handles its own input rank).
        if obj_node.kind() == "identifier"
            && obj_node.utf8_text(ctx.text.as_bytes()).ok()? == "self"
            && let Some(layer) = ctx
                .self_attr_layer_at(&method_name, attr_node.start_byte())
        {
            let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
            let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;


            let CallArgument::Positional { value: input } = args.first()?.clone() else {
                return None;
            };
            let application = LayerApplication {
                variable: String::new(),
                layer: format!("self.{method_name}"),
                input,
                extra_inputs: extra_layer_inputs(&args, &layer),
                kind: layer,
                range: args_node.range(),
            };
            let result = apply_layer_value(&application, &ctx.scope_shapes(scope_idx));
            return ctx.check(result, "", args_node.range()).flatten();
        }

        // Direct call of a user module held in a field: `self.blk(x)`. A field
        // that is written but not as one known module never falls back to a
        // function of the same name.
        if obj_node.kind() == "identifier"
            && obj_node.utf8_text(ctx.text.as_bytes()).ok()? == "self"
            && let Some(field) = ctx
                .submodule_at(&method_name, attr_node.start_byte())
                .map(|field| field.module.clone())
        {
            let field = field?;
            if let Field::One(Module::Imported(module)) = &field {
                // The arguments are evaluated once the callee is a class.
                imported_class(module, ctx)?;
            }
            let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
            let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
            let display = format!("self.{method_name}");
            let range = args_node.range();
            return match field {
                Field::One(module) => {
                    apply_module(&module, &display, &args, call_byte, scope_idx, range, ctx)
                }
                Field::Many(sequence) => {
                    apply_sequence_call(&sequence, &display, &args, call_byte, scope_idx, range, ctx)
                }
            };
        }

        // A method of the class of the call: `self.m(x)`, `cls.m(x)`,
        // `super().m(x)`. A `super()` receiver is never an array.
        let is_super = is_super_call(obj_node, ctx.text);
        if method_name != "__init__"
            && let Some(callee_idx) = ctx.method_callee(obj_node, is_super, &method_name, call_byte)
        {
            let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
            let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
            let display = ctx.text[func_node.byte_range()].to_string();
            let call = UserCall { name: &method_name, display, args: &args, args_node, call_byte };
            return apply_user_function(callee_idx, call, scope_idx, ctx).flatten();
        }
        if is_super {
            return None;
        }

        // flax: `self.param(name, init, shape)` makes an array of that shape.
        if method_name == "param"
            && ctx.text.get(obj_node.byte_range()) == Some("self")
            && let Some(sizes) = args_node.named_child(2).filter(|sizes| sizes.kind() == "tuple")
        {
            let value = ctx.text.get(sizes.byte_range())?.to_string();
            let size = resolve_call_arg(CallArgument::Positional { value }, sizes, scope_idx, ctx)?;
            let size = [size];
            let shape = apply_known_function(&KnownFunction::Zeros, &size, &ctx.scope_shapes(scope_idx)).ok()??;
            return Some(ctx.with_free_argument_dims(shape, &size, sizes.start_byte()));
        }

        if let Some((module, callee_idx, flax_apply)) = held_module_method(obj_node, &method_name, call_byte, ctx) {
            let args = held_module_args(args_node, flax_apply, scope_idx, ctx)?;
            let display = ctx.text.get(func_node.byte_range())?;
            let shape = apply_submodule_scope(&module, callee_idx, display, &args, call_byte, scope_idx, args_node.range(), ctx);
            // `init` gives the variables.
            return shape.filter(|_| !flax_apply || method_name == "apply");
        }

        // flax: `layer.apply(variables, x)` of a built-in layer is `layer(x)`.
        if method_name == "apply"
            && obj_node.kind() == "identifier"
            && let Some(record) = ctx.local_layer(call_byte, ctx.text.get(obj_node.byte_range())?)
        {
            let args = held_module_args(args_node, true, scope_idx, ctx)?;
            let target = ctx.text.get(obj_node.byte_range())?;
            return apply_named_layer(record, target, &args, args_node, scope_idx, ctx);
        }

        // Distinguish between:
        //   (a) Chained method call: x.reshape(3,4).sum(axis=1)
        //       where obj_node is itself a `call` node.
        //   (b) Qualified free function: jnp.reshape(x, (5,3))
        //       where obj_node is an identifier (jnp).
        //   (c) Simple method call: x.reshape(3, 4)
        //       where obj_node is an identifier (x).
        //
        // For (a), we resolve the receiver recursively.
        // For (b), we fall through to free-function resolution.
        // For (c), we dispatch to classify_method_call.

        // (a) Method call on a sub-expression we can shape:
        //       - a chained call: `x.reshape(3,4).sum(axis=1)` (obj is a call)
        //       - a self attribute: `self.A_log.astype(...)` (obj is an
        //         attribute, issue #31)
        //     Resolve the receiver recursively; if it has a shape, treat the
        //     outer call as a method call on the result.
        if matches!(obj_node.kind(), "call" | "attribute" | "parenthesized_expression" | "subscript") {
            if let Some(receiver_shape) = shape_of_expression(obj_node, ctx) {
                let receiver_name = ctx.bind_synthetic(
                    receiver_shape,
                    scope_idx,
                    obj_node.start_byte(),
                    ctx.text.get(obj_node.byte_range()).unwrap_or_default(),
                );
                let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
                let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;

                let known = classify_method_call(&method_name)?;
                return shape_of_known_method(known, &receiver_name, method_name, args, args_node, scope_idx, ctx);
            }
            // Receiver has no shape. For a `call` receiver there's nothing
            // else to try. For an `attribute` (e.g. `jax.nn` in
            // `jax.nn.softplus(x)`), fall through to free-function resolution.
            if obj_node.kind() == "call" && generator.is_none() {
                return None;
            }
        }

        // (c) Simple method call: x.reshape(3, 4)
        //     where obj_node is an identifier that is NOT an import alias.
        if obj_node.kind() == "identifier" {
            let receiver_name = obj_node
                .utf8_text(ctx.text.as_bytes())
                .ok()?
                .to_string();

            // If the receiver is an import alias (like jnp), this is a
            // qualified free function — fall through.
            if !is_imported(ctx.imports.at(obj_node.start_byte()), &receiver_name) {
                let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
                let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;

                if let Some(known) = classify_method_call(&method_name) {
                    let variable = receiver_name.clone();
                    return shape_of_known_method(known, &receiver_name, variable, args, args_node, scope_idx, ctx);
                }

                // Check if receiver is a layer — layers are called like layer(x)
                // but they use identifier func_node, not attribute. Skip here.
            }
        }

        // For (b) and remaining cases: fall through to free-function
        // resolution. The `target` string includes the full qualified name.
    }

    // ── Free function call ──
    // func_node is an identifier (e.g. `my_func`) or an attribute chain
    // (e.g. `jnp.exp`, `jax.nn.softplus`).

    let target = func_node
        .utf8_text(ctx.text.as_bytes())
        .ok()?
        .to_string();

    // Resolve arguments — but first, recursively evaluate any inline
    // expression arguments (nested calls, unary ops, etc.) so they have
    // shapes in the scope.
    let imports = ctx.imports.at(func_node.start_byte());
    let resolved = resolve_call_target(&target, imports);
    let known = generator.or_else(|| classify_known_function(&resolved));
    let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
    let args = if matches!(known, Some(KnownFunction::LaxPolynomial)) {
        let mut args = raw_args;
        if let Some((i, input)) = args.iter_mut().enumerate().find(|(_, arg)| {
            matches!(arg, CallArgument::Positional { .. })
                || matches!(arg, CallArgument::Keyword { name, .. } if name == "x")
        }) {
            *input = resolve_call_arg(input.clone(), args_node.named_child(i as u32)?, scope_idx, ctx)?;
        }
        args
    } else if matches!(
        known.as_ref().and_then(sequence_kind),
        Some(SequenceArg::Elements | SequenceArg::Operands)
    ) {
        resolve_call_args_keeping_sequences(raw_args, args_node, scope_idx, ctx)?
    } else {
        resolve_call_args(raw_args, args_node, scope_idx, ctx)?
    };

    // 1. Layer check
    if let Some(record) = ctx.local_layer(call_byte, &target) {
        return apply_named_layer(record, &target, &args, args_node, scope_idx, ctx);
    }

    // 2. vmap-target check
    if let Some(info) = ctx.vmap_target(&target, args_node) {
        if info.wrapped.starts_with("lambda") {
            return vmap_target_lambda(info.site, args_node, scope_idx, ctx);
        }
        let result = apply_vmap_call(&info, &args, scope_idx, ctx);
        if let Some(shape) = ctx.check(result, target, args_node.range())? {
            return Some(shape);
        }
        if let Some((module, axes)) = vmapped_module(info.site, ctx) {
            return apply_vmapped_submodule(&module, &info.wrapped, &args, &axes, scope_idx, args_node, ctx);
        }
        let axes = [(info.in_axes, info.out_axes)];
        return vmapped_user_function(&info.wrapped, info.site, &axes, &args, scope_idx, args_node, ctx);
    }

    // 2b. `jax.lax.map(f, xs)` — maps `f` over the leading axis of `xs`,
    // exactly like `vmap(f)(xs)` with `in_axes=out_axes=0`. Handled here
    // (rather than through `apply_known_function`) because resolving `f`
    // needs the callee's `FunctionShapeScope`/self-attr-layer machinery.
    {
        if matches!(known.as_ref(), Some(KnownFunction::LaxMap)) {
            if let Some(lambda) = lambda_argument(args_node, 0)
                && matches!(args.first(), Some(CallArgument::Positional { .. }))
            {
                return map_lambda(lambda, args_node, &args[1..], scope_idx, ctx);
            }
            let callable = positional_values(&args).next()?.to_string();
            let rest: Vec<CallArgument> = args.iter().skip(1).cloned().collect();
            if let Some(attr) = callable.strip_prefix("self.")
                && let Some(layer) = ctx.self_attr_layer_at(attr, call_byte)
            {
                return apply_inline_vmap_layer(
                    (&callable, &layer),
                    &rest,
                    InAxes::all(0),
                    0,
                    scope_idx,
                    args_node.range(),
                    ctx,
                );
            }
            if let Some(attr) = callable.strip_prefix("self.")
                && let Some(field) = ctx
                    .submodule_at(attr, call_byte)
                    .map(|field| field.module.clone())
            {
                let Some(Field::One(Module::Local(module))) = field else {
                    return None;
                };
                return apply_vmapped_submodule(&module, &callable, &rest, &[(InAxes::all(0), 0)], scope_idx, args_node, ctx);
            }
            if !callable.contains('.') {
                if bound_in_expression(args_node, &callable, ctx.text) {
                    return None;
                }
                let info = VmapInfo {
                    wrapped: callable,
                    in_axes: InAxes::all(0),
                    out_axes: 0,
                    site: call_byte,
                };
                let result = apply_vmap_call(&info, &rest, scope_idx, ctx);
                return ctx.check(result, "", args_node.range()).flatten();
            }
            return None;
        }
    }

    if matches!(known, Some(KnownFunction::LaxCond | KnownFunction::LaxSwitch)) {
        return lax_branches(matches!(known, Some(KnownFunction::LaxSwitch)), args_node, scope_idx, ctx);
    }

    // 3. User-defined function propagation.
    if !target.contains('.')
        && !bound_in_expression(args_node, &target, ctx.text)
        && let Some(callee_idx) = find_callee_scope(&target, call_byte, ctx.links, ctx.scopes)
    {
        let call = UserCall {
            name: &target,
            display: target.clone(),
            args: &args,
            args_node,
            call_byte,
        };
        if let Some(result) = apply_user_function(callee_idx, call, scope_idx, ctx) {
            return result;
        }
    }

    // 4. vmap *recording* (e.g. `vf = jax.vmap(f)`)
    if matches!(known.as_ref(), Some(KnownFunction::Vmap))
        && let Some(_info) = parse_vmap_call(&args, call_byte, is_filter_vmap(&resolved)) {
            // propagate_calls records the vmap binding, so there is no shape here.
            return None;
        }

    // 5. Known-function check
    if let Some(known) = known {
        if matches!(known, KnownFunction::BroadcastArrays)
            || (matches!(known, KnownFunction::AtLeast1D | KnownFunction::AtLeast2D | KnownFunction::AtLeast3D)
                && args.len() > 1)
        {
            return None;
        }
        // Functions that consume a sequence must see every element: the
        // homogeneous-tuple approximation used for scan carries would
        // collapse `(x, x)` into one operand. Share this rule across backends.
        let args = match sequence_kind(&known) {
            Some(SequenceArg::Elements) => resolve_stack_args(args_node, scope_idx, ctx)?,
            Some(SequenceArg::Operands) if resolved.parts.first().map(String::as_str) == Some("torch") => resolve_einsum_args(args, args_node, scope_idx, ctx)?,
            Some(SequenceArg::Opaque) if first_arg_is_tuple(args_node) => return None,
            _ => args,
        };
        let args = match known {
            KnownFunction::Library(_) | KnownFunction::Sampler { .. } | KnownFunction::Append | KnownFunction::Arange => {
                library::library_args(&known, args, args_node, scope_idx, ctx)?
            }
            KnownFunction::Clamp => without_scalar_bounds(args, args_node, true, ctx),
            KnownFunction::Linspace | KnownFunction::Logspace | KnownFunction::TorchLinspace => {
                with_scalar_operands(args, args_node, 2, &["start", "stop", "end"], ctx)
            }
            KnownFunction::Array | KnownFunction::AsArray => with_scalar_operands(args, args_node, 1, &["object", "a", "data"], ctx),
            KnownFunction::Where => {
                with_scalar_operands(args, args_node, 3, &["condition", "x", "y", "input", "other"], ctx)
            }
            _ => args,
        };
        let args = with_size_names(&known, false, args, args_node, scope_idx, ctx)?;
        if ctx.infers_from_dim_name(&known, args_node, &args, scope_idx) {
            let Some((CallArgument::Positional { value }, sizes)) = args.split_first() else {
                return None;
            };
            return ctx.reshape_by_names(value, sizes, args_node, scope_idx);
        }
        if matches!(known, KnownFunction::Pad | KnownFunction::NumpyPad) && !pad_widths_proven(args_node, scope_idx, ctx) {
            return None;
        }
        let fixed = ctx.argument_shapes(None, &args, scope_idx, args_node);
        let result = apply_known_function(&known, &args, &WithShapes { inner: &ctx.scope_shapes(scope_idx), fixed });
        return match result {
            Ok(Some(shape)) => Some(ctx.with_free_argument_dims(shape, &args, args_node.start_byte())),
            Ok(None) => None,
            Err(message) => {
                // `jax.lax.dot_general` is classified as `KnownFunction::Matmul`
                // but is only *approximated* as matmul (see `llm.txt`); a
                // mismatch here may be a false positive from that
                // approximation rather than a real shape bug. Real
                // `matmul`/`dot` calls (also `KnownFunction::Matmul`) don't
                // resolve to a `dot_general` target, so they stay `Mismatch`.
                let error = if resolved.parts.last().map(String::as_str) == Some("dot_general") {
                    ShapeError::approximation(target, message, args_node.range())
                } else {
                    ShapeError::mismatch(target, message, args_node.range())
                };
                if joins_variadic_shape(&known, &args, &ctx.scope_shapes(scope_idx)) {
                    ctx.push_error(error);
                } else {
                    ctx.report(error);
                }
                None
            }
        };
    }

    // 6. Elementwise / activation fallback (not in classify_known_function)
    //
    // Functions like jnp.exp, jnp.sin, jax.nn.relu, jax.nn.softplus, etc.
    // are shape-preserving (they return the input array's shape unchanged).
    // They're not in `classify_known_function` to avoid bloating the enum,
    // but we handle them here with a simple shape-preserving rule.
    if is_shape_preserving_call(&resolved) {
        if is_binary_elementwise_call(&resolved) {
            return binary_call_shape(node, &args, args_node, scope_idx, ctx);
        }
        let Some(CallArgument::Positional { value }) = args.first() else {
            return None;
        };
        return ctx
            .resolve_shape(value, scope_idx)
            .or_else(|| is_scalar_expr(node, ctx, &mut Vec::new()).then(Vec::new));
    }

    // 7. Cross-file user-defined function propagation. Same-file helpers are
    // handled in step 3 above; this extends the same bind-and-substitute
    // logic to helpers imported from another file on disk, e.g.
    // `from mylib.helpers import project` then `y = project(x)`. Tried last
    // (after known-function/elementwise) so the common case — calls into
    // jax/numpy/torch, which never resolve on disk — doesn't pay for a
    // filesystem walk on every call.
    if let Some(result) = apply_imported_user_function(
        &target,
        &args,
        &ctx.scope_shapes(scope_idx),
        imports,
        ctx.search_roots,
        ctx.read_file,
        ctx.max_depth,
        ctx.cache,
        &|value| ctx.int_argument(value, call_byte),
    ) {
        return ctx.check(result, target, args_node.range()).flatten();
    }

    None
}

/// `jax.lax.cond(pred, true_fun, false_fun, *operands)` and
/// `jax.lax.switch(index, [branches], *operands)`: the one shape that every
/// branch gives on the operands. A keyword, a splat, or branches that are no
/// list literal give nothing.
fn lax_branches(switch: bool, args_node: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let mut cursor = args_node.walk();
    let nodes: Vec<Node> = args_node.named_children(&mut cursor).filter(|arg| arg.kind() != "comment").collect();
    if nodes.iter().any(|arg| matches!(arg.kind(), "keyword_argument" | "list_splat" | "dictionary_splat")) {
        return None;
    }
    let (branches, operands) = if switch {
        let list = match *nodes.get(1)? {
            name if name.kind() == "identifier" => switch_branches_name(name, ctx)?,
            list => list,
        };
        if !matches!(list.kind(), "list" | "tuple") {
            return None;
        }
        let mut cursor = list.walk();
        let branches: Vec<Node> = list.named_children(&mut cursor).filter(|arg| arg.kind() != "comment").collect();
        (branches, &nodes[2..])
    } else {
        (nodes.get(1..3)?.to_vec(), nodes.get(3..)?)
    };
    let mut shape: Option<Vec<String>> = None;
    for branch in &branches {
        let output = branch_output(*branch, operands, scope_idx, ctx)?;
        if shape.as_ref().is_some_and(|shape| *shape != output) {
            return None;
        }
        shape = Some(output);
    }
    shape
}

/// The literal of `branches = [f, g]` for `lax.switch(i, branches, x)`: the one
/// binding of the name, which the scope reads only as the branches of a
/// `lax.switch`, so no statement changes the list.
fn switch_branches_name<'t>(name: Node<'t>, ctx: &ShapeCtx) -> Option<Node<'t>> {
    let text = ctx.text.get(name.byte_range())?;
    let (owner, NameBinding::Values(values)) = nearest_binding(name, text, ctx) else {
        return None;
    };
    let [list] = values[..] else {
        return None;
    };
    let target = list.parent().filter(|parent| parent.kind() == "assignment")?.child_by_field_name("left")?;
    let mut uses = Vec::new();
    collect_identifiers(owner, text, ctx.text, &mut uses);
    let read_by_switch = |use_: &Node| {
        let Some(call) = use_.parent().filter(|args| args.kind() == "argument_list").and_then(|args| args.parent()) else {
            return false;
        };
        let function = call.child_by_field_name("function").and_then(|function| ctx.text.get(function.byte_range()));
        let resolved = function.map(|function| resolve_call_target(function, ctx.imports.at(call.start_byte())));
        matches!(resolved.as_ref().and_then(classify_known_function), Some(KnownFunction::LaxSwitch))
            && call.child_by_field_name("arguments").and_then(|args| find_positional_arg_node(args, 1)).is_some_and(|at| at.id() == use_.id())
    };
    uses.iter().all(|use_| use_.id() == target.id() || read_by_switch(use_)).then_some(list)
}

fn collect_identifiers<'t>(node: Node<'t>, name: &str, text: &str, out: &mut Vec<Node<'t>>) {
    if node.kind() == "identifier" && text.get(node.byte_range()) == Some(name) {
        out.push(node);
        return;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_identifiers(child, name, text, out);
    }
}

/// The return of one branch of `lax.cond` or `lax.switch` on `operands`: a
/// lambda, a function of this file, or an elementwise function of one array.
fn branch_output(branch: Node, operands: &[Node], scope_idx: usize, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    if branch.kind() == "lambda" {
        return shape_of_lambda_call(branch, operands, scope_idx, ctx);
    }
    let name = ctx.text.get(branch.byte_range())?;
    if branch.kind() == "identifier" {
        if let Some(lambda) = named_lambda(branch, scope_idx, ctx) {
            return shape_of_lambda_call(lambda, operands, scope_idx, ctx);
        }
        if bound_in_expression(branch, name, ctx.text) {
            return None;
        }
        let call_byte = branch.start_byte();
        let callee_idx = find_callee_scope(name, call_byte, ctx.links, ctx.scopes)?;
        let mut args = Vec::with_capacity(operands.len());
        for operand in operands {
            let value = ctx.text.get(operand.byte_range())?.to_string();
            args.push(resolve_call_arg(CallArgument::Positional { value }, *operand, scope_idx, ctx)?);
        }
        let args_node = branch.parent()?;
        let call = UserCall { name, display: name.to_string(), args: &args, args_node, call_byte };
        return apply_user_function(callee_idx, call, scope_idx, ctx).flatten();
    }
    let resolved = resolve_call_target(name, ctx.imports.at(branch.start_byte()));
    let [operand] = operands else {
        return None;
    };
    let elementwise = branch.kind() == "attribute"
        && classify_known_function(&resolved).is_none()
        && is_shape_preserving_call(&resolved)
        && !is_binary_elementwise_call(&resolved);
    if !elementwise || is_tuple_value(*operand, scope_idx, ctx) {
        return None;
    }
    shape_of_expression(*operand, ctx)
}

/// `jnp.maximum(a, b)` and the other two-operand elementwise functions
/// broadcast their operands, and a Python scalar broadcasts against anything.
/// A mismatch, a third positional argument, or an operand passed by keyword
/// stays unknown.
fn binary_call_shape(
    node: Node,
    args: &[CallArgument],
    args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let mut operands = args.iter().take_while(|arg| matches!(arg, CallArgument::Positional { .. }));
    let (Some(CallArgument::Positional { value: left }), Some(CallArgument::Positional { value: right }), None) =
        (operands.next(), operands.next(), operands.next())
    else {
        return None;
    };
    let operand = |value: &String, index: u32| {
        match ctx.resolve_shape(value, scope_idx) {
            Some(shape) => Some(Some(shape)),
            None => is_scalar_expr(args_node.named_child(index)?, ctx, &mut Vec::new()).then_some(None),
        }
    };
    match (operand(left, 0)?, operand(right, 1)?) {
        (Some(left), Some(right)) => apply_elementwise_shape(&left, &right, BinaryOp::Add).ok()?,
        (Some(shape), None) | (None, Some(shape)) => Some(shape),
        (None, None) => is_scalar_expr(node, ctx, &mut Vec::new()).then(Vec::new),
    }
}

/// The first `positions` positional arguments and the `keywords` arguments
/// of a call, as `0` when they are provable scalars.
fn with_scalar_operands(
    args: Vec<CallArgument>,
    args_node: Node,
    positions: usize,
    keywords: &[&str],
    ctx: &ShapeCtx,
) -> Vec<CallArgument> {
    let mut positional = 0usize;
    args.into_iter()
        .enumerate()
        .map(|(i, arg)| {
            let value_node = match &arg {
                CallArgument::Positional { .. } => {
                    positional += 1;
                    if positional > positions {
                        return arg;
                    }
                    args_node.named_child(i as u32)
                }
                CallArgument::Keyword { name, .. } if keywords.contains(&name.as_str()) => {
                    args_node.named_child(i as u32).and_then(|n| n.child_by_field_name("value"))
                }
                CallArgument::Keyword { .. } => return arg,
            };
            if !value_node.is_some_and(|n| is_scalar_expr(n, ctx, &mut Vec::new())) {
                return arg;
            }
            match arg {
                CallArgument::Positional { .. } => CallArgument::Positional { value: "0".to_string() },
                CallArgument::Keyword { name, .. } => CallArgument::Keyword { name, value: "0".to_string() },
            }
        })
        .collect()
}

/// Removes the `clip` / `clamp` bounds that are `None` or provable scalars,
/// which never change the input's shape. `skip_input` keeps the first
/// positional argument, the array being clipped, in a free-function call.
fn without_scalar_bounds(
    args: Vec<CallArgument>,
    args_node: Node,
    skip_input: bool,
    ctx: &ShapeCtx,
) -> Vec<CallArgument> {
    let mut seen_positional = false;
    args.into_iter()
        .enumerate()
        .filter(|(i, arg)| {
            let value_node = match arg {
                CallArgument::Positional { .. } => {
                    let is_input = skip_input && !seen_positional;
                    seen_positional = true;
                    if is_input {
                        return true;
                    }
                    args_node.named_child(*i as u32)
                }
                CallArgument::Keyword { name, .. }
                    if matches!(name.as_str(), "min" | "max" | "a_min" | "a_max") =>
                {
                    args_node
                        .named_child(*i as u32)
                        .and_then(|n| n.child_by_field_name("value"))
                }
                CallArgument::Keyword { .. } => return true,
            };
            !value_node.is_some_and(|n| {
                n.kind() == "none" || is_scalar_expr(n, ctx, &mut Vec::new())
            })
        })
        .map(|(_, arg)| arg)
        .collect()
}

/// The names that `node` reads as values: no keyword of an argument and no
/// attribute after a dot.
fn insert_value_names(node: Node, text: &str, out: &mut HashSet<String>) {
    if node.kind() == "identifier" {
        let parent = node.parent();
        let field = |kind: &str, name: &str| {
            parent.is_some_and(|p| p.kind() == kind && p.child_by_field_name(name).is_some_and(|c| c.id() == node.id()))
        };
        if !field("keyword_argument", "name") && !field("attribute", "attribute") {
            out.insert(text[node.byte_range()].to_string());
        }
        return;
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        insert_value_names(child, text, out);
    }
}

fn has_internal_name(text: &str) -> bool {
    text.contains("__synth_") || text.contains("__ellipsis")
}

/// Replace each `__synth_N` in `text` with the source text it stands for.
/// `None` when an internal name has no source text.
fn restore_synthetic_text(text: &str, sources: &HashMap<String, String>) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("__synth_") {
        out.push_str(&rest[..start]);
        let tail = &rest[start..];
        let digits = tail["__synth_".len()..]
            .bytes()
            .take_while(u8::is_ascii_digit)
            .count();
        let end = "__synth_".len() + digits;
        out.push_str(sources.get(&tail[..end])?);
        rest = &tail[end..];
    }
    out.push_str(rest);
    (!out.contains("__ellipsis")).then_some(out)
}

/// Remove internal names from the messages of `errors`. An error whose
/// message cannot be restored is dropped: a garbled message is worse than
/// none.
fn scrub_internal_names(errors: &mut Vec<ShapeError>, sources: &HashMap<String, String>) {
    errors.retain_mut(|error| {
        let restore = |text: &mut String| -> bool {
            if !has_internal_name(text) {
                return true;
            }
            restore_synthetic_text(text, sources).map(|t| *text = t).is_some()
        };
        restore(&mut error.variable)
            && restore(&mut error.message)
            && error.related.as_mut().is_none_or(|(_, m)| restore(m))
    });
}

/// Put the source text of an inline expression where an application names it
/// by a synthetic name, so the name does not depend on the order of the pass.
fn scrub_applications(applications: &mut [LayerApplication], sources: &HashMap<String, String>) {
    for application in applications {
        for input in std::iter::once(&mut application.input).chain(&mut application.extra_inputs) {
            if has_internal_name(input)
                && let Some(restored) = restore_synthetic_text(input, sources)
            {
                *input = restored;
            }
        }
    }
}

/// The dimension an integer expression stands for when it is built from
/// integer literals, names unpacked from `x.shape`, other plain integer
/// names, and `*`, `//`, `+`, `-`. `None` for anything else.
fn scalar_dim_expr(node: Node, scope_idx: usize, ctx: &ShapeCtx) -> Option<String> {
    let text = ctx.text.get(node.byte_range())?;
    match node.kind() {
        "integer" => Some(text.to_string()),
        "unary_operator" => {
            let literal: String = text.split_whitespace().collect();
            if literal.starts_with('-') && literal[1..].bytes().all(|b| b.is_ascii_digit()) {
                return Some(literal);
            }
            let value = scalar_dim_expr(node.child_by_field_name("argument").filter(|_| literal.starts_with('-'))?, scope_idx, ctx)?;
            Some(value.parse::<i64>().ok()?.checked_neg()?.to_string())
        }
        "identifier" => ctx
            .scalar_dims
            .get(&(scope_idx, text.to_string()))
            .or_else(|| {
                let key = (scope_idx, text.to_string());
                let value = ctx.call_defaults.get(&key)?;
                if !ctx.param_args.contains_key(&key) {
                    ctx.default_read.set(true);
                }
                Some(value)
            })
            .map(|dim| ctx.shape_dim(dim, node))
            .or_else(|| integer_constant(node, text, ctx))
            .or_else(|| integer_parameter(node, text, ctx)),
        "parenthesized_expression" => scalar_dim_expr(node.named_child(0)?, scope_idx, ctx),
        "subscript" | "call" => shape_index_dim(node, scope_idx, ctx).map(|dim| ctx.shape_dim(&dim, node)),
        // `self.heads` is a name of a size, like in an argument on its own.
        "attribute" => {
            let plain = |field: &str| node.child_by_field_name(field).is_some_and(|n| n.kind() == "identifier");
            (text.starts_with("self.") && plain("object") && plain("attribute")).then(|| text.to_string())
        }
        "binary_operator" => {
            let op = ctx.text.get(node.child_by_field_name("operator")?.byte_range())?;
            if !matches!(op, "*" | "//" | "+" | "-") {
                return None;
            }
            let left = scalar_dim_expr(node.child_by_field_name("left")?, scope_idx, ctx)?;
            let right = scalar_dim_expr(node.child_by_field_name("right")?, scope_idx, ctx)?;
            if [&left, &right].into_iter().any(|side| side == UNKNOWN_DIM) {
                return Some(UNKNOWN_DIM.to_string());
            }
            let folded = fold_integers(&format!("({left}){op}({right})")).map(|value| value.to_string());
            folded.or_else(|| match (op, left.parse::<isize>(), right.parse::<isize>()) {
                // `2 * (d // 2)` is not `2*d//2`.
                ("*", ..) if left.contains("//") || right.contains("//") => {
                    Some(format!("{}*{}", operand_text(&left), operand_text(&right)))
                }
                ("*", ..) => Some(multiply_dim(&left, &right)),
                ("//", _, Ok(1)) => Some(left),
                ("//", ..) => Some(format!("{}//{}", operand_text(&left), operand_text(&right))),
                ("+", _, Ok(amount)) => Some(add_to_dim(&left, amount)),
                ("+", Ok(amount), _) => Some(add_to_dim(&right, amount)),
                ("+", ..) => Some(format!("{left}+{right}")),
                (_, _, Ok(amount)) => Some(add_to_dim(&left, amount.checked_neg()?)),
                _ => Some(format!("{left}-{}", factor_text(&right))),
            })
        }
        _ => None,
    }
}

/// The dim that `x.shape[i]`, `len(x)`, or the torch form `x.size(i)`, reads, for a name
/// `x` with a shape of a known rank and an integer literal `i`.
fn shape_index_dim(node: Node, scope_idx: usize, ctx: &ShapeCtx) -> Option<String> {
    let text = |node: Node| ctx.text.get(node.byte_range());
    if is_builtin_call(node, "len", ctx) {
        let object = node.child_by_field_name("arguments")?.named_child(0).filter(|object| object.kind() == "identifier")?;
        let shape = ctx.resolve_shape(text(object)?, scope_idx)?;
        return shape.first().filter(|dim| !is_variadic_dim(dim)).cloned();
    }
    let (owner, attribute, index) = match node.kind() {
        "subscript" => (node.child_by_field_name("value")?, "shape", node.child_by_field_name("subscript")?),
        _ => {
            let arguments = node.child_by_field_name("arguments")?;
            (node.child_by_field_name("function")?, "size", arguments.named_child(0).filter(|_| arguments.named_child_count() == 1)?)
        }
    };
    let object = owner.child_by_field_name("object").filter(|object| matches!(object.kind(), "identifier" | "attribute"))?;
    if owner.kind() != "attribute" || text(owner.child_by_field_name("attribute")?)? != attribute {
        return None;
    }
    let shape = match object.kind() {
        "identifier" => ctx.resolve_shape(text(object)?, scope_idx)?,
        _ => match ctx.tree_leaf(object) {
            Some(shape) => shape,
            None => known_field_shape(object.child_by_field_name("object")?, text(object.child_by_field_name("attribute")?)?, ctx)?,
        },
    };
    let index: isize = text(index)?.split_whitespace().collect::<String>().parse().ok()?;
    let at = if index < 0 { shape.len().checked_sub(index.unsigned_abs())? } else { index as usize };
    shape.get(at).filter(|_| !shape.iter().any(|dim| is_variadic_dim(dim))).cloned()
}

/// The integer a name stands for when every binding of it, in the scope that
/// owns it, is a plain assignment of the same integer: a decimal literal, or an
/// expression of literals and such names. Whatever the call time, the name
/// then holds that integer.
fn integer_constant(at: Node, name: &str, ctx: &ShapeCtx) -> Option<String> {
    // An annotation that uses the name as a dim means a size that is not the
    // value of this name: `x: Float[Array, "D 3"]` next to `D = 64`.
    if !ctx.int_names.contains(name) || ctx.is_annotation_symbol(name) {
        return None;
    }
    literal_constant(at, name, ctx)
}

/// The name of an `int` parameter that the body never binds again: its value
/// is free, and the name stands for it.
fn integer_parameter(at: Node, name: &str, ctx: &ShapeCtx) -> Option<String> {
    // The cheap test first: the scope has this parameter with `: int`.
    let scope_idx = ctx.links.scope_index.lookup(at.start_byte())?;
    let function = ctx.scope_function_nodes[scope_idx]?;
    if !ctx.scopes[scope_idx].all_params.iter().any(|param| param == name) || !has_int_annotation(function, name, ctx.text) {
        return None;
    }
    let (owner, NameBinding::Values(values)) = nearest_binding(at, name, ctx) else {
        return None;
    };
    let parameter = owner.kind() == "function_definition" && values.is_empty() && has_int_annotation(owner, name, ctx.text);
    (parameter && !ctx.is_annotation_symbol(name)).then(|| name.to_string())
}

/// The names that one constant can go through: `n = a * 2`, `a = b + 1`, ...
const MAX_CONSTANT_CHAIN: usize = 8;

fn literal_constant(at: Node, name: &str, ctx: &ShapeCtx) -> Option<String> {
    constant_through(at, name, MAX_CONSTANT_CHAIN, ctx)
}

fn constant_through(at: Node, name: &str, chain: usize, ctx: &ShapeCtx) -> Option<String> {
    let mut up = at.parent();
    let mut owner = None;
    while let Some(node) = up {
        match node.kind() {
            "lambda" | "list_comprehension" | "set_comprehension" | "dictionary_comprehension"
            | "generator_expression" => {
                if inner_scope_binds(node, name, ctx.text) {
                    return None;
                }
            }
            "function_definition" | "class_definition" | "module" => {
                owner = Some(node.id());
                break;
            }
            _ => {}
        }
        up = node.parent();
    }
    let key = (owner?, name.to_string(), chain);
    if let Some(known) = ctx.int_consts.borrow().get(&key) {
        return known.clone();
    }
    let found = integer_literal_of(at, name, chain, ctx);
    ctx.int_consts.borrow_mut().insert(key, found.clone());
    found
}

/// The value of an expression of integers and constant names.
fn constant_value(node: Node, chain: usize, ctx: &ShapeCtx) -> Option<i64> {
    let text = ctx.text.get(node.byte_range())?;
    let part = |field: &str| constant_value(node.child_by_field_name(field)?, chain, ctx);
    match node.kind() {
        "integer" => text.parse().ok(),
        "parenthesized_expression" => constant_value(node.named_child(0)?, chain, ctx),
        "identifier" => constant_through(node, text, chain.checked_sub(1)?, ctx)?.parse().ok(),
        "binary_operator" => {
            let (left, right) = (part("left")?, part("right")?);
            match ctx.text.get(node.child_by_field_name("operator")?.byte_range())? {
                "+" => left.checked_add(right),
                "-" => left.checked_sub(right),
                "*" => left.checked_mul(right),
                "//" if right > 0 => Some(left.div_euclid(right)),
                "**" => left.checked_pow(right.try_into().ok()?),
                _ => None,
            }
        }
        _ => None,
    }
}

fn integer_literal_of(at: Node, name: &str, chain: usize, ctx: &ShapeCtx) -> Option<String> {
    let (owner, NameBinding::Values(values)) = nearest_binding(at, name, ctx) else {
        return None;
    };
    if owner.kind() == "function_definition"
        && function_scope(owner, ctx)
            .is_none_or(|idx| ctx.scopes[idx].all_params.iter().any(|p| p == name))
    {
        return None;
    }
    let mut literal: Option<i64> = None;
    for value in values {
        let plain = value.parent().is_some_and(|p| {
            p.kind() == "assignment"
                && p.child_by_field_name("type")
                    .is_none_or(|t| ctx.text.get(t.byte_range()) == Some("int"))
        });
        let value = constant_value(value, chain, ctx).filter(|value| plain && *value >= 0)?;
        if *literal.get_or_insert(value) != value {
            return None;
        }
    }
    literal.map(|value| value.to_string())
}

/// A call argument that is an integer expression, or a tuple or list of
/// them, written with real dimensions. `None` when it is not one, or when
/// writing it with real dimensions changes nothing.
fn dim_list_text(node: Node, scope_idx: usize, ctx: &ShapeCtx) -> Option<String> {
    let source = ctx.text.get(node.byte_range())?;
    if ctx.scalar_dims.is_empty() && ctx.call_defaults.is_empty() && ctx.int_names.is_empty() && !source.contains(".shape[") && !source.contains(".size(") && !source.contains("len(") {
        return None;
    }
    if !matches!(node.kind(), "tuple" | "list") {
        // An argument that is not proven an integer can be a tuple.
        let open = ctx.call_defaults.get(&(scope_idx, source.to_string())).is_some_and(|value| has_mark(value));
        return scalar_dim_expr(node, scope_idx, ctx).filter(|dim| !open && dim != source);
    }
    let mut cursor = node.walk();
    let elements: Vec<Node> = node.named_children(&mut cursor).collect();
    if elements.len() > MAX_RANK {
        return None;
    }
    let resolved: Vec<Option<String>> = elements
        .iter()
        .map(|element| match element.kind() {
            // The `(before, after)` pairs of `np.pad`.
            "tuple" | "list" => dim_list_text(*element, scope_idx, ctx),
            _ => scalar_dim_expr(*element, scope_idx, ctx),
        })
        .collect();
    let written = |element: &Node| ctx.text.get(element.byte_range());
    if !elements
        .iter()
        .zip(&resolved)
        .any(|(element, dim)| dim.as_deref().is_some_and(|d| Some(d) != written(element)))
    {
        return None;
    }
    let dims = elements
        .iter()
        .zip(resolved)
        .map(|(element, dim)| dim.or_else(|| written(element).map(str::to_string)))
        .collect::<Option<Vec<_>>>()?;
    let text = format!("({}{})", dims.join(", "), if dims.len() == 1 { "," } else { "" });
    let squeeze = |t: &str| t.split_whitespace().collect::<String>();
    (squeeze(&text) != squeeze(source)).then_some(text)
}

/// The dims of a tuple or a list, or of `x.shape`, or of a sum of them, and
/// whether the value is a list. A dim of a variable rank gives `None`, as does
/// a sum of a tuple and a list, which Python refuses.
fn sequence_sum(node: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<(bool, Vec<String>)> {
    match node.kind() {
        "parenthesized_expression" => sequence_sum(node.named_child(0)?, scope_idx, ctx),
        "tuple" | "list" => {
            let source = ctx.text.get(node.byte_range())?;
            let text = dim_list_text(node, scope_idx, ctx).unwrap_or_else(|| source.to_string());
            let dims = if text == "()" || text == "[]" { Vec::new() } else { parse_shape_value(&text)? };
            Some((node.kind() == "list", dims))
        }
        "attribute" if ctx.text.get(node.child_by_field_name("attribute")?.byte_range())? == "shape" => {
            let dims = shape_of_expression(node.child_by_field_name("object")?, ctx)?;
            let dims_of = |dim: &String| ctx.shape_dim(dim, node);
            (!dims.iter().any(|dim| is_variadic_dim(dim))).then(|| (false, dims.iter().map(dims_of).collect()))
        }
        "binary_operator" => {
            let (left, right) = (node.child_by_field_name("left")?, node.child_by_field_name("right")?);
            if find_binary_op_text(node, &left, &right, ctx.text)? != "+" {
                return None;
            }
            let (list, mut dims) = sequence_sum(left, scope_idx, ctx)?;
            let (right_list, right_dims) = sequence_sum(right, scope_idx, ctx)?;
            dims.extend(right_dims);
            (list == right_list && dims.len() <= MAX_RANK).then_some((list, dims))
        }
        _ => None,
    }
}

/// `args` of a call of `known` (a method call when `method`) in which the one
/// argument that gives the whole size, such as `s` in `jnp.zeros(s)`,
/// `x.reshape(s)`, or `torch.zeros(s)`, is written as a size when it is a
/// plain name: `(n,)` for a name that the scope proves an integer, and the
/// tuple or list that is the one binding of the name. `None` for any other
/// name, whose rank is not known.
fn with_size_names(
    known: &KnownFunction,
    method: bool,
    mut args: Vec<CallArgument>,
    at: Node,
    scope_idx: usize,
    ctx: &ShapeCtx,
) -> Option<Vec<CallArgument>> {
    let positional: Vec<usize> = (0..args.len())
        .filter(|&i| matches!(args[i], CallArgument::Positional { .. }))
        .collect();
    let only = |skip: usize| (positional.len() == skip + 1).then(|| positional[skip]);
    let positional_size = match (known, method) {
        (KnownFunction::Zeros | KnownFunction::Ones | KnownFunction::Full | KnownFunction::Empty, false) => {
            positional.first().copied().filter(|&i| i == 0)
        }
        (KnownFunction::TorchSizeConstructor | KnownFunction::Randperm, false) | (KnownFunction::NewSizeConstructor, true) => {
            only(0)
        }
        (KnownFunction::Sampler { at, spread: false, .. }, false) => positional.get(*at).copied(),
        (KnownFunction::Library(rule), false) => rule.size_at(positional.len()).and_then(|at| positional.get(at).copied()),
        (KnownFunction::Reshape | KnownFunction::BroadcastTo, false) => only(1),
        (KnownFunction::Reshape | KnownFunction::BroadcastTo, true) => only(0),
        (KnownFunction::LaxDynamicSlice, false) => positional.get(2).copied(),
        _ => return Some(args),
    };
    // `slice_sizes` is a sequence: an integer there is no size of rank 1.
    let sequence_only = matches!(known, KnownFunction::LaxDynamicSlice);
    let keyword = args.iter().position(|arg| {
        matches!(arg, CallArgument::Keyword { name, .. } if matches!(name.as_str(), "size" | "newshape" | "slice_sizes")
            || (name == "shape" && !matches!(known, KnownFunction::Sampler { numpy: true, .. })))
    });
    let Some(index) = keyword.or(positional_size) else {
        return Some(args);
    };
    let (CallArgument::Positional { value } | CallArgument::Keyword { value, .. }) = &mut args[index];
    let is_name = value.starts_with(|c: char| c.is_alphabetic() || c == '_')
        && value.chars().all(|c| c.is_alphanumeric() || c == '_')
        && !has_mark(value);
    let no_size = value == "None" && matches!(known, KnownFunction::Sampler { .. } | KnownFunction::Library(_));
    if !is_name || no_size {
        return Some(args);
    }
    // An integer expression that stands for a dim (`x.shape[1]`, or a name
    // from `a, b = x.shape`) is written as that dim, which is no variable.
    let written = at.named_child(index as u32).and_then(|node| match node.kind() {
        "keyword_argument" => node.child_by_field_name("value"),
        _ => Some(node),
    });
    if !sequence_only && written.and_then(|node| scalar_dim_expr(node, scope_idx, ctx)).as_deref() == Some(value.as_str()) {
        *value = format!("({value},)");
        return Some(args);
    }
    if !sequence_only && name_is_integer(at, value, ctx, &mut Vec::new()) {
        *value = format!("({value},)");
        return Some(args);
    }
    let NameBinding::Values(values) = nearest_binding(at, value, ctx).1 else {
        return None;
    };
    let [literal] = values[..] else {
        return None;
    };
    let scope = ctx.links.scope_index.lookup(literal.start_byte());
    let is_param = scope.is_some_and(|scope| ctx.scopes[scope].all_params.contains(value));
    if is_param || !matches!(literal.kind(), "tuple" | "list") {
        return None;
    }
    let source = ctx.text.get(literal.byte_range())?;
    *value = dim_list_text(literal, scope_idx, ctx).unwrap_or_else(|| source.to_string());
    Some(args)
}

/// Whether each width of `np.pad(x, pad_width)` is an integer literal or a dim
/// that the analysis proves. Any other name may be a local with the name of a
/// dim, or a pair.
fn pad_widths_proven(args_node: Node, scope_idx: usize, ctx: &ShapeCtx) -> bool {
    fn proven(node: Node, scope_idx: usize, ctx: &ShapeCtx) -> bool {
        match node.kind() {
            "tuple" | "list" | "parenthesized_expression" => {
                let mut cursor = node.walk();
                node.named_children(&mut cursor).all(|item| proven(item, scope_idx, ctx))
            }
            "dictionary" => {
                let mut cursor = node.walk();
                node.named_children(&mut cursor)
                    .all(|pair| pair.child_by_field_name("value").is_some_and(|value| proven(value, scope_idx, ctx)))
            }
            "integer" => true,
            _ => scalar_dim_expr(node, scope_idx, ctx).is_some(),
        }
    }
    let mut cursor = args_node.walk();
    let width = args_node.named_children(&mut cursor).enumerate().find_map(|(i, arg)| match arg.kind() {
        "keyword_argument" => {
            let name = arg.child_by_field_name("name")?;
            (ctx.text.get(name.byte_range()) == Some("pad_width")).then(|| arg.child_by_field_name("value")).flatten()
        }
        _ => (i == 1).then_some(arg),
    });
    width.is_none_or(|width| proven(width, scope_idx, ctx))
}

/// The text of the tuple of integer literals that is the one binding of
/// `name`, such as `dims = (0, 2, 3)`. A tuple cannot change, so the name holds
/// it wherever the scope reads it. `None` for a parameter.
fn integer_tuple_of(at: Node, name: &str, ctx: &ShapeCtx) -> Option<String> {
    // Each name in each call comes here, so one pass over the lines of the
    // file decides first: only a name with `name = (...` can hold a tuple.
    let tuple_names = ctx.tuple_names.get_or_init(|| {
        ctx.text
            .lines()
            .filter_map(|line| {
                let (target, value) = line.split_once('=')?;
                let target = target.trim();
                let is_name = !target.is_empty() && target.chars().all(|c| c.is_alphanumeric() || c == '_');
                (is_name && value.trim_start().starts_with('(')).then(|| target.to_string())
            })
            .collect()
    });
    if !tuple_names.contains(name) {
        return None;
    }
    let NameBinding::Values(values) = nearest_binding(at, name, ctx).1 else {
        return None;
    };
    let [literal] = values[..] else {
        return None;
    };
    let scope = ctx.links.scope_index.lookup(literal.start_byte());
    // `()` is no reduction in numpy but all axes in torch.
    if literal.kind() != "tuple" || literal.named_child_count() == 0 || scope.is_some_and(|scope| ctx.scopes[scope].all_params.iter().any(|p| p == name)) {
        return None;
    }
    let mut cursor = literal.walk();
    let integers = literal.named_children(&mut cursor).all(|item| {
        let text: String = ctx.text.get(item.byte_range()).unwrap_or_default().split_whitespace().collect();
        let digits = text.strip_prefix('-').unwrap_or(&text);
        matches!(item.kind(), "integer" | "unary_operator") && !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
    });
    integers.then(|| ctx.text.get(literal.byte_range()).map(str::to_string)).flatten()
}

/// Resolve one argument from its matching AST node. Expressions without a
/// known shape pass through unchanged.
fn resolve_call_arg(
    arg: CallArgument,
    arg_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<CallArgument> {
    let value = match &arg {
        CallArgument::Positional { value } | CallArgument::Keyword { value, .. } => value,
    };
    let value_node = match &arg {
        CallArgument::Positional { .. } => arg_node,
        CallArgument::Keyword { .. } => arg_node.child_by_field_name("value")?,
    };
    // `axis=axis` for a parameter that this call gives a value.
    if let CallArgument::Keyword { name, .. } = &arg
        && matches!(name.as_str(), "axis" | "dim" | "keepdims" | "keepdim")
        && let Some(known) = ctx.param_values.get(&(scope_idx, value.clone())).filter(|known| !known.is_empty())
    {
        return Some(CallArgument::Keyword { name: name.clone(), value: known.clone() });
    }
    let sum = (value_node.kind() == "binary_operator")
        .then(|| sequence_sum(value_node, scope_idx, ctx))
        .flatten()
        .filter(|(_, dims)| !dims.is_empty())
        .map(|(_, dims)| format!("({},)", dims.join(", ")));
    if let Some(dims) = sum.or_else(|| dim_list_text(value_node, scope_idx, ctx)) {
        return Some(match arg {
            CallArgument::Positional { .. } => CallArgument::Positional { value: dims },
            CallArgument::Keyword { name, .. } => CallArgument::Keyword { name, value: dims },
        });
    }
    // `(8, 2)` for the parameter `shape`.
    let given = || ctx.param_values.get(&(scope_idx, value.clone())).filter(|given| given.starts_with('(')).cloned();
    if let Some(literal) = (value_node.kind() == "identifier").then(|| integer_tuple_of(value_node, value, ctx).or_else(given)).flatten() {
        return Some(match arg {
            CallArgument::Positional { .. } => CallArgument::Positional { value: literal },
            CallArgument::Keyword { name, .. } => CallArgument::Keyword { name, value: literal },
        });
    }
    // `self.heads` stands for a size where `__init__` gives it an integer.
    let integer_field = |field: &str| {
        let written = ctx.self_field_value(field, value_node.start_byte());
        written.is_some_and(|written| is_integer_expr(written, ctx, &mut Vec::new()))
    };
    if value.chars().all(|c| c.is_alphanumeric() || c == '_') || value.strip_prefix("self.").is_some_and(integer_field) {
        return Some(arg);
    }
    let (shape, tree) = value_of(value_node, ctx);
    // `f(State(p, v))` binds the object that the call makes (`argument_module`).
    // The rules of the libraries read a tuple of arrays as text.
    let tree = tree.filter(|tree| match value_node.kind() {
        "call" => argument_module(value, value_node.start_byte(), ctx).is_none(),
        "tuple" => tree.iter().any(|(path, _)| path.matches(['.', '[']).count() > 1),
        _ => true,
    });
    if shape.is_none() && tree.is_none() {
        return Some(arg);
    }
    let value = ctx.bind_synthetic_value(
        shape,
        tree,
        scope_idx,
        value_node.start_byte(),
        ctx.text.get(value_node.byte_range()).unwrap_or_default(),
    );
    Some(match arg {
        CallArgument::Positional { .. } => CallArgument::Positional { value },
        CallArgument::Keyword { name, .. } => CallArgument::Keyword { name, value },
    })
}

fn resolve_call_args(
    raw_args: Vec<CallArgument>,
    args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<CallArgument>> {
    raw_args
        .into_iter()
        .enumerate()
        .map(|(i, arg)| resolve_call_arg(arg, args_node.named_child(i as u32)?, scope_idx, ctx))
        .collect()
}

/// Tuple and list arguments are evaluated element by element by the
/// sequence resolvers, so evaluating them here would report errors twice.
fn resolve_call_args_keeping_sequences(
    raw_args: Vec<CallArgument>,
    args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<CallArgument>> {
    raw_args
        .into_iter()
        .enumerate()
        .map(|(i, arg)| {
            let arg_node = args_node.named_child(i as u32)?;
            let value_node = match &arg {
                CallArgument::Positional { .. } => arg_node,
                CallArgument::Keyword { .. } => arg_node.child_by_field_name("value")?,
            };
            if matches!(value_node.kind(), "tuple" | "list") {
                return Some(arg);
            }
            resolve_call_arg(arg, arg_node, scope_idx, ctx)
        })
        .collect()
}

enum SequenceArg {
    /// A tuple or list of arrays in the first argument.
    Elements,
    /// A tuple or list of operands after the equation (torch.einsum).
    Operands,
    /// A sequence the rule cannot read from a tuple, so a tuple stays unknown.
    Opaque,
}

fn sequence_kind(known: &KnownFunction) -> Option<SequenceArg> {
    match known {
        KnownFunction::Stack
        | KnownFunction::Concatenate
        | KnownFunction::Vstack
        | KnownFunction::Hstack
        | KnownFunction::Dstack
        | KnownFunction::ColumnStack => Some(SequenceArg::Elements),
        KnownFunction::Einsum => Some(SequenceArg::Operands),
        KnownFunction::Block
        | KnownFunction::EinopsRearrange
        | KnownFunction::EinopsReduce
        | KnownFunction::EinopsRepeat => Some(SequenceArg::Opaque),
        _ => None,
    }
}

fn first_arg_is_tuple(args_node: Node) -> bool {
    find_positional_arg_node(args_node, 0).is_some_and(|node| node.kind() == "tuple")
}

fn resolve_einsum_args(
    args: Vec<CallArgument>,
    args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<CallArgument>> {
    let Some(sequence) = find_positional_arg_node(args_node, 1) else {
        return Some(args);
    };
    if !matches!(sequence.kind(), "tuple" | "list") {
        return Some(args);
    }
    let mut spliced = Vec::new();
    let mut positional = 0;
    for arg in args {
        if !matches!(arg, CallArgument::Positional { .. }) {
            spliced.push(arg);
            continue;
        }
        positional += 1;
        if positional != 2 {
            spliced.push(arg);
            continue;
        }
        let mut cursor = sequence.walk();
        for element in sequence.named_children(&mut cursor) {
            if element.kind() == "comment" {
                continue;
            }
            let shape = match binop_operand(element, scope_idx, ctx)? {
                BinopOperand::Scalar => Vec::new(),
                BinopOperand::Shaped(shape) => shape,
            };
            let value = ctx.bind_synthetic(
                shape,
                scope_idx,
                element.start_byte(),
                ctx.text.get(element.byte_range()).unwrap_or_default(),
            );
            spliced.push(CallArgument::Positional { value });
        }
    }
    Some(spliced)
}

fn resolve_stack_args(
    args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<CallArgument>> {
    let args = extract_call_arguments(args_node, ctx.text).ok()?;
    let sequence = find_positional_arg_node(args_node, 0).or_else(|| {
        ["arrays", "tensors", "arys", "operands"].iter().find_map(|name| {
            find_keyword_arg_node(args_node, name, ctx.text.as_bytes())?
                .child_by_field_name("value")
        })
    })?;
    if sequence.kind() == "list_comprehension" {
        let names = comprehension_names(sequence, scope_idx, ctx)?;
        return Some(with_sequence(args, format!("[{}]", names.join(", "))));
    }
    if !matches!(sequence.kind(), "tuple" | "list") {
        // A sequence variable is not represented by the tensor-shape map.
        return None;
    }
    let mut names = Vec::new();
    let mut cursor = sequence.walk();
    for element in sequence.named_children(&mut cursor) {
        if element.kind() == "comment" {
            continue;
        }
        let shape = match binop_operand(element, scope_idx, ctx)? {
            BinopOperand::Scalar => Vec::new(),
            BinopOperand::Shaped(shape) => shape,
        };
        names.push(ctx.bind_synthetic(
            shape,
            scope_idx,
            element.start_byte(),
            ctx.text.get(element.byte_range()).unwrap_or_default(),
        ));
    }
    Some(with_sequence(args, format!("[{}]", names.join(", "))))
}

/// `args` with the sequence argument of `stack` and its family replaced.
fn with_sequence(mut args: Vec<CallArgument>, value: String) -> Vec<CallArgument> {
    for arg in &mut args {
        match arg {
            CallArgument::Positional { value: original } => {
                *original = value;
                break;
            }
            CallArgument::Keyword { name, value: original }
                if ["arrays", "tensors", "arys", "operands"].contains(&name.as_str()) =>
            {
                *original = value;
                break;
            }
            _ => {}
        }
    }
    args
}

/// Find the Nth positional argument node in an argument_list.
///
/// Invariant: Python requires positional args to precede keyword args,
/// so `positional_index` matches the raw iteration index for positional
/// children. This function skips keyword_argument nodes to count only
/// positionals, making the index correct regardless of arg ordering.
fn find_positional_arg_node<'a>(args_node: Node<'a>, positional_index: usize) -> Option<Node<'a>> {
    let mut count = 0;
    for i in 0..args_node.named_child_count() {
        let child = args_node.named_child(i as u32)?;
        if child.kind() != "keyword_argument" {
            if count == positional_index {
                return Some(child);
            }
            count += 1;
        }
    }
    None
}

/// Find a keyword argument node by name in an argument_list.
fn find_keyword_arg_node<'a>(args_node: Node<'a>, name: &str, source_bytes: &[u8]) -> Option<Node<'a>> {
    for i in 0..args_node.named_child_count() {
        let child = args_node.named_child(i as u32)?;
        if child.kind() == "keyword_argument" {
            let name_node = child.child_by_field_name("name")?;
            let name_text = name_node.utf8_text(source_bytes).ok()?;
            if name_text == name {
                return Some(child);
            }
        }
    }
    None
}

// ── End recursive shape evaluator ────────────────────────────────────────

// ── vmap support ──────────────────────────────────────────────────────────
//
// v1 limitations (documented in code comments and PR description):
// - Only scalar-integer `in_axes` / `out_axes` are supported. Tuple,
//   PyTree, or `None` values cause `parse_vmap_call` to return None and
//   the call is silently skipped.
// - Nested vmap (`vmap(vmap(f))`) is not supported: the first positional
//   arg must be a bare identifier, so a `vmap(...)` expression won't parse
//   as a function name.
// - Cross-file wrapped functions are not supported: if `f` is imported
//   from another module, scope lookup will fail and we return Ok(None).
// - `axis_size` keyword is not supported.

/// Metadata recorded when `jax.vmap(f, ...)` or `equinox.filter_vmap(f, ...)`
/// is encountered during the walk.
#[derive(Debug, Clone)]
struct VmapInfo {
    /// Name of the function being vmapped (bare identifier, e.g. "f").
    wrapped: String,
    /// `in_axes` value — default 0. Only scalar integers are honoured in v1.
    in_axes: InAxes,
    /// `out_axes` value — default 0. Only scalar integers are honoured in v1.
    out_axes: isize,
    /// Where the `vmap` call is: the name means what it means there.
    site: usize,
}

/// Parse a vmap/filter_vmap call's arguments into a `VmapInfo`.
///
/// Returns `None` if:
/// - The first positional arg is not a bare identifier (contains `.` or is
///   not simple).
/// - The options are not ones that `vmap_axes` models.
fn parse_vmap_call(args: &[CallArgument], site: usize, filter: bool) -> Option<VmapInfo> {
    // First positional arg = wrapped function name.
    let first_positional = positional_values(args).next()?.to_string();

    // Must be a bare identifier — no dots (no qualified names like
    // `module.func`), and no expressions like `lambda x: x`.
    if first_positional.contains('.') {
        return None;
    }

    let (in_axes, out_axes) = vmap_axes(args, filter)?;

    Some(VmapInfo {
        wrapped: first_positional,
        in_axes,
        out_axes,
        site,
    })
}

fn is_filter_vmap(resolved: &ResolvedTarget) -> bool {
    resolved.parts.last().is_some_and(|name| name == "filter_vmap")
}

/// The `in_axes` and `out_axes` of the arguments of a `jax.vmap` call, or of
/// an `equinox.filter_vmap` call (`filter`), which takes its options by
/// keyword only. Each is one integer, 0 by default. `None` for any other
/// value, a splat, or an option that the rule does not model (`axis_size`).
/// `axis_name` and `spmd_axis_name` do not change a shape.
fn vmap_axes(args: &[CallArgument], filter: bool) -> Option<(InAxes, isize)> {
    let options: &[&str] = if filter {
        &["in_axes", "out_axes", "axis_name"]
    } else {
        &["in_axes", "out_axes", "axis_name", "spmd_axis_name"]
    };
    let positional: Vec<&str> = positional_values(args).collect();
    let modeled = args.iter().all(|arg| match arg {
        CallArgument::Positional { value } => !value.starts_with('*'),
        CallArgument::Keyword { name, .. } => options.contains(&name.as_str()),
    });
    if !modeled || (filter && positional.len() > 1) {
        return None;
    }
    let axis = |at: usize, name: &str| {
        let keyword = args.iter().find_map(|arg| match arg {
            CallArgument::Keyword { name: given, value } if given == name => Some(value.as_str()),
            _ => None,
        });
        match (positional.get(at).copied(), keyword) {
            (Some(_), Some(_)) => None,
            (Some(value), None) | (None, Some(value)) => Some(value),
            (None, None) => Some("0"),
        }
    };
    let given = args.iter().any(|arg| matches!(arg, CallArgument::Keyword { name, .. } if name == "in_axes"));
    let in_axes = InAxes { arrays_only: filter && !given, ..InAxes::parse(axis(1, "in_axes")?)? };
    Some((in_axes, axis(2, "out_axes")?.parse::<isize>().ok()?))
}

/// The `in_axes` of a `vmap`: one axis for each argument, or `(0, None)`
/// with one entry for each positional argument. `None` leaves the argument
/// as it is.
#[derive(Clone, Copy, Debug, PartialEq)]
struct InAxes {
    all: isize,
    each: Option<([Option<isize>; 8], usize)>,
    /// `equinox.filter_vmap` without `in_axes` maps only arrays: a Python
    /// number goes to each call as it is.
    arrays_only: bool,
}

impl InAxes {
    fn all(axis: isize) -> Self {
        InAxes { all: axis, each: None, arrays_only: false }
    }

    fn parse(value: &str) -> Option<Self> {
        let value = value.trim();
        if let Ok(axis) = value.parse::<isize>() {
            return Some(InAxes::all(axis));
        }
        let inner = value.strip_prefix(['(', '['])?.strip_suffix([')', ']'])?;
        let mut each = [None; 8];
        let mut count = 0;
        for item in inner.split(',').map(str::trim).filter(|item| !item.is_empty()) {
            *each.get_mut(count)? = match item {
                "None" => None,
                axis => Some(axis.parse::<isize>().ok()?),
            };
            count += 1;
        }
        (count > 0).then_some(InAxes { all: 0, each: Some((each, count)), arrays_only: false })
    }

    /// Whether the tuple has one entry for each of `count` arguments. jax
    /// refuses any other count.
    fn fits(&self, count: usize) -> bool {
        self.each.is_none_or(|(_, entries)| entries == count)
    }

    /// The axis of the positional argument `position`: `Some(None)` for an
    /// argument that is not mapped, `None` when the tuple has no entry.
    fn at(&self, position: usize) -> Option<Option<isize>> {
        match self.each {
            None => Some(Some(self.all)),
            Some((each, count)) => (position < count).then(|| each[position]),
        }
    }

    /// `at` for an argument of `shape`.
    fn of(&self, position: usize, shape: &[String]) -> Option<Option<isize>> {
        if self.arrays_only && shape.is_empty() { Some(None) } else { self.at(position) }
    }
}

/// Whether the argument `position` is one number, which every level of `axes`
/// gives to each call as it is.
fn unmapped_scalar(axes: &[(InAxes, isize)], position: usize, shape: &[String]) -> bool {
    shape.is_empty() && axes.iter().all(|(in_axes, _)| in_axes.of(position, shape) == Some(None))
}

/// The shape of an argument: `[]` for an integer.
fn integer_or_shape(value: &str, shapes: &dyn ShapeLookup) -> Option<Vec<String>> {
    if value.parse::<usize>().is_ok() { Some(Vec::new()) } else { shapes.shape(value).cloned() }
}

/// Peel the batch dim from a shape at position `axis`.
/// Returns `Ok((peeled_shape, batch_dim))` or `Err(msg)`.
fn peel_batch_dim(shape: &[String], axis: isize) -> Result<(Vec<String>, String), String> {
    let len = shape.len() as isize;
    if len == 0 {
        return Err("vmap cannot map over a scalar (rank-0) input".to_string());
    }
    let axis = if axis < 0 { axis + len } else { axis };
    if axis < 0 || axis >= len {
        return Err(format!(
            "vmap in_axes {} out of bounds for input rank {}",
            axis, len
        ));
    }
    let axis = axis as usize;
    let batch_dim = shape[axis].clone();
    let mut peeled = shape.to_vec();
    peeled.remove(axis);
    Ok((peeled, batch_dim))
}

/// Insert a batch dim at position `axis` in the shape. `None` when a variadic
/// dim leaves the position open.
/// Negative axes count from the right *relative to the shape after
/// insertion* (numpy `np.insert` semantics). For v1 we clamp the
/// effective axis to `0..=len`.
///
/// The `len + axis + 1` formula for negative axes follows np.insert
/// convention: axis = -1 means "insert before the last element of
/// the result after insertion", which for a pre-insertion length of
/// `len` means position `len` (i.e. append at the end).
///
/// Example: shape = ["m"] (post-peel rank 1), axis = -1
///   → effective axis = 1 + (-1) + 1 = 1 → insert at position 1 (end of result)
///   → result = ["m", "B"]
///
/// Example: shape = ["m"] (post-peel rank 1), axis = 1
///   → effective axis = 1 (clamped to len=1) → insert at position 1 (end)
///   → result = ["m", "B"]
///
/// Example: shape = ["m", "k"] (post-peel rank 2), axis = -1
///   → effective axis = 2 + (-1) + 1 = 2 → insert at position 2 (end)
///   → result = ["m", "k", "B"]
fn prepend_batch_dim(mut shape: Vec<String>, axis: isize, dim: String) -> Option<Vec<String>> {
    if shape.iter().any(|dim| is_variadic_dim(dim)) {
        stack_axis(&shape, axis)?;
    }
    let len = shape.len() as isize;
    // Normalise negative axis: -1 means "insert before the last element"
    // which means position len for len elements, or position len-1+1=len.
    // np.insert convention: axis = -1 → insert at the end.
    let axis = if axis < 0 {
        (len + axis + 1).max(0) as usize
    } else {
        (axis as usize).min(shape.len())
    };
    shape.insert(axis, dim);
    Some(shape)
}

/// Collect every `function_definition` node in `node`'s subtree, in the
/// same pre-order (push-before-recurse) traversal `extract_jaxtyping_shapes`
/// uses to push scopes — so index `i` here corresponds exactly to
/// `scopes[i + 1]` (the module scope at index 0 has no function node).
fn collect_function_definition_nodes<'t>(
    node: Node<'t>,
    out: &mut Vec<Node<'t>>,
    classes: &mut Vec<(usize, usize)>,
) {
    if node.kind() == "function_definition" {
        out.push(node);
    } else if node.kind() == "class_definition" {
        classes.push((node.start_byte(), node.end_byte()));
    }
    for i in 0..node.named_child_count() {
        if let Some(child) = node.named_child(i as u32) {
            collect_function_definition_nodes(child, out, classes);
        }
    }
}

/// Names a function body binds in its own scope. Nested `def`/`class` bodies
/// and lambdas are not entered; their names are bound here, a `def` name in
/// `functions` unless another form also binds it in `bound`. Comprehension
/// targets are not bound (Python 3 scopes them to the comprehension), but a
/// walrus inside one is.
#[derive(Default)]
struct Bindings {
    bound: HashSet<String>,
    functions: HashSet<String>,
    nonlocal: HashSet<String>,
    global: HashSet<String>,
}

fn collect_bindings(node: Node, text: &str, out: &mut Bindings) {
    for i in 0..node.named_child_count() {
        let Some(child) = node.named_child(i as u32) else {
            continue;
        };
        match child.kind() {
            "function_definition" | "class_definition" => {
                if let Some(name) = child.child_by_field_name("name") {
                    let names = if child.kind() == "class_definition" {
                        &mut out.bound
                    } else {
                        &mut out.functions
                    };
                    insert_identifiers(name, text, names);
                }
                continue;
            }
            "lambda" => continue,
            "global_statement" => {
                insert_identifiers(child, text, &mut out.global);
                continue;
            }
            "nonlocal_statement" => {
                insert_identifiers(child, text, &mut out.nonlocal);
                continue;
            }
            "import_statement" | "import_from_statement" | "future_import_statement"
            | "delete_statement" | "case_pattern" => {
                insert_identifiers(child, text, &mut out.bound);
                continue;
            }
            "assignment" | "augmented_assignment" | "for_statement" => {
                if let Some(left) = child.child_by_field_name("left") {
                    insert_target_names(left, text, &mut out.bound);
                }
            }
            "named_expression" => {
                if let Some(name) = child.child_by_field_name("name") {
                    insert_identifiers(name, text, &mut out.bound);
                }
            }
            "as_pattern" => {
                if let Some(alias) = child.child_by_field_name("alias") {
                    insert_identifiers(alias, text, &mut out.bound);
                }
            }
            _ => {}
        }
        collect_bindings(child, text, out);
    }
}

/// The names that a class body in the scope of `node` rebinds through
/// `nonlocal`. Nested `def` and `lambda` bodies are other scopes.
fn collect_class_rebinds(node: Node, text: &str, out: &mut Vec<String>) {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        match child.kind() {
            "function_definition" | "lambda" => continue,
            "class_definition" => {
                let mut bindings = Bindings::default();
                if let Some(body) = child.child_by_field_name("body") {
                    collect_bindings(body, text, &mut bindings);
                }
                let Bindings { bound, functions, nonlocal, .. } = bindings;
                out.extend(nonlocal.into_iter().filter(|name| bound.contains(name) || functions.contains(name)));
            }
            _ => {}
        }
        collect_class_rebinds(child, text, out);
    }
}

fn mentions_name(node: Node, text: &str, wanted: &dyn Fn(&str) -> bool) -> bool {
    if node.kind() == "identifier" {
        return node.utf8_text(text.as_bytes()).is_ok_and(wanted);
    }
    (0..node.named_child_count())
        .filter_map(|i| node.named_child(i as u32))
        .any(|child| mentions_name(child, text, wanted))
}

/// Link every nested function to the function that encloses it. `function_
/// nodes` is aligned with `scopes` (index 0, the module, has no node) and in
/// document order, so one stack of open ranges finds each parent.
fn build_scope_links<'t>(
    root: Node<'t>,
    scopes: &[FunctionShapeScope],
    function_nodes: &'t [Option<Node<'t>>],
    class_ranges: &'t [(usize, usize)],
    imports: &'t ImportScopes,
    text: &'t str,
) -> ScopeLinks<'t> {
    let n = scopes.len();
    let mut links = ScopeLinks {
        scope_index: ScopeIndex::new(scopes),
        parent: vec![None; n],
        locals: vec![HashSet::new(); n],
        poisoned: vec![HashSet::new(); n],
        captures: vec![false; n],
        redefined: vec![false; n],
        hiding: vec![OnceCell::new(); n],
        root,
        imports,
        function_nodes,
        class_index: ScopeIndex::from_ranges(class_ranges.to_vec()),
        class_ranges,
        text,
        class_of: vec![None; n],
        methods: HashMap::new(),
    };

    let mut open: Vec<usize> = Vec::new();
    let mut has_closure = false;
    for i in 1..n {
        let Some(node) = function_nodes.get(i).copied().flatten() else {
            continue;
        };
        while open
            .last()
            .is_some_and(|&o| scopes[o].end_byte <= scopes[i].start_byte)
        {
            open.pop();
        }
        if let Some(&p) = open.last()
            && let Some(parent_node) = function_nodes.get(p).copied().flatten()
        {
            let mut up = node.parent();
            let mut through_class = false;
            while let Some(ancestor) = up
                && ancestor.id() != parent_node.id()
            {
                through_class |= ancestor.kind() == "class_definition";
                up = ancestor.parent();
            }
            if !through_class {
                links.parent[i] = Some(p);
            }
            has_closure = true;
        }
        links.class_of[i] = links
            .class_index
            .lookup(scopes[i].start_byte)
            .map(|class| class_ranges[class])
            .filter(|class| open.last().is_none_or(|&p| class.0 > scopes[p].start_byte));
        open.push(i);
    }
    // The enclosing function, the enclosing class, and the name.
    type Namespace<'a> = (Option<usize>, Option<(usize, usize)>, &'a str);
    let mut defined: HashMap<Namespace, Vec<usize>> = HashMap::new();
    for (i, scope) in scopes.iter().enumerate().skip(1) {
        if let Some(name) = scope.function_name.as_deref() {
            defined.entry((links.parent[i], links.class_of[i], name)).or_default().push(i);
            if let Some(class) = links.class_of[i] {
                links.methods.entry(name.to_string()).or_default().push((class, i));
            }
        }
    }
    for twins in defined.values().filter(|twins| twins.len() > 1) {
        for &i in twins {
            links.redefined[i] = true;
        }
    }
    let class_rebinds: Vec<(usize, Vec<String>)> = if text.contains("nonlocal") {
        (1..n)
            .filter_map(|i| {
                let body = function_nodes[i]?.child_by_field_name("body")?;
                let mut names = Vec::new();
                collect_class_rebinds(body, text, &mut names);
                (!names.is_empty()).then_some((i, names))
            })
            .collect()
    } else {
        Vec::new()
    };
    if !has_closure && class_rebinds.is_empty() {
        return links;
    }

    let mut needed = vec![false; n];
    let around_class = class_rebinds.iter().map(|&(i, _)| Some(i));
    for start in (1..n).map(|i| links.enclosing(i).map(|_| i)).chain(around_class) {
        let mut cur = start;
        while let Some(c) = cur
            && !needed[c]
        {
            needed[c] = true;
            cur = links.enclosing(c);
        }
    }
    let mut bindings: Vec<Bindings> = (0..n).map(|_| Bindings::default()).collect();
    for i in 1..n {
        if !needed[i] {
            continue;
        }
        let Some(body) = function_nodes[i].and_then(|f| f.child_by_field_name("body")) else {
            continue;
        };
        collect_bindings(body, text, &mut bindings[i]);
        let b = &bindings[i];
        links.locals[i] = scopes[i]
            .all_params
            .iter()
            .chain(&b.bound)
            .chain(&b.functions)
            .chain(&b.global)
            .filter(|name| !b.nonlocal.contains(*name))
            .cloned()
            .collect();
    }

    for (i, names) in class_rebinds {
        for name in names {
            let mut owner = Some(i);
            while let Some(o) = owner {
                if links.locals[o].contains(&name) {
                    links.poisoned[o].insert(name);
                    break;
                }
                owner = links.enclosing(o);
            }
        }
    }

    for i in 1..n {
        if links.enclosing(i).is_none() {
            continue;
        }
        let rebound: Vec<String> = bindings[i]
            .nonlocal
            .iter()
            .filter(|name| bindings[i].bound.contains(*name) || bindings[i].functions.contains(*name))
            .cloned()
            .collect();
        for name in rebound {
            let mut owner = links.enclosing(i);
            while let Some(o) = owner {
                if links.locals[o].contains(&name) {
                    links.poisoned[o].insert(name);
                    break;
                }
                owner = links.enclosing(o);
            }
        }
        if links.parent[i].is_none() {
            continue;
        }
        let Some(body) = function_nodes[i].and_then(|f| f.child_by_field_name("body")) else {
            continue;
        };
        let enclosing_binds = |name: &str| {
            if links.locals[i].contains(name) {
                return false;
            }
            let mut up = links.parent[i];
            while let Some(a) = up {
                if links.locals[a].contains(name) {
                    return true;
                }
                up = links.parent[a];
            }
            false
        };
        links.captures[i] = mentions_name(body, text, &enclosing_binds);
    }
    links
}

/// A module of this file built as `Class(...)`: the class, and the constructor
/// arguments that give its `self.<attr>` fields and parameters their values.
#[derive(Clone)]
struct Submodule {
    class: (usize, usize),
    ctor_args: Vec<CallArgument>,
    /// Start of the constructor call, to resolve `self.<attr>` in its arguments.
    byte: usize,
    /// The value has the class as its annotation and can be any subclass: only
    /// the annotations of the method count (`open_method`).
    open: bool,
}

/// A `self.<attr>` field of one class, mirroring `ScopedSelfAttrLayer`.
struct SubmoduleField {
    class_start: usize,
    class_end: usize,
    /// `None` when the class writes the attribute with anything but one
    /// constructor call of one module class or one sequence of them, so the
    /// call stays unknown.
    module: Option<Field>,
}

struct ClassMethod {
    class_start: usize,
    class_end: usize,
    scope: usize,
}

/// User modules held in `self.<attr>` fields, plus the methods that decide
/// what calling one does.
#[derive(Default)]
struct Submodules {
    fields: HashMap<String, Vec<SubmoduleField>>,
    /// `__call__` of every class, then `forward` of every class: within one
    /// class the first entry wins, so `__call__` beats `forward`.
    callables: Vec<ClassMethod>,
    inits: Vec<ClassMethod>,
    /// The names that a `for` statement binds over a field that holds a
    /// sequence of modules.
    loop_variables: HashSet<String>,
}

/// The class a method is defined directly in.
fn defining_class(method: Node) -> Option<Node> {
    let mut parent = method.parent()?;
    if parent.kind() == "decorated_definition" {
        parent = parent.parent()?;
    }
    let class = parent.parent()?;
    (parent.kind() == "block" && class.kind() == "class_definition").then_some(class)
}

/// `Class(...)` where `Class` is defined once in this file and not shadowed by
/// an import.
fn constructed_module(
    call: Node,
    text: &str,
    import_map: &HashMap<String, ImportPath>,
    hierarchy: &ClassHierarchy,
) -> Option<Submodule> {
    if call.kind() != "call" {
        return None;
    }
    let name = call.child_by_field_name("function")?;
    // torch: `Net().to(device)`, `.eval()`, `.cuda()` give the module back.
    if name.kind() == "attribute"
        && matches!(
            name.child_by_field_name("attribute").and_then(|method| text.get(method.byte_range())),
            Some("to" | "cuda" | "cpu" | "eval" | "train" | "half" | "float" | "double" | "requires_grad_")
        )
    {
        return constructed_module(name.child_by_field_name("object")?, text, import_map, hierarchy);
    }
    if name.kind() != "identifier" {
        return None;
    }
    let name = name.utf8_text(text.as_bytes()).ok()?;
    if is_imported(import_map, name) {
        return None;
    }
    Some(Submodule {
        class: hierarchy.class_named(name)?,
        ctor_args: extract_call_arguments(call.child_by_field_name("arguments")?, text).ok()?,
        byte: call.start_byte(),
        open: false,
    })
}

/// The module of a value at `byte` with the annotation `class`. Its constructor
/// arguments are not known: the star stands for them. So a result that needs one
/// stays unknown. It can hold a subclass (`Submodule::open`).
fn annotated_module(
    class: &str,
    byte: usize,
    import_map: &HashMap<String, ImportPath>,
    hierarchy: &ClassHierarchy,
) -> Option<Submodule> {
    let found = hierarchy.class_named(class).filter(|_| !is_imported(import_map, class))?;
    let ctor_args = vec![CallArgument::Positional { value: "*".to_string() }];
    Some(Submodule { class: found, ctor_args, byte, open: hierarchy.has_subclass(found) })
}

/// The module that a call of a function of this file gives, from the annotation
/// `-> Class` of the function. `None` for a transformed function (`is_transformed`).
fn returned_module(call: Node, ctx: &ShapeCtx) -> Option<Submodule> {
    let callee = call.child_by_field_name("function").filter(|callee| call.kind() == "call" && callee.kind() == "identifier")?;
    let name = ctx.text.get(callee.byte_range())?;
    if bound_in_expression(call, name, ctx.text) {
        return None;
    }
    let scope = find_callee_scope(name, call.start_byte(), ctx.links, ctx.scopes)?;
    let function = ctx.scope_function_nodes[scope].filter(|_| !ctx.is_transformed(scope))?;
    if ctx.text.get(function.byte_range())?.starts_with("async") {
        return None;
    }
    let class = ctx.text.get(function.child_by_field_name("return_type")?.byte_range())?;
    let byte = function.start_byte();
    annotated_module(class, byte, ctx.imports.at(byte), ctx.hierarchy)
}

/// The items of the annotation `tuple[A, B]`. `None` for any other annotation
/// and for `tuple[A, ...]`.
fn tuple_annotation_items(annotation: &str) -> Option<Vec<&str>> {
    let (head, items) = annotation.split_once('[')?;
    let items = split_top_level(items.trim_end().strip_suffix(']')?);
    let items: Vec<&str> = items.into_iter().map(str::trim).filter(|item| !item.is_empty()).collect();
    (matches!(head.trim(), "tuple" | "Tuple" | "typing.Tuple") && !items.contains(&"...")).then_some(items)
}

/// The module of each item of the name `models`, a parameter with the
/// annotation `tuple[A, B]`, or with a tuple from the call that runs now, that
/// the body never binds again.
fn tuple_param_modules(models: Node, ctx: &ShapeCtx) -> Option<Vec<Option<Submodule>>> {
    let text = |node: Node| ctx.text.get(node.byte_range());
    let name = text(models).filter(|_| models.kind() == "identifier")?;
    if !module_holders(ctx).contains(name) {
        return None;
    }
    let (owner, NameBinding::Opaque) = nearest_binding(models, name, ctx) else {
        return None;
    };
    // `(encoder, dynamics)` for the parameter `models` of a call that runs now.
    if let Some(given) = ctx.given_argument(owner, name).filter(|given| given.kind() == "tuple") {
        let module = |item: &Node| {
            constructed_module(*item, ctx.text, ctx.imports.at(item.start_byte()), ctx.hierarchy).or_else(|| callable_module(*item, ctx))
        };
        return Some(literal_elements(given)?.iter().map(module).collect());
    }
    let parameter = sole_typed_parameter(owner, name, ctx).filter(|_| owner.kind() == "function_definition")?;
    let items = tuple_annotation_items(text(parameter.child_by_field_name("type")?)?)?;
    let byte = parameter.start_byte();
    Some(items.iter().map(|class| annotated_module(class, byte, ctx.imports.at(byte), ctx.hierarchy)).collect())
}

/// The module of `models[0]` (`tuple_param_modules`).
fn indexed_module(node: Node, ctx: &ShapeCtx) -> Option<Submodule> {
    let subscript = node.child_by_field_name("subscript").filter(|_| node.kind() == "subscript" && node.named_child_count() == 2)?;
    let mut items = tuple_param_modules(node.child_by_field_name("value")?, ctx)?;
    let at = literal_index(subscript, ctx.text)?;
    let at = if at < 0 { items.len().checked_add_signed(at as isize)? } else { at as usize };
    items.get_mut(at)?.take()
}

/// The module that `name` holds in `owner` when its one binding is `e, p =
/// models` (`tuple_param_modules`).
fn unpacked_module(owner: Node, name: &str, ctx: &ShapeCtx) -> Option<Submodule> {
    let scope = function_scope(owner, ctx).filter(|_| owner.kind() == "function_definition")?;
    if ctx.links.poisoned[scope].contains(name) || ctx.scopes[scope].all_params.iter().any(|param| param == name) {
        return None;
    }
    let item = |statement: Node| {
        let (left, right) = (statement.child_by_field_name("left")?, statement.child_by_field_name("right")?);
        let pattern = statement.kind() == "assignment" && matches!(left.kind(), "pattern_list" | "tuple_pattern");
        let items = tuple_param_modules(right, ctx).filter(|_| pattern)?;
        let names: Vec<Node> = left.named_children(&mut left.walk()).filter(|target| target.kind() != "comment").collect();
        let is_name = |target: &Node| target.kind() == "identifier" && ctx.text.get(target.byte_range()) == Some(name);
        let plain = names.len() == items.len() && names.iter().all(|target| target.kind() == "identifier");
        let at = names.iter().position(is_name).filter(|_| plain && names.iter().filter(|target| is_name(target)).count() == 1)?;
        items.into_iter().nth(at)?
    };
    let found = RefCell::new(Vec::new());
    let kept = |statement: Node| {
        ctx.gives_back(statement, name) || item(statement).map(|module| found.borrow_mut().push(module)).is_some()
    };
    let (mut values, mut bound) = (Vec::new(), false);
    let body = owner.child_by_field_name("body")?;
    let plain = collect_name_values_until(body, name, ctx.text, &mut values, &mut bound, usize::MAX, &kept) && !bound;
    let found = found.into_inner();
    (plain && found.len() == 1).then(|| found.into_iter().next()).flatten()
}

/// The module that the callable `node` holds: a name (`name_module`) or an
/// item of a tuple (`indexed_module`).
fn callable_module(node: Node, ctx: &ShapeCtx) -> Option<Submodule> {
    match node.kind() {
        "identifier" => name_module(node, ctx.text.get(node.byte_range())?, ctx),
        _ => indexed_module(node, ctx),
    }
}

/// The module of this file that the name `name` holds at `at`: its one
/// binding is `Class(...)` or a call of a function with the annotation `->
/// Class` (`returned_module`), or it is a parameter with the annotation `Class`
/// that the body does not bind again (`annotated_module`), or an item of a
/// parameter with the annotation `tuple[Class, ...]`.
///
/// While a call of a function runs, a parameter of it holds the module that the
/// call gives (`ShapeCtx::param_modules`).
fn name_module(at: Node, name: &str, ctx: &ShapeCtx) -> Option<Submodule> {
    if ctx.param_modules.keys().any(|(_, param)| param == name)
        && let (owner, NameBinding::Opaque) = nearest_binding(at, name, ctx)
        && let Some(scope) = function_scope(owner, ctx).filter(|_| owner.kind() == "function_definition")
        && let Some(module) = ctx.param_modules.get(&(scope, name.to_string()))
    {
        let kept = !ctx.links.poisoned[scope].contains(name) && ctx.name_values(scope, name, usize::MAX)?.is_empty();
        return kept.then(|| module.clone());
    }
    if !module_holders(ctx).contains(name) {
        return None;
    }
    let (owner, binding) = nearest_binding(at, name, ctx);
    let construct = |value: Node| {
        constructed_module(value, ctx.text, ctx.imports.at(value.start_byte()), ctx.hierarchy)
            .or_else(|| indexed_module(value, ctx))
            .or_else(|| returned_module(value, ctx))
    };
    match binding {
        NameBinding::Values(values) if values.len() == 1 => construct(values[0]),
        NameBinding::Unbound => None,
        _ if let Some(value) = module_value(owner, name, ctx) => construct(value),
        NameBinding::Opaque if owner.kind() == "function_definition" => {
            let Some(parameter) = sole_typed_parameter(owner, name, ctx) else {
                return unpacked_module(owner, name, ctx);
            };
            let class = ctx.text.get(parameter.child_by_field_name("type")?.byte_range())?;
            annotated_module(class, parameter.start_byte(), ctx.imports.at(parameter.start_byte()), ctx.hierarchy)
        }
        _ => None,
    }
}

/// The names of the file that can hold a module, or a tuple of them. Each call
/// of a plain name comes here, so one pass over the file decides first.
fn module_holders<'c>(ctx: &'c ShapeCtx) -> &'c HashSet<String> {
    ctx.module_holders.get_or_init(|| {
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        let returned = |function: Node| ctx.text.get(function.child_by_field_name("return_type")?.byte_range());
        let makers: HashSet<&str> = ctx
            .scopes
            .iter()
            .zip(ctx.scope_function_nodes)
            .filter(|(_, function)| function.and_then(returned).is_some_and(|class| ctx.hierarchy.class_named(class).is_some()))
            .filter_map(|(scope, _)| scope.function_name.as_deref())
            .collect();
        let is_class = |value: &str| {
            let class = value.trim_start().split(|c: char| !is_word(c)).next().unwrap_or("");
            ctx.hierarchy.class_named(class).is_some() || makers.contains(class)
        };
        // `G, D = Generator(), Discriminator()` holds a module in each name.
        let mut holders: HashSet<String> = ctx
            .text
            .lines()
            .filter_map(|line| {
                let (target, value) = line.split_once('=')?;
                let target = target.split(':').next()?;
                let tuple = target.contains(',') && value.split(',').any(is_class);
                (tuple || is_class(value)).then_some(target.split(','))
            })
            .flatten()
            .map(str::trim)
            .filter(|target| !target.is_empty() && target.chars().all(is_word))
            .map(str::to_string)
            .collect();
        let mut tuples: HashSet<&str> = HashSet::new();
        let mut open: HashSet<&str> = HashSet::new();
        for (scope, function) in ctx.scope_function_nodes.iter().enumerate() {
            let Some(function) = function else { continue };
            for param in &ctx.scopes[scope].all_params {
                let Some(class) = layer_dims::parameter_annotation(*function, param, ctx.text) else {
                    // A call can give it a tuple of modules.
                    open.insert(param);
                    continue;
                };
                if ctx.hierarchy.class_named(class).is_some() {
                    holders.insert(param.clone());
                } else if tuple_annotation_items(class).is_some_and(|items| items.into_iter().any(is_class)) {
                    tuples.insert(param);
                }
            }
        }
        let unpacks = |line: &&str| line.split_once('=').is_some_and(|(target, value)| target.contains(',') && open.contains(value.trim()));
        for line in ctx.text.lines().filter(unpacks) {
            holders.extend(line.split(|c| !is_word(c)).filter(|word| !word.is_empty()).map(str::to_string));
        }
        // `e, p = models` and `e = models[0]` of a parameter `models: tuple[A, B]`.
        for (target, value) in ctx.text.lines().filter(|_| !tuples.is_empty()).filter_map(|line| line.split_once('=')) {
            let value = value.trim_start();
            if tuples.contains(&value[..value.find(|c| !is_word(c)).unwrap_or(value.len())]) {
                holders.extend(target.split(|c| !is_word(c)).filter(|word| !word.is_empty()).map(str::to_string));
            }
        }
        holders.extend(tuples.into_iter().map(str::to_string));
        holders
    })
}

/// The one value of the local or module name `name` of `owner` apart from the
/// rebindings that keep a module (`gives_back`, `keeps_module`).
fn module_value<'t>(owner: Node<'t>, name: &str, ctx: &ShapeCtx) -> Option<Node<'t>> {
    let scope = match owner.kind() {
        "module" => 0,
        "function_definition" => function_scope(owner, ctx)?,
        _ => return None,
    };
    let rebound = match scope {
        0 => global_writes(owner, ctx).contains(name),
        _ => ctx.links.poisoned[scope].contains(name) || ctx.scopes[scope].all_params.iter().any(|param| param == name),
    };
    let mut values = ctx.name_values(scope, name, usize::MAX).filter(|_| !rebound)?;
    values.retain(|value| !ctx.keeps_module(*value, name));
    let [value] = values[..] else {
        return None;
    };
    owner.descendant_for_byte_range(value.0, value.1)
}

/// The typed parameter `name` of `function`, when the body never binds the
/// name to another value.
fn sole_typed_parameter<'t>(function: Node<'t>, name: &str, ctx: &ShapeCtx) -> Option<Node<'t>> {
    let scope = function_scope(function, ctx)?;
    if ctx.links.poisoned[scope].contains(name) || !ctx.name_values(scope, name, usize::MAX)?.is_empty() {
        return None;
    }
    let parameters = function.child_by_field_name("parameters")?;
    let text = |node: Node| ctx.text.get(node.byte_range());
    parameters.named_children(&mut parameters.walk()).find(|parameter| {
        parameter.kind() == "typed_parameter" && parameter.named_child(0).and_then(text) == Some(name)
    })
}

/// Whether `node` is provably an array of integers, so not a mask: an index
/// function such as `argsort`, an `Int[...]` parameter, an item of one of
/// those, or a name with one such value.
fn is_integer_array(node: Node, ctx: &ShapeCtx, depth: usize) -> bool {
    let text = |node: Node| ctx.text.get(node.byte_range());
    match node.kind() {
        _ if depth > 4 => false,
        "call" if library::draws_integers(node, ctx, depth) => true,
        "call" => node
            .child_by_field_name("function")
            .and_then(text)
            .and_then(|callee| callee.rsplit('.').next())
            .is_some_and(|tail| {
                matches!(tail, "arange" | "argmin" | "argmax" | "argsort" | "randint" | "randperm" | "searchsorted")
            }),
        "subscript" => node
            .child_by_field_name("value")
            .is_some_and(|value| is_integer_array(value, ctx, depth + 1)),
        "parenthesized_expression" => node.named_child(0).is_some_and(|inner| is_integer_array(inner, ctx, depth + 1)),
        "binary_operator" => {
            let sides = ["left", "right"].map(|side| node.child_by_field_name(side));
            let array = sides.map(|side| side.is_some_and(|side| is_integer_array(side, ctx, depth + 1)));
            let integer = |at: usize| array[at] || sides[at].is_some_and(|side| is_integer_expr(side, ctx, &mut Vec::new()));
            node.child_by_field_name("operator").is_some_and(|operator| matches!(operator.kind(), "+" | "-" | "*" | "//" | "%"))
                && array.contains(&true)
                && integer(0)
                && integer(1)
        }
        "identifier" => {
            let Some(name) = text(node) else {
                return false;
            };
            match nearest_binding(node, name, ctx) {
                (_, NameBinding::Values(values)) => {
                    matches!(values[..], [value] if is_integer_array(value, ctx, depth + 1))
                }
                (owner, NameBinding::Opaque) if owner.kind() == "function_definition" => {
                    ctx.given_argument(owner, name).is_some_and(|given| is_integer_array(given, ctx, depth + 1))
                        || sole_typed_parameter(owner, name, ctx)
                        .and_then(|parameter| parameter.child_by_field_name("type"))
                        .and_then(text)
                        .is_some_and(|annotation| {
                            let head = annotation.split('[').next().unwrap_or("");
                            let head = head.rsplit('.').next().unwrap_or("").trim_end_matches(|c: char| c.is_ascii_digit());
                            annotation.contains('[') && matches!(head, "Int" | "UInt" | "Integer")
                        })
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Whether `node` is provably an array of booleans, when it has a shape: a
/// comparison, `~`, `&` or `|` of masks, or a function such as `isnan`.
fn is_mask(node: Node, ctx: &ShapeCtx, visiting: &mut Vec<(usize, String)>) -> bool {
    let text = |node: Node| ctx.text.get(node.byte_range()).unwrap_or("");
    let mut mask = |node: Option<Node>| node.is_some_and(|node| is_mask(node, ctx, visiting));
    match node.kind() {
        "parenthesized_expression" => mask(node.named_child(0)),
        "comparison_operator" => true,
        "unary_operator" => text(node).starts_with('~') && mask(node.child_by_field_name("argument")),
        "binary_operator" => {
            node.child_by_field_name("operator").is_some_and(|operator| matches!(operator.kind(), "&" | "|" | "^"))
                && mask(node.child_by_field_name("left"))
                && mask(node.child_by_field_name("right"))
        }
        "call" => {
            let Some(function) = node.child_by_field_name("function") else {
                return false;
            };
            let resolved = resolve_call_target(text(function), ctx.imports.at(node.start_byte()));
            let library = matches!(&resolved.parts[..], [root, _] if root == "numpy" || root == "torch") || resolved.parts.starts_with(&["jax".to_string(), "numpy".to_string()]);
            let name = resolved.parts.last().map_or("", String::as_str);
            library && matches!(name, "isnan" | "isfinite" | "isinf" | "isclose" | "logical_and" | "logical_or" | "logical_not" | "logical_xor")
                || matches!(name, "any" | "all") && (library || function.kind() == "attribute" && mask(function.child_by_field_name("object")))
        }
        "identifier" => {
            let name = text(node);
            let (owner, binding) = nearest_binding(node, name, ctx);
            let key = (owner.id(), name.to_string());
            checked_name(NameCheck::Mask, key, false, ctx, visiting, |visiting| match binding {
                NameBinding::Values(values) => !values.is_empty() && values.iter().all(|value| is_mask(*value, ctx, visiting)),
                _ => ctx.given_argument(owner, name).is_some_and(|given| is_mask(given, ctx, visiting)),
            })
        }
        _ => false,
    }
}

/// A method of a module of this file that `self.<attr>` or a name holds, as
/// `(module, scope of the method, flax_apply)`. flax: `model.apply(variables,
/// x)` and `model.init(key, x)` run `__call__(x)`.
fn held_module_method(object: Node, method: &str, call_byte: usize, ctx: &ShapeCtx) -> Option<(Submodule, usize, bool)> {
    let module = match object.kind() {
        "attribute" => {
            let attr = ctx.text.get(object.byte_range())?.strip_prefix("self.")?;
            match ctx.submodule_at(attr, call_byte)?.module.clone()? {
                Field::One(Module::Local(module)) => module,
                _ => return None,
            }
        }
        "identifier" if classify_method_call(method).is_none() => {
            let name = ctx.text.get(object.byte_range())?;
            if is_imported(ctx.imports.at(object.start_byte()), name) {
                return None;
            }
            name_module(object, name, ctx)?
        }
        "subscript" if classify_method_call(method).is_none() => indexed_module(object, ctx)?,
        _ => return None,
    };
    let flax_apply = matches!(method, "apply" | "init") && ctx.module_method(&module, method).is_none();
    let callee_idx = ctx.module_method(&module, if flax_apply { "__call__" } else { method })?;
    Some((module, callee_idx, flax_apply))
}

/// The arguments of a call of `held_module_method`. With `mutable` a flax
/// `apply` gives a pair, and `method` names a different method.
fn held_module_args(args_node: Node, flax_apply: bool, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<Vec<CallArgument>> {
    let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
    let mut args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
    if flax_apply {
        let plain = !args.iter().any(|arg| {
            matches!(arg, CallArgument::Keyword { name, .. } if name == "mutable" || name == "method")
        });
        if !plain || args.len() < 2 || !matches!(args[0], CallArgument::Positional { .. }) {
            return None;
        }
        args.remove(0);
    }
    Some(args)
}

/// `self.<attr>(...)` for the write `value` that `instance_field_value` picks:
/// a layer, a module of this file, or a sequence.
fn apply_instance_field(
    value: Node,
    attr: &str,
    args_node: Node,
    call_byte: usize,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
    let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
    let display = format!("self.{attr}");
    let range = args_node.range();
    let imports = ctx.imports.at(value.start_byte());
    if let Some(kind) = classify_inline_constructor(value, ctx.text, imports) {
        let CallArgument::Positional { value: input } = args.first()?.clone() else {
            return None;
        };
        let kind = ctx.layer_at(&kind, value.start_byte());
        let application = LayerApplication {
            variable: String::new(),
            layer: display,
            input,
            extra_inputs: extra_layer_inputs(&args, &kind),
            kind,
            range,
        };
        let result = apply_layer_value(&application, &ctx.scope_shapes(scope_idx));
        return ctx.check(result, "", range).flatten();
    }
    match field_of(value, ctx.text, imports, ctx.hierarchy)? {
        Field::One(module @ Module::Local(_)) => apply_module(&module, &display, &args, call_byte, scope_idx, range, ctx),
        Field::Many(sequence) => apply_sequence_call(&sequence, &display, &args, call_byte, scope_idx, range, ctx),
        Field::One(Module::Imported(_)) => None,
    }
}

/// `model(x)` and `models[0](x)` for a module of this file (`callable_module`).
fn shape_of_named_module_call(node: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let callee = node.child_by_field_name("function")?;
    let name = ctx.text.get(callee.byte_range())?;
    let module = callable_module(callee, ctx)?;
    let args_node = node.child_by_field_name("arguments")?;
    let scope_idx = ctx.links.scope_index.lookup(node.start_byte())?;
    let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
    let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
    apply_submodule_call(&module, name, &args, node.start_byte(), scope_idx, args_node.range(), ctx)
}

/// The annotation of the field `field: Class` in the body of the class at `class`.
fn class_field_annotation<'t>(root: Node, class: (usize, usize), field: &str, text: &'t str) -> Option<&'t str> {
    text.get(class_field(root, class, field, text)?.child_by_field_name("type")?.byte_range())
}

/// The statement `field: Class` in the body of the class at `class`.
fn class_field<'t>(root: Node<'t>, class: (usize, usize), field: &str, text: &str) -> Option<Node<'t>> {
    let class = root.descendant_for_byte_range(class.0, class.1)?;
    let body = class.child_by_field_name("body")?;
    let mut cursor = body.walk();
    body.named_children(&mut cursor).filter_map(|statement| statement.named_child(0)).find_map(|assignment| {
        let left = assignment.child_by_field_name("left").filter(|_| assignment.kind() == "assignment")?;
        assignment.child_by_field_name("type").filter(|_| text.get(left.byte_range()) == Some(field)).map(|_| assignment)
    })
}

fn extract_submodules(
    root: Node,
    text: &str,
    imports: &ImportScopes,
    hierarchy: &ClassHierarchy,
    writes: &[SelfAttrWrite],
    scopes: &[FunctionShapeScope],
    function_nodes: &[Option<Node>],
) -> Submodules {
    let mut out = Submodules::default();
    let mut forwards = Vec::new();
    for (i, scope) in scopes.iter().enumerate() {
        let list = match scope.function_name.as_deref() {
            Some("__call__") => &mut out.callables,
            Some("forward") => &mut forwards,
            Some("__init__") => &mut out.inits,
            _ => continue,
        };
        if let Some(class) = function_nodes.get(i).copied().flatten().and_then(defining_class) {
            list.push(ClassMethod {
                class_start: class.start_byte(),
                class_end: class.end_byte(),
                scope: i,
            });
        }
    }
    out.callables.append(&mut forwards);

    for write in writes.iter().filter(|w| w.class != (0, usize::MAX)) {
        let module = write
            .value
            .and_then(|value| field_of(value, text, imports.at(value.start_byte()), hierarchy));
        let fields = out.fields.entry(write.attr.clone()).or_default();
        match fields
            .iter_mut()
            .find(|f| (f.class_start, f.class_end) == write.class)
        {
            Some(field) => {
                let same = matches!((&field.module, &module), (Some(a), Some(b)) if a.same(b));
                if !same {
                    field.module = None;
                }
            }
            None => fields.push(SubmoduleField {
                class_start: write.class.0,
                class_end: write.class.1,
                module,
            }),
        }
    }

    // `enc: Encoder` in the class body, when no constructor call is known: only
    // the annotations of `Encoder` count.
    for class in hierarchy.ranges() {
        for field in hierarchy.fields(class) {
            let Some(annotation) = class_field_annotation(root, class, field, text) else {
                continue;
            };
            let Some(module) = annotated_module(annotation, class.0, imports.at(class.0), hierarchy) else {
                continue;
            };
            let fields = out.fields.entry(field.clone()).or_default();
            let module = Some(Field::One(Module::Local(Submodule { open: true, ..module })));
            match fields.iter_mut().find(|f| (f.class_start, f.class_end) == class) {
                Some(field) if field.module.is_none() => field.module = module,
                Some(_) => {}
                None => fields.push(SubmoduleField { class_start: class.0, class_end: class.1, module }),
            }
        }
    }

    // A sequence that some code changes in place is not the sequence that the
    // constructor built.
    let sequences: HashSet<&str> = out
        .fields
        .iter()
        .filter(|(_, fields)| {
            fields
                .iter()
                .any(|f| f.module.as_ref().is_some_and(Field::is_sequence))
        })
        .map(|(attr, _)| attr.as_str())
        .collect();
    if !sequences.is_empty() {
        for (attr, class) in changed_in_place(root, text, &sequences) {
            for field in out.fields.get_mut(&attr).into_iter().flatten() {
                let own = (field.class_start, field.class_end);
                let reached = class.is_none_or(|class| {
                    class == own
                        || hierarchy.mro(class).contains(&own)
                        || hierarchy.mro(own).contains(&class)
                });
                if reached {
                    field.module = None;
                }
            }
        }
        let sequences: HashSet<&str> = out
            .fields
            .iter()
            .filter(|(_, fields)| {
                fields
                    .iter()
                    .any(|f| f.module.as_ref().is_some_and(Field::is_sequence))
            })
            .map(|(attr, _)| attr.as_str())
            .collect();
        out.loop_variables = loop_variables(root, text, &sequences);
    }
    out
}

/// What a propagation pass over the tree of `node` reads.
struct PassInput<'a> {
    node: Node<'a>,
    text: &'a str,
    imports: &'a ImportScopes,
    layer_records: &'a [LayerAssignment],
    self_attr_layers: &'a HashMap<String, Vec<ScopedSelfAttrLayer>>,
    aliases: &'a HashMap<String, Vec<ScopedSelfAttrAlias>>,
    self_attr_writes: &'a [SelfAttrWrite<'a>],
    hierarchy: &'a ClassHierarchy,
    search_roots: &'a [PathBuf],
    read_file: &'a dyn Fn(&PathBuf) -> Option<String>,
    max_depth: usize,
    cache: Option<&'a ResolutionCache>,
}

fn propagate_calls(pass: &PassInput, scopes: &mut [FunctionShapeScope]) -> Result<PropagateOutput, String> {
    let (node, text) = (pass.node, pass.text);
    let (output, ()) = with_propagation(
        pass,
        scopes,
        |ctx| {
            // Collect all assignments (identifier and tuple-pattern LHS) in
            // source order.
            let assignments = collect_assignment_items(node, text)?;
            process_assignment_items(node, assignments, None, ctx);

            // Also handle binary-operator expressions in return/yield/assert
            // statements. The recursive evaluator handles the expression
            // itself, but we need to walk these statement types to catch
            // shape errors (e.g., matmul dimension mismatches) that don't
            // appear in assignments.
            let value_statements = collect_value_statements(node, text)?;
            process_value_statements(value_statements, ctx);
            let hints = join_body_runs(ctx).into_iter().flat_map(|(_, hints)| hints);
            ctx.assignment_shapes.extend(hints);

            scrub_internal_names(ctx.errors, &ctx.synthetic_text);
            scrub_applications(ctx.applications, &ctx.synthetic_text);
            Ok(())
        },
    )?;
    Ok(output)
}

/// `propagate_calls` over the units the plan marks dirty. The records of the
/// others stand in for them.
fn propagate_planned(
    pass: &PassInput,
    scopes: &mut [FunctionShapeScope],
    plan: PropPlan,
    next: &mut UnitMemo,
) -> Result<PropagateOutput, String> {
    let nodes = unit_nodes(pass.node);
    let runs = if plan.dirty.iter().any(|&dirty| dirty) {
        with_propagation(pass, scopes, |ctx| run_units(&nodes, &plan.dirty, ctx))?.1
    } else {
        nodes.iter().map(|_| None).collect()
    };
    plan.finish(runs, scopes, next)
}

/// How much output a pass had made at one point.
#[derive(Clone, Copy)]
struct Mark {
    errors: usize,
    applications: usize,
    assignments: usize,
}

impl Mark {
    fn of(ctx: &ShapeCtx) -> Self {
        Self {
            errors: ctx.errors.len(),
            applications: ctx.applications.len(),
            assignments: ctx.assignment_shapes.len(),
        }
    }
}

/// Run the pass over the dirty units in source order: all their assignments,
/// then all their value statements. The output of each unit and phase is cut
/// from the output of the pass, and its internal names are put back.
fn run_units(
    nodes: &[Node],
    dirty: &[bool],
    ctx: &mut ShapeCtx,
) -> Result<Vec<Option<UnitRun>>, String> {
    let cache = ctx.cache;
    let record = |f: &mut dyn FnMut()| match cache {
        Some(cache) => cache.record_deps(f).1,
        None => {
            f();
            None
        }
    };
    let mut cuts: Vec<[Option<(Mark, Mark)>; 2]> = vec![[None, None]; nodes.len()];
    let mut deps: Vec<[Option<crate::resolution::Deps>; 2]> = vec![[None, None]; nodes.len()];
    for (phase, step) in [0usize, 1].into_iter().enumerate() {
        for (i, node) in nodes.iter().enumerate().filter(|(i, _)| dirty[*i]) {
            let from = Mark::of(ctx);
            let mut failed = false;
            deps[i][phase] = record(&mut || {
                if step == 0 {
                    let mut items = Vec::new();
                    failed |= collect_items_of_child(*node, ctx.text, &mut items).is_err();
                    items.sort_by_key(|(_, rhs, _)| rhs.start_byte());
                    replay_items(collect_flow(*node, ctx.text, ctx.imports, false), items, None, ctx);
                } else {
                    let mut statements = Vec::new();
                    failed |=
                        collect_value_statements_of_child(*node, ctx.text, &mut statements).is_err();
                    statements.sort_by_key(|n| n.start_byte());
                    process_value_statements(statements, ctx);
                }
            });
            if failed {
                return Err("a unit has no statements to read".to_string());
            }
            cuts[i][phase] = Some((from, Mark::of(ctx)));
        }
    }
    let mut bodies = join_body_runs(ctx).into_iter().peekable();
    let mut errors = std::mem::take(ctx.errors).into_iter();
    let mut applications = std::mem::take(ctx.applications).into_iter();
    let mut assignments = std::mem::take(ctx.assignment_shapes).into_iter();
    let mut runs: Vec<Option<UnitRun>> = nodes.iter().map(|_| None).collect();
    let mut phases: Vec<[Segment; 2]> = nodes.iter().map(|_| Default::default()).collect();
    for phase in 0..2 {
        for i in (0..nodes.len()).filter(|&i| dirty[i]) {
            let (from, to) = cuts[i][phase].ok_or("a unit was not run")?;
            let mut segment_errors: Vec<ShapeError> =
                errors.by_ref().take(to.errors - from.errors).collect();
            scrub_internal_names(&mut segment_errors, &ctx.synthetic_text);
            let mut segment_applications: Vec<LayerApplication> = applications
                .by_ref()
                .take(to.applications - from.applications)
                .collect();
            scrub_applications(&mut segment_applications, &ctx.synthetic_text);
            phases[i][phase] = Segment {
                errors: segment_errors,
                applications: segment_applications,
                assignments: std::sync::Arc::new(
                    assignments
                        .by_ref()
                        .take(to.assignments - from.assignments)
                        .collect(),
                ),
            };
        }
    }
    let mut body_hints: Vec<Vec<AssignmentShape>> = vec![Vec::new(); nodes.len()];
    for i in (0..nodes.len()).filter(|&i| dirty[i]) {
        let ends_after = |scope: usize| ctx.scopes[scope].start_byte < nodes[i].end_byte();
        while let Some((_, hints)) = bodies.next_if(|(scope, _)| ends_after(*scope)) {
            body_hints[i].extend(hints);
        }
    }
    let left = bodies.next().is_some();
    if left || errors.next().is_some() || applications.next().is_some() || assignments.next().is_some() {
        return Err("output outside every unit".to_string());
    }
    for (i, run) in runs.iter_mut().enumerate().filter(|(i, _)| dirty[*i]) {
        *run = Some(UnitRun {
            phases: std::mem::take(&mut phases[i]),
            body_hints: std::sync::Arc::new(std::mem::take(&mut body_hints[i])),
            deps: std::mem::take(&mut deps[i]),
        });
    }
    Ok(runs)
}

/// Build the context of a propagation pass over `node` and run `body` in it.
/// Returns what the pass produced, and what `body` returned.
fn with_propagation<T>(
    pass: &PassInput,
    scopes: &mut [FunctionShapeScope],
    body: impl FnOnce(&mut ShapeCtx<'_>) -> Result<T, String>,
) -> Result<(PropagateOutput, T), String> {
    let PassInput {
        node,
        text,
        imports,
        layer_records,
        self_attr_layers,
        aliases,
        self_attr_writes,
        hierarchy,
        search_roots,
        read_file,
        max_depth,
        cache,
    } = *pass;
    let mut applications = Vec::new();
    let mut errors = Vec::new();
    let mut assignment_shapes = Vec::new();
    let mut vmap_targets: HashMap<String, Vec<VmapInfo>> = HashMap::new();

    let mut function_nodes = Vec::new();
    let mut class_ranges = Vec::new();
    collect_function_definition_nodes(node, &mut function_nodes, &mut class_ranges);
    let class_starts: Vec<usize> = class_ranges.iter().map(|r| r.0).collect();
    let mut scope_function_nodes: Vec<Option<Node>> = std::iter::once(None)
        .chain(function_nodes.into_iter().map(Some))
        .collect();
    // Defensive: the two traversals are structurally identical, but if a
    // future edit to either desyncs them, pad/truncate rather than panic —
    // lazy seeding simply won't find a body for any scope past the mismatch.
    scope_function_nodes.resize(scopes.len(), None);

    // Snapshot BEFORE any assignment/specialization runs — see the
    // `original_shapes` field doc for why this must never be re-derived
    // from the (mutable) live scopes later.
    let original_shapes: Vec<HashMap<String, Vec<String>>> =
        scopes.iter().map(|s| s.shapes.clone()).collect();

    let links = build_scope_links(node, scopes, &scope_function_nodes, &class_ranges, imports, text);
    let submodules = extract_submodules(
        node,
        text,
        imports,
        hierarchy,
        self_attr_writes,
        scopes,
        &scope_function_nodes,
    );

    let tuple_items = scopes
        .iter()
        .enumerate()
        .flat_map(|(idx, scope)| scope.tuple_params.iter().map(move |(name, items)| ((idx, name.clone()), items.clone())))
        .collect();
    let mut ctx = ShapeCtx {
        text,
        imports,
        layer_records,
        self_attr_layers,
        aliases,
        attr_writes: self_attr_writes,
        layer_dims: Default::default(),
        root: node,
        hierarchy,
        search_roots,
        read_file,
        max_depth,
        cache,
        scopes,
        vmap_targets: &mut vmap_targets,
        applications: &mut applications,
        errors: &mut errors,
        assignment_shapes: &mut assignment_shapes,
        synthetic_counter: 0,
        synthetics: HashMap::new(),
        synthetic_text: HashMap::new(),
        scalar_dims: HashMap::new(),
        call_defaults: HashMap::new(),
        default_read: Cell::new(false),
        varied_chain: false,
        instances: Vec::new(),
        tuple_carries: HashMap::new(),
        tuple_items,
        trees: HashMap::new(),
        last_trees: None,
        writes_dicts: OnceCell::new(),
        name_values: RefCell::new(HashMap::new()),
        scope_function_nodes: &scope_function_nodes,
        active_specializations: Vec::new(),
        field_reads: Vec::new(),
        expression_depth: 0,
        steps_left: MAX_STATEMENT_STEPS,
        name_checks: Default::default(),
        name_cycle: Cell::new(false),
        specialized_scopes: std::collections::HashSet::new(),
        body_runs: Vec::new(),
        silent_hints: Default::default(),
        returned: None,
        param_modules: HashMap::new(),
        param_values: HashMap::new(),
        param_args: HashMap::new(),
        original_shapes: &original_shapes,
        links: &links,
        submodules: &submodules,
        global_names: Default::default(),
        classes: ScopeIndex::from_ranges(class_ranges.clone()),
        class_starts,
        module_writes: HashMap::new(),
        class_body_names: Default::default(),
        global_scopes: Default::default(),
        module_values: Default::default(),
        module_index: Default::default(),
        annotation_symbols: Default::default(),
        tuple_names: Default::default(),
        lambda_names: Default::default(),
        constant_names: Default::default(),
        module_holders: Default::default(),
        object_fields: Default::default(),
        rewritten_fields: Default::default(),
        converts_to_numpy: Default::default(),
        int_names: HashSet::new(),
        int_consts: Default::default(),
        call_time: Vec::new(),
        inner_masked: Vec::new(),
        inner_scalars: HashSet::new(),
        inner_arrays: HashSet::new(),
    };

    let result = body(&mut ctx)?;
    // A tuple carry is no array, so a hover shows no shape for it.
    for (scope, name) in std::mem::take(&mut ctx.tuple_carries).into_keys() {
        ctx.scopes[scope].shapes.remove(&name);
    }
    Ok(((applications, errors, assignment_shapes), result))
}

fn process_value_statements(statements: Vec<Node>, ctx: &mut ShapeCtx) {
    for stmt in statements {
        ctx.start_statement();
        let errors_before = ctx.errors.len();
        let _ = shape_of_expression(stmt, ctx);
        // Fix up error variable names: for return/yield/assert contexts,
        // there is no LHS variable, so set the variable name to empty.
        name_errors(ctx, errors_before, "");
        // A call of the function may already have evaluated this statement
        // with the same shapes (`specialize_callee_call`).
        drop_repeated_errors(ctx.errors, errors_before);
    }
}

/// Remove each error from `from` on that equals an error before `from`.
fn drop_repeated_errors(errors: &mut Vec<ShapeError>, from: usize) {
    let mut kept = from;
    for i in from..errors.len() {
        if !errors[..from].contains(&errors[i]) {
            errors.swap(kept, i);
            kept += 1;
        }
    }
    errors.truncate(kept);
}

/// Replay the assignments under `root` in source order. `only_scope` keeps
/// the items whose innermost scope is that one.
fn process_assignment_items(
    root: Node,
    items: Vec<(Lhs, Node, Node)>,
    only_scope: Option<usize>,
    ctx: &mut ShapeCtx,
) {
    let in_class = directly_in_class(root);
    replay_items(collect_flow(root, ctx.text, ctx.imports, in_class), items, only_scope, ctx);
}

/// `process_assignment_items`, with the branches and loops already found. A
/// branch gives each arm the state before it and joins the arms afterwards
/// (see `flow`); a loop body is replayed once.
fn replay_items(
    flow: Vec<Marked>,
    items: Vec<(Lhs, Node, Node)>,
    only_scope: Option<usize>,
    ctx: &mut ShapeCtx,
) {
    let mut replay = Replay::new(flow);
    for (lhs, rhs_node, assignment_node) in items {
        let byte = rhs_node.start_byte();
        let scope = ctx.links.scope_index.lookup(byte);
        if let Some(only) = only_scope
            && scope != Some(only)
        {
            continue;
        }
        replay.advance(byte, ctx);
        if let Some(scope) = scope {
            replay.wrote(scope, &lhs, ctx);
        }
        process_assignment_item(lhs, rhs_node, assignment_node, ctx);
    }
    replay.finish(ctx);
}

/// Process one collected assignment item, binding its LHS to the RHS's
/// computed shape (or evicting a stale binding). Shared by the top-level
/// whole-file walk (`propagate_calls`) and lazy call-site parameter seeding
/// (`specialize_callee_call`, which re-collects and replays just a single
/// callee's own assignments on demand).
fn process_assignment_item(lhs: Lhs, rhs_node: Node, assignment_node: Node, ctx: &mut ShapeCtx) {
    ctx.start_statement();
    let name = match &lhs {
        Lhs::Single(name) | Lhs::Augmented(name) => Some(name.clone()),
        Lhs::Tuple(_) => None,
    };
    if let (Lhs::Single(name), "integer") = (&lhs, rhs_node.kind()) {
        ctx.int_names.insert(name.clone());
    }
    let scope = ctx.links.scope_index.lookup(rhs_node.start_byte());
    let in_class = ctx.in_class_body(assignment_node.start_byte(), scope);
    if in_class && scope != Some(0) {
        return;
    }
    let errors_before = ctx.errors.len();
    process_assignment_item_inner(lhs, rhs_node, assignment_node, ctx);
    // Each error of this statement keeps its variable, also in a statement
    // that calls this function.
    for err in &mut ctx.errors[errors_before..] {
        err.named = true;
    }
    if let (Some(name), Some(0), false) = (name, scope, in_class) {
        ctx.note_module_write(&name);
    }
}

fn process_assignment_item_inner(
    lhs: Lhs,
    rhs_node: Node,
    assignment_node: Node,
    ctx: &mut ShapeCtx,
) {
    // Inlay hints display non-annotated assignments only (an annotated
    // assignment already shows the user's written type). `None` here means
    // "bind the shape but emit no inlay record".
    let display_line = if assignment_node.child_by_field_name("type").is_none() {
        Some(assignment_node.start_position().row as u32)
    } else {
        None
    };

    // Tuple-pattern unpacking (issue #30) — bind each element and move on.
    let lhs_name = match lhs {
        Lhs::Single(name) => name,
        Lhs::Augmented(name) => {
            handle_augmented_assignment(&name, rhs_node, assignment_node, display_line, ctx);
            return;
        }
        Lhs::Tuple(names) => {
            handle_tuple_assignment(&names, rhs_node, display_line, ctx);
            return;
        }
    };
    let scope_idx = match ctx.links.scope_index.lookup(rhs_node.start_byte()) {
        Some(idx) => idx,
        None => return,
    };
    ctx.last_trees = None;

    // Special-case vmap *recording* before delegating to
    // shape_of_expression.  vmap bindings like `vf = jax.vmap(f)`
    // produce no output shape of their own but need to be recorded
    // so that later calls to `vf(...)` can be expanded.
    //
    // TODO: Consider threading lhs_name through ShapeCtx so that
    // shape_of_call can own the vmap-recording path too, eliminating
    // this duplication.  Currently shape_of_call doesn't know the
    // LHS variable name for the assignment.
    if rhs_node.kind() == "call"
        && let Some(func_node) = rhs_node.child_by_field_name("function") {
            let target = func_node.utf8_text(ctx.text.as_bytes()).ok().unwrap_or("");
            let resolved = resolve_call_target(target, ctx.imports.at(func_node.start_byte()));
            if let Some(KnownFunction::Vmap) = classify_known_function(&resolved) {
                let args_node = rhs_node.child_by_field_name("arguments");
                if let Some(an) = args_node
                    && let Ok(args) = extract_call_arguments(an, ctx.text)
                        && let Some(info) = parse_vmap_call(&args, rhs_node.start_byte(), is_filter_vmap(&resolved)) {
                            let recorded = ctx.vmap_targets.entry(lhs_name.clone()).or_default();
                            if !recorded.iter().any(|known| known.site == info.site) {
                                recorded.push(info);
                            }
                        }
                // vmap binding has no output shape — skip to next assignment.
                return;
            }
        }

    // Also need to handle the old-style layer applications. The
    // layer-application path in shape_of_call doesn't know the LHS
    // variable name, so we do a pre-check here for layer calls.
    // Inline expression arguments (e.g. `layer(jnp.exp(x))`) are
    // resolved via resolve_call_args so nested inputs get a shape.
    //
    // TODO: Same as vmap above — threading lhs_name through ShapeCtx
    // would let shape_of_call own the layer-application path, removing
    // this duplication.
    if rhs_node.kind() == "call"
        && let Some(func_node) = rhs_node.child_by_field_name("function") {
            let target = func_node.utf8_text(ctx.text.as_bytes()).ok().unwrap_or("");
            let call_byte = rhs_node.start_byte();
            if !ctx.is_loop_module(func_node, target)
                && let Some(record) =
                    ctx.local_layer(call_byte, target)
            {
                let kind = ctx.layer_at(&record.kind, record.byte_position);
                let args_node = rhs_node.child_by_field_name("arguments");
                if let Some(an) = args_node
                    && let Ok(raw_args) = extract_call_arguments(an, ctx.text)
                        // Recursively evaluate inline expression args (e.g.
                        // `layer(jnp.exp(x))`) so the input resolves to a
                        // synthetic name with a known shape.
                        && let Some(args) =
                            resolve_call_args(raw_args, an, scope_idx, ctx)
                        && let Some(CallArgument::Positional { value: input }) =
                            args.first().cloned()
                        {
                            let application = LayerApplication {
                                variable: lhs_name.clone(),
                                layer: target.to_string(),
                                input,
                                extra_inputs: extra_layer_inputs(&args, &kind),
                                kind,
                                range: an.range(),
                            };
                            let result = apply_layer_value(&application, &ctx.scope_shapes(scope_idx));
                            match result {
                                Ok(Some(output)) => {
                                    ctx.record_binding(
                                        scope_idx,
                                        &lhs_name,
                                        output,
                                        display_line,
                                        call_byte,
                                    );
                                }
                                Ok(None) => {
                                    ctx.evict_binding(scope_idx, &lhs_name);
                                }
                                Err(message) => {
                                    ctx.evict_binding(scope_idx, &lhs_name);
                                    ctx.report_layer(ShapeError::mismatch(lhs_name.clone(), message, application.range));
                                }
                            }
                            ctx.applications.push(application);
                            return;
                        }
            }
        }

    // `pair = f(x)` for a function of this file whose one `return` is a tuple
    // literal: the name is a tuple, and a carry when its items share one shape.
    if display_line.is_some()
        && rhs_node.kind() == "call"
        && let Some(callee) = user_callee(rhs_node, ctx).filter(|callee| returns_tuple(callee, ctx))
    {
        let errors_before = ctx.errors.len();
        let items = user_tuple_items(rhs_node, &callee, scope_idx, ctx).unwrap_or_default();
        name_errors(ctx, errors_before, &lhs_name);
        ctx.bind_tuple(scope_idx, &lhs_name, items, rhs_node.start_byte());
        return;
    }
    // `q = p` for a tuple `p`, and `p = (a, b)`.
    if display_line.is_some()
        && let Some(items) = plain_tuple_items(rhs_node, scope_idx, &lhs_name, ctx)
    {
        let tree = if items.iter().any(Option::is_none) { tree_of(rhs_node, ctx) } else { None };
        ctx.bind_tuple(scope_idx, &lhs_name, items, rhs_node.start_byte());
        if let Some(tree) = tree {
            ctx.bind_tree(scope_idx, &lhs_name, tree);
        }
        return;
    }

    // Delegate to the recursive evaluator.
    let errors_before = ctx.errors.len();
    let carry = is_tuple_value(rhs_node, scope_idx, ctx);
    // `n = x.shape[0]`: an integer that stands for one dim of `x`.
    let index_dim = shape_index_dim(rhs_node, scope_idx, ctx);
    ctx.varied_chain = false;
    let result = if carry {
        carry_shape(rhs_node, scope_idx, ctx)
    } else if index_dim.is_some() {
        Some(Vec::new())
    } else {
        shape_of_expression(rhs_node, ctx)
    };

    // Fix up error variable names: shape_of_expression doesn't know the
    // LHS variable name, so it records errors with placeholder names
    // (the function target or expression text). Replace with the actual
    // LHS name.
    name_errors(ctx, errors_before, &lhs_name);

    if let Some(shape) = result {
        // A tuple carry shows no hint: its shape is that of each element.
        let varied = std::mem::take(&mut ctx.varied_chain);
        let line = display_line.filter(|_| !carry && !varied);
        ctx.record_binding(scope_idx, &lhs_name, shape, line, rhs_node.start_byte());
        if let Some(dim) = index_dim.filter(|_| ctx.scopes[scope_idx].shapes.contains_key(&lhs_name)) {
            ctx.scalar_dims.insert((scope_idx, lhs_name.clone()), dim);
        }
        if carry && ctx.scopes[scope_idx].shapes.contains_key(&lhs_name) {
            let len = tuple_len(rhs_node, scope_idx, ctx);
            ctx.tuple_carries.insert((scope_idx, lhs_name), len);
        }
    } else if display_line.is_some() {
        // Non-annotated reassignment with an unshapeable RHS: the old
        // binding is stale now (issue #46). Annotated assignments keep
        // their user-written shape.
        let tree = tree_of(rhs_node, ctx);
        ctx.evict_binding(scope_idx, &lhs_name);
        if let Some(tree) = tree {
            ctx.bind_tree(scope_idx, &lhs_name, tree);
        }
    }
}

/// Give `variable` to each error from `from` on that no statement inside
/// (in the body of a called function) named.
fn name_errors(ctx: &mut ShapeCtx, from: usize, variable: &str) {
    for err in ctx.errors[from..].iter_mut().filter(|err| !err.named) {
        err.variable = variable.to_string();
        err.named = true;
    }
}

/// Left-hand side of an assignment we propagate shapes through.
enum Lhs {
    /// `x = ...`
    Single(String),
    /// `x += ...` / `x @= ...` etc. — combines the existing LHS shape with
    /// the RHS shape instead of replacing it.
    Augmented(String),
    /// `a, b = ...` / `(a, b) = ...` / `[a, b] = ...`. Each element is a
    /// `TupleTarget` (a plain name, or one level of nested tuple pattern).
    Tuple(Vec<TupleTarget>),
}

/// One top-level element of a tuple-assignment LHS pattern. Supports one
/// level of nesting (`out, (h, c) = self.lstm(x)`), needed for RNN
/// `(output, state)` returns where `state` is itself an LSTM `(h, c)` pair
/// (see `tuple_rhs_shapes`'s `LayerKind::Rnn` arm).
#[derive(Debug, Clone)]
enum TupleTarget {
    /// A plain identifier target, or `None` for `_`/non-identifier elements
    /// (skipped).
    Name(Option<String>),
    /// A nested `(a, b, ...)` pattern one level down. Every inner name is
    /// bound to the *same* shape as this top-level element (`handle_tuple_
    /// assignment` clones it per name) — correct for LSTM's `(h, c)`, which
    /// share one shape under this analyzer's approximation.
    Nested(Vec<Option<String>>),
    /// `*rest`: Python binds a list, never a tensor, so the name is always
    /// unknown (a stale binding is evicted). It still takes a position in
    /// the pattern, which a literal RHS needs to align the other targets.
    Star(Option<String>),
}

impl TupleTarget {
    /// All identifier names bound by this target (flattening one level of
    /// nesting), for coverage accounting.
    fn names(&self) -> Vec<&str> {
        match self {
            TupleTarget::Name(Some(n)) => vec![n.as_str()],
            TupleTarget::Name(None) | TupleTarget::Star(None) => vec![],
            TupleTarget::Star(Some(n)) => vec![n.as_str()],
            TupleTarget::Nested(inner) => inner.iter().flatten().map(String::as_str).collect(),
        }
    }
}

/// Parse one nested tuple/list pattern's identifier children (used for both
/// the outer LHS pattern and, one level down, a nested `(h, c)` group).
/// `_` and non-identifier elements map to `None` (skipped).
fn parse_pattern_names(pattern: Node, text: &str) -> Vec<Option<String>> {
    let mut names = Vec::new();
    for k in 0..pattern.named_child_count() {
        let el = pattern.named_child(k as u32).unwrap();
        let name = if el.kind() == "identifier" {
            match el.utf8_text(text.as_bytes()) {
                Ok("_") | Err(_) => None,
                Ok(t) => Some(t.to_string()),
            }
        } else {
            None
        };
        names.push(name);
    }
    names
}

/// Collect all assignment statements (identifier and tuple-pattern LHS) in
/// source order. Returns (lhs, rhs_node, assignment_node).
fn collect_assignment_items<'a>(
    node: Node<'a>,
    text: &str,
) -> Result<Vec<(Lhs, Node<'a>, Node<'a>)>, String> {
    let mut result = Vec::new();
    collect_items_recursive(node, text, &mut result)?;
    result.sort_by_key(|(_, rhs, _)| rhs.start_byte());
    Ok(result)
}

fn collect_items_recursive<'a>(
    node: Node<'a>,
    text: &str,
    out: &mut Vec<(Lhs, Node<'a>, Node<'a>)>,
) -> Result<(), String> {
    for i in 0..node.named_child_count() {
        collect_items_of_child(node.named_child(i as u32).unwrap(), text, out)?;
    }
    Ok(())
}

/// The items `collect_items_recursive` finds for one child of its node.
fn collect_items_of_child<'a>(
    child: Node<'a>,
    text: &str,
    out: &mut Vec<(Lhs, Node<'a>, Node<'a>)>,
) -> Result<(), String> {
    if child.kind() == "expression_statement" {
        // Extract assignments from within expression_statement, but
        // do NOT recurse into it — the inner walk already handled
        // all its children.
        for j in 0..child.named_child_count() {
            let inner = child.named_child(j as u32).unwrap();
            if inner.kind() == "assignment" || inner.kind() == "augmented_assignment" {
                push_assignment_item(inner, text, out);
            }
        }
        return Ok(());
    } else if child.kind() == "assignment" || child.kind() == "augmented_assignment" {
        push_assignment_item(child, text, out);
        // Also don't recurse into bare assignment nodes to avoid
        // double-counting.
        return Ok(());
    }
    collect_items_recursive(child, text, out)
}

fn push_assignment_item<'a>(
    assignment: Node<'a>,
    text: &str,
    out: &mut Vec<(Lhs, Node<'a>, Node<'a>)>,
) {
    let (Some(lhs), Some(rhs)) = (
        assignment.child_by_field_name("left"),
        assignment.child_by_field_name("right"),
    ) else {
        return;
    };

    match lhs.kind() {
        "identifier" => {
            if let Ok(name) = lhs.utf8_text(text.as_bytes()) {
                let lhs = if assignment.kind() == "augmented_assignment" {
                    Lhs::Augmented(name.to_string())
                } else {
                    Lhs::Single(name.to_string())
                };
                out.push((lhs, rhs, assignment));
            }
        }
        "pattern_list" | "tuple_pattern" | "list_pattern" => {
            let mut targets = Vec::new();
            for k in 0..lhs.named_child_count() {
                let el = lhs.named_child(k as u32).unwrap();
                let target = match el.kind() {
                    "identifier" => TupleTarget::Name(match el.utf8_text(text.as_bytes()) {
                        Ok("_") | Err(_) => None,
                        Ok(t) => Some(t.to_string()),
                    }),
                    "tuple_pattern" | "pattern_list" | "list_pattern" => {
                        TupleTarget::Nested(parse_pattern_names(el, text))
                    }
                    "list_splat_pattern" => TupleTarget::Star(
                        el.named_child(0)
                            .filter(|n| n.kind() == "identifier")
                            .and_then(|n| n.utf8_text(text.as_bytes()).ok())
                            .filter(|t| *t != "_")
                            .map(str::to_string),
                    ),
                    _ => TupleTarget::Name(None),
                };
                targets.push(target);
            }
            out.push((Lhs::Tuple(targets), rhs, assignment));
        }
        _ => {}
    }
}

/// Propagate `x += expr` / `x @= expr`: the new shape of `x` combines its
/// existing shape with the RHS shape (broadcast for elementwise ops, matmul
/// for `@=`) rather than replacing it. Missing shapes skip silently.
fn handle_augmented_assignment(
    name: &str,
    rhs_node: Node,
    assignment_node: Node,
    display_line: Option<u32>,
    ctx: &mut ShapeCtx,
) {
    let Some(scope_idx) = ctx.links.scope_index.lookup(rhs_node.start_byte()) else {
        return;
    };
    let Some(lhs_shape) = ctx.resolve_shape(name, scope_idx) else {
        ctx.evict_binding(scope_idx, name);
        return;
    };
    let op_text = assignment_node
        .child_by_field_name("operator")
        .and_then(|op| op.utf8_text(ctx.text.as_bytes()).ok())
        .unwrap_or("+=");
    // `x += y` keeps the shape in place for torch and numpy, but a jax array
    // rebinds to the broadcast result. Only a scalar right side keeps it for both.
    let rhs_shape = match binop_operand(rhs_node, scope_idx, ctx) {
        Some(BinopOperand::Shaped(shape)) => shape,
        Some(BinopOperand::Scalar) if op_text != "@=" => {
            ctx.scalar_dims.remove(&(scope_idx, name.to_string()));
            return;
        }
        _ => {
            ctx.evict_binding(scope_idx, name);
            return;
        }
    };
    let result = match op_text {
        "@=" => apply_matmul_shape(&lhs_shape, &rhs_shape, name, "rhs"),
        "-=" => apply_elementwise_shape(&lhs_shape, &rhs_shape, BinaryOp::Sub),
        "*=" => apply_elementwise_shape(&lhs_shape, &rhs_shape, BinaryOp::Mul),
        "/=" => apply_elementwise_shape(&lhs_shape, &rhs_shape, BinaryOp::Div),
        // +=, and any other in-place op (//=, **=, %=, bitwise) is
        // elementwise-broadcasting for shape purposes.
        _ => apply_elementwise_shape(&lhs_shape, &rhs_shape, BinaryOp::Add),
    };
    match ctx.check(result, name, assignment_node.range()) {
        Some(Some(shape)) => ctx.record_binding(scope_idx, name, shape, display_line, rhs_node.start_byte()),
        _ => ctx.evict_binding(scope_idx, name),
    }
}

/// Bind a tuple-pattern assignment's element shapes (issue #30).
fn handle_tuple_assignment(
    targets: &[TupleTarget],
    rhs_node: Node,
    display_line: Option<u32>,
    ctx: &mut ShapeCtx,
) {
    let Some(scope_idx) = ctx.links.scope_index.lookup(rhs_node.start_byte()) else {
        return;
    };
    ctx.last_trees = None;
    // `(value, aux), grads = jax.value_and_grad(f, has_aux=True)(x)`.
    if let [TupleTarget::Nested(pair), gradient] = targets
        && let [value, aux] = &pair[..]
        && let Some(grad) = value_and_aux(rhs_node, scope_idx, ctx)
    {
        let targets = [TupleTarget::Name(value.clone()), TupleTarget::Name(aux.clone()), gradient.clone()];
        for (target, shape) in targets.iter().zip([grad.value, grad.aux, grad.gradient]) {
            for name in target.names() {
                match shape.clone().filter(|_| matches!(target, TupleTarget::Name(_))) {
                    Some(shape) => ctx.record_binding(scope_idx, name, shape, display_line, rhs_node.start_byte()),
                    None => ctx.evict_binding(scope_idx, name),
                }
            }
        }
        return;
    }
    // `a, b = x.shape`: each name is an integer scalar (zero-rank) that
    // stands for one dim of `x`.
    let mut unpacked_dims = None;
    let elem_shapes = match literal_elements(rhs_node) {
        Some(elems) => tuple_literal_shapes(targets, &elems, ctx),
        None => match shape_attribute_dims(rhs_node, ctx) {
            Some(dims) => {
                let n = dims.len();
                unpacked_dims = Some(dims);
                (n == targets.len()).then(|| vec![Some(Vec::new()); n])
            }
            None => tuple_rhs_shapes(rhs_node, targets, scope_idx, ctx),
        },
    };
    let trees = tuple_trees(targets, rhs_node, ctx);
    let scan_carry = scan_carry_is_tuple(rhs_node, scope_idx, ctx);
    let carry_items = scan_carry.then(|| scan_carry_items(rhs_node, scope_idx, ctx)).flatten();
    let Some(elem_shapes) = elem_shapes else {
        // Unmodelled multi-output RHS: prior bindings for the targets are
        // stale now (issue #46).
        for name in targets.iter().flat_map(TupleTarget::names) {
            ctx.evict_binding(scope_idx, name);
        }
        bind_trees(trees, scope_idx, display_line, rhs_node.start_byte(), ctx);
        return;
    };
    for (i, (target, shape)) in targets.iter().zip(elem_shapes).enumerate() {
        match target {
            TupleTarget::Name(Some(name)) => match shape {
                Some(shape) => {
                    let line = display_line.filter(|_| !(scan_carry && i == 0));
                    ctx.record_binding(scope_idx, name, shape, line, rhs_node.start_byte())
                }
                None => ctx.evict_binding(scope_idx, name),
            },
            TupleTarget::Name(None) | TupleTarget::Star(None) => {}
            TupleTarget::Star(Some(name)) => ctx.evict_binding(scope_idx, name),
            // Nested `(h, c)`-style group one level down: every inner name
            // binds to the same element shape (see `TupleTarget::Nested`).
            TupleTarget::Nested(inner) => {
                for name in inner.iter().flatten() {
                    match &shape {
                        Some(shape) => ctx.record_binding(
                            scope_idx,
                            name,
                            shape.clone(),
                            display_line,
                            rhs_node.start_byte(),
                        ),
                        None => ctx.evict_binding(scope_idx, name),
                    }
                }
            }
        }
    }
    // The carry keeps its shapes: the last one has the items of `init`.
    match (targets.first(), carry_items) {
        (Some(TupleTarget::Name(Some(name))), Some(items)) => ctx.bind_tuple(scope_idx, name, items, rhs_node.start_byte()),
        (Some(TupleTarget::Nested(names)), Some(items)) if names.len() == items.len() => {
            for (name, item) in names.iter().zip(items) {
                if let (Some(name), Some(shape)) = (name, item) {
                    ctx.record_binding(scope_idx, name, shape, display_line, rhs_node.start_byte());
                }
            }
        }
        _ => {}
    }
    if let Some(TupleTarget::Name(Some(name))) = targets.first()
        && ctx.scopes[scope_idx].shapes.contains_key(name)
        && scan_carry
    {
        ctx.tuple_carries.insert((scope_idx, name.clone()), 0);
    }
    for (target, dim) in targets.iter().zip(unpacked_dims.into_iter().flatten()) {
        if let TupleTarget::Name(Some(name)) = target
            && ctx.scopes[scope_idx].shapes.contains_key(name)
        {
            ctx.scalar_dims.insert((scope_idx, name.clone()), dim);
        }
    }
    bind_trees(trees, scope_idx, display_line, rhs_node.start_byte(), ctx);
}

/// The container, or the leaf of one, that each name of a tuple target takes
/// from `rhs`.
fn tuple_trees(targets: &[TupleTarget], rhs: Node, ctx: &mut ShapeCtx) -> Vec<(String, Tree)> {
    let mut items: Vec<(usize, Tree)> = Vec::new();
    match rhs.kind() {
        "call" => {
            let given = ctx.trees_of_call(rhs).unwrap_or_default();
            items.extend(given.into_iter().filter_map(|(at, tree)| Some((at?, tree))));
        }
        "identifier" | "attribute" | "subscript" => {
            if let Some(tree) = tree_of(rhs, ctx) {
                let count = (0..).take_while(|at| subtree(&tree, &format!("[{at}]")).is_some()).count();
                if count == targets.len() {
                    items.extend((0..count).filter_map(|at| Some((at, subtree(&tree, &format!("[{at}]"))?))));
                }
            }
        }
        _ => {}
    }
    let mut found = Vec::new();
    if targets.iter().any(|target| matches!(target, TupleTarget::Star(_))) {
        return found;
    }
    for (at, tree) in items {
        match targets.get(at) {
            Some(TupleTarget::Name(Some(name))) => found.push((name.clone(), tree)),
            Some(TupleTarget::Nested(names)) => {
                let parts = names.iter().enumerate();
                found.extend(parts.filter_map(|(at, name)| Some((name.clone()?, subtree(&tree, &format!("[{at}]"))?))));
            }
            _ => {}
        }
    }
    found
}

/// Bind the names of `tuple_trees` that got no shape.
fn bind_trees(trees: Vec<(String, Tree)>, scope_idx: usize, line: Option<u32>, byte: usize, ctx: &mut ShapeCtx) {
    for (name, tree) in trees {
        if ctx.scopes[scope_idx].shapes.contains_key(&name) {
            continue;
        }
        match &tree[..] {
            [(path, shape)] if path.is_empty() => {
                if let Some(shape) = shape.clone() {
                    ctx.record_binding(scope_idx, &name, shape, line, byte);
                }
            }
            _ => ctx.bind_tree(scope_idx, &name, tree),
        }
    }
}

/// The `init` argument of a `jax.lax.scan(f, init, xs)` call.
fn scan_init_node<'t>(args_node: Node<'t>, text: &str) -> Option<Node<'t>> {
    find_keyword_arg_node(args_node, "init", text.as_bytes())
        .and_then(|kw| kw.child_by_field_name("value"))
        .or_else(|| find_positional_arg_node(args_node, 1))
}

/// Whether `rhs` is a `jax.lax.scan` call whose `init` is a tuple, so its
/// first result is a tuple carry.
fn scan_carry_is_tuple(rhs: Node, scope_idx: usize, ctx: &ShapeCtx) -> bool {
    let Some(func) = rhs.child_by_field_name("function").filter(|_| rhs.kind() == "call") else {
        return false;
    };
    let Ok(target) = func.utf8_text(ctx.text.as_bytes()) else {
        return false;
    };
    matches!(
        classify_known_function(&resolve_call_target(target, ctx.imports.at(func.start_byte()))),
        Some(KnownFunction::Scan)
    ) && rhs
        .child_by_field_name("arguments")
        .and_then(|args| scan_init_node(args, ctx.text))
        .is_some_and(|init| is_tuple_value(init, scope_idx, ctx))
}

/// The items of the tuple `init` of the `jax.lax.scan` call `rhs`, when they do
/// not share one shape.
fn scan_carry_items(rhs: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<TupleItems> {
    let init = scan_init_node(rhs.child_by_field_name("arguments")?, ctx.text)?;
    let errors_before = ctx.errors.len();
    let items = plain_tuple_items(init, scope_idx, "", ctx);
    ctx.errors.truncate(errors_before);
    items.filter(|items| shared_item(items).is_none() && items.iter().any(Option::is_some))
}

/// Whether `node` evaluates to a tuple: a tuple literal, or a name whose
/// current binding is a tuple carry.
fn is_tuple_value(node: Node, scope_idx: usize, ctx: &ShapeCtx) -> bool {
    match node.kind() {
        "tuple" | "expression_list" => true,
        "parenthesized_expression" => node
            .named_child(0)
            .is_some_and(|inner| is_tuple_value(inner, scope_idx, ctx)),
        "identifier" => node
            .utf8_text(ctx.text.as_bytes())
            .is_ok_and(|name| {
                let key = (scope_idx, name.to_string());
                ctx.tuple_carries.contains_key(&key) || ctx.tuple_items.contains_key(&key)
            }),
        _ => false,
    }
}

/// The items of a name that holds a tuple, or of a tuple literal without a
/// star and without a tuple in it.
fn plain_tuple_items(rhs: Node, scope_idx: usize, target: &str, ctx: &mut ShapeCtx) -> Option<TupleItems> {
    if rhs.kind() == "identifier" {
        return ctx.tuple_of(ctx.text.get(rhs.byte_range())?, scope_idx);
    }
    let elements = literal_elements(rhs).filter(|_| is_tuple_value(rhs, scope_idx, ctx))?;
    if elements.iter().any(|item| item.kind() == "list_splat" || is_tuple_value(*item, scope_idx, ctx)) {
        return None;
    }
    let errors_before = ctx.errors.len();
    let items = elements.iter().map(|item| shape_of_expression(*item, ctx)).collect();
    name_errors(ctx, errors_before, target);
    Some(items)
}

/// The number of array items of the tuple value `node` (`tuple_carries`).
fn tuple_len(node: Node, scope_idx: usize, ctx: &ShapeCtx) -> usize {
    match node.kind() {
        "parenthesized_expression" => node.named_child(0).map_or(0, |inner| tuple_len(inner, scope_idx, ctx)),
        "tuple" | "expression_list" => {
            let mut cursor = node.walk();
            let items: Vec<Node> = node.named_children(&mut cursor).filter(|item| item.kind() != "comment").collect();
            if items.iter().any(|item| is_tuple_value(*item, scope_idx, ctx)) {
                0
            } else {
                items.len()
            }
        }
        "identifier" => ctx
            .text
            .get(node.byte_range())
            .and_then(|name| ctx.tuple_of(name, scope_idx))
            .map_or(0, |items| items.len()),
        _ => 0,
    }
}

/// Whether the name read at `at` is provably an array rather than a tuple
/// carry: it has a non-scalar shape annotation, or every assignment to it in
/// its scope is an array expression. Flow-insensitive, like `name_is_scalar`.
fn name_is_array(
    at: Node,
    name: &str,
    scope_idx: usize,
    ctx: &ShapeCtx,
    visiting: &mut Vec<(usize, String)>,
) -> bool {
    if ctx.original_shapes[scope_idx].get(name).is_some_and(|shape| !shape.is_empty()) {
        return true;
    }
    match nearest_binding(at, name, ctx) {
        (_, NameBinding::Unbound) => false,
        (owner, NameBinding::Opaque) => {
            ctx.inner_arrays.contains(&(owner.id(), name.to_string()))
                || ctx.given_argument(owner, name).is_some_and(|given| is_array_expr(given, ctx, visiting))
        }
        (owner, NameBinding::Values(values)) => {
            let key = (owner.id(), name.to_string());
            checked_name(NameCheck::Array, key, true, ctx, visiting, |visiting| {
                values.iter().all(|v| is_array_expr(*v, ctx, visiting))
            })
        }
    }
}

/// Whether `node` is provably one array: arithmetic on an array, a name that
/// is an array, a numpy, jax or torch constructor or elementwise function, or
/// a shape-only method on an array. Anything else may return a tuple.
fn is_array_expr(node: Node, ctx: &ShapeCtx, visiting: &mut Vec<(usize, String)>) -> bool {
    let text = |n: Node| n.utf8_text(ctx.text.as_bytes()).unwrap_or("");
    match node.kind() {
        "parenthesized_expression" => node
            .named_child(0)
            .is_some_and(|inner| is_array_expr(inner, ctx, visiting)),
        "unary_operator" => node
            .child_by_field_name("argument")
            .is_some_and(|operand| is_array_expr(operand, ctx, visiting)),
        "binary_operator" => ["left", "right"].iter().any(|side| {
            node.child_by_field_name(side)
                .is_some_and(|operand| is_array_expr(operand, ctx, visiting))
        }),
        "identifier" => ctx.links.scope_index.lookup(node.start_byte())
            .is_some_and(|scope_idx| name_is_array(node, text(node), scope_idx, ctx, visiting)),
        "subscript" => node
            .child_by_field_name("value")
            .is_some_and(|value| is_array_expr(value, ctx, visiting)),
        "attribute" => {
            node.child_by_field_name("attribute").is_some_and(|field| matches!(text(field), "T" | "mT"))
                && node.child_by_field_name("object").is_some_and(|object| is_array_expr(object, ctx, visiting))
        }
        "call" => {
            let Some(func) = node.child_by_field_name("function") else {
                return false;
            };
            if func.kind() == "attribute"
                && let Some(obj) = func.child_by_field_name("object")
                && !is_imported(ctx.imports.at(obj.start_byte()), text(obj))
                && is_array_expr(obj, ctx, visiting)
            {
                return func.child_by_field_name("attribute").is_some_and(|method| {
                    matches!(
                        text(method),
                        "reshape" | "view" | "transpose" | "permute" | "astype" | "flatten"
                            | "ravel" | "squeeze" | "unsqueeze" | "clone" | "detach" | "copy"
                            | "contiguous" | "expand" | "float" | "double" | "long" | "int"
                    )
                });
            }
            let resolved = resolve_call_target(text(func), ctx.imports.at(func.start_byte()));
            let Some((name, module)) = resolved.parts.split_last() else {
                return false;
            };
            if matches!(module, [m] if m == "numpy" || m == "torch")
                || module == ["jax", "numpy"]
                || module == ["jax", "random"]
            {
                is_shape_preserving_call(&resolved)
                    || matches!(
                        name.as_str(),
                        "zeros" | "ones" | "empty" | "full" | "zeros_like" | "ones_like"
                            | "empty_like" | "full_like" | "rand" | "randn" | "randint"
                            | "rand_like" | "randn_like" | "arange" | "linspace" | "logspace" | "geomspace" | "eye"
                            | "identity" | "array" | "asarray" | "tensor" | "reshape"
                            | "transpose" | "matmul" | "einsum" | "concatenate" | "concat"
                            | "cat" | "stack" | "squeeze" | "unsqueeze" | "expand_dims"
                            | "swapaxes" | "moveaxis" | "broadcast_to" | "tile" | "repeat"
                            | "flip" | "roll" | "tril" | "triu" | "outer" | "normal"
                            | "uniform" | "bernoulli" | "sum" | "mean" | "prod" | "std" | "var"
                            | "cumsum" | "cumprod" | "percentile" | "quantile" | "nanpercentile"
                            | "nanquantile"
                    )
            } else {
                false
            }
        }
        _ => false,
    }
}

/// The element nodes of a tuple/list literal RHS (`x, y` / `(x, y)` /
/// `[x, y]`, parentheses peeled), or `None` when the RHS is anything else.
fn literal_elements(rhs: Node) -> Option<Vec<Node>> {
    let mut node = rhs;
    while node.kind() == "parenthesized_expression" {
        node = node.named_child(0)?;
    }
    if !matches!(node.kind(), "expression_list" | "tuple" | "list") {
        return None;
    }
    Some(
        (0..node.named_child_count())
            .filter_map(|i| node.named_child(i as u32))
            .filter(|c| c.kind() != "comment")
            .collect(),
    )
}

/// Per-target shapes for `a, b = x, y` and its starred forms. Every element is
/// evaluated first and only then bound by the caller, so `a, b = b, a` reads
/// the old values. `None` when the lengths cannot match, an element is
/// splatted, or the pattern has more than one star: Python raises or the
/// split is unknowable, so every target goes unknown.
fn tuple_literal_shapes(
    targets: &[TupleTarget],
    elems: &[Node],
    ctx: &mut ShapeCtx,
) -> Option<Vec<Option<Vec<String>>>> {
    if elems.iter().any(|e| e.kind() == "list_splat") {
        return None;
    }
    let mut stars = targets
        .iter()
        .enumerate()
        .filter(|(_, t)| matches!(t, TupleTarget::Star(_)))
        .map(|(i, _)| i);
    let star = stars.next();
    if stars.next().is_some() {
        return None;
    }
    match star {
        None if elems.len() != targets.len() => return None,
        Some(_) if elems.len() + 1 < targets.len() => return None,
        _ => {}
    }

    // Target index each element feeds; `None` for elements the star absorbs.
    let target_of = |ei: usize| match star {
        Some(k) if ei < k => Some(ei),
        Some(k) if ei >= elems.len() - (targets.len() - k - 1) => {
            Some(targets.len() - (elems.len() - ei))
        }
        Some(_) => None,
        None => Some(ei),
    };

    let mut shapes: Vec<Option<Vec<String>>> = vec![None; targets.len()];
    for (ei, elem) in elems.iter().enumerate() {
        let errors_before = ctx.errors.len();
        let target = target_of(ei);
        let nested = matches!(target.map(|ti| &targets[ti]), Some(TupleTarget::Nested(_)));
        let shape = match ctx.links.scope_index.lookup(elem.start_byte()) {
            Some(scope_idx) if nested => carry_shape(*elem, scope_idx, ctx),
            _ => shape_of_expression(*elem, ctx),
        };
        let name = match target.map(|ti| &targets[ti]) {
            Some(TupleTarget::Name(Some(n))) => n.clone(),
            Some(TupleTarget::Nested(inner)) => {
                inner.iter().flatten().next().cloned().unwrap_or_default()
            }
            _ => String::new(),
        };
        name_errors(ctx, errors_before, &name);
        let Some(ti) = target else { continue };
        // A nested target unpacks its element: only a tuple/list literal
        // shares one shape across its parts, a tensor splits along axis 0.
        let unpackable = !matches!(targets[ti], TupleTarget::Nested(_))
            || literal_elements(*elem).is_some();
        if unpackable {
            shapes[ti] = shape;
        }
    }
    Some(shapes)
}

/// The dims of `x` for the RHS `x.shape`, when `x` has a known shape.
fn shape_attribute_dims(rhs: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    // torch: `x.size()` with no argument is `x.shape`.
    let (attribute, name) = match rhs.kind() {
        "call" if rhs.child_by_field_name("arguments")?.named_child_count() == 0 => {
            (rhs.child_by_field_name("function")?, "size")
        }
        _ => (rhs, "shape"),
    };
    if attribute.kind() != "attribute" {
        return None;
    }
    let attr = attribute.child_by_field_name("attribute")?;
    if attr.utf8_text(ctx.text.as_bytes()).ok()? != name {
        return None;
    }
    shape_of_expression(attribute.child_by_field_name("object")?, ctx)
}

/// Compute one shape per element of a tuple-unpacked RHS. Returns `None` if the
/// RHS isn't a multi-output form we model. Per-element `None` means "skip this
/// target" (e.g. an integer dim from `x.shape`).
///
/// Modelled forms:
/// - `x.shape` → one zero-rank (scalar) element per dim of `x`.
/// - `jnp.split` / `np.split` / `array_split` / `tensor_split` → the per-array
///   shapes from `compute_split_shapes`.
///
/// Other multi-output functions (`meshgrid`, `svd`, `eig`, …) are not modelled
/// yet and fall through to `None`.
fn tuple_rhs_shapes(
    rhs: Node,
    targets: &[TupleTarget],
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<Option<Vec<String>>>> {
    let n_targets = targets.len();
    match rhs.kind() {
        // `final_mean, final_var = final_carry` / `h_final, c_final =
        // carry_final` — unpacking a plain variable that itself holds a
        // homogeneous-shape tuple carry (bound via `shape_of_tuple`'s
        // same-shape rule, e.g. from a preceding `final_carry, _ =
        // jax.lax.scan(...)`). Every unpacked name gets that one shape, same
        // convention as `TupleTarget::Nested` for a single-statement `(h, c)`
        // pattern. A name that is provably an array unpacks along its first
        // dim (`a, b = x` with `x` `[2, 4]` gives `[4]` each). Any other name
        // could be either, so it stays unknown.
        "identifier" => {
            let name = rhs.utf8_text(ctx.text.as_bytes()).ok()?;
            if let Some(items) = ctx.tuple_items.get(&(scope_idx, name.to_string())) {
                return fit_pieces_some(items.clone(), targets);
            }
            if let Some(shape) = ctx.carry_element(name, scope_idx) {
                let len = ctx.tuple_carries.get(&(scope_idx, name.to_string())).copied().unwrap_or(0);
                let star = targets.iter().any(|t| matches!(t, TupleTarget::Star(_)));
                if len > 0 && !star && len != n_targets {
                    return None;
                }
                return Some((0..n_targets).map(|_| Some(shape.clone())).collect());
            }
            if let Some(items) = named_tuple_items(rhs, ctx) {
                return fit_pieces_some(items, targets);
            }
            let shape = ctx.resolve_shape(name, scope_idx)?;
            if !name_is_array(rhs, name, scope_idx, ctx, &mut Vec::new()) {
                return None;
            }
            array_rows(&shape, targets)
        }
        // `aw, ax, ay, az = jnp.moveaxis(a, -1, 0)` and `u, v = a.T`.
        "subscript" if let Some(items) = grid_items(rhs, ctx) => fit_pieces(items, targets),
        "attribute" | "subscript" => expression_rows(rhs, targets, ctx),
        "call" => {
            let func = unjitted(rhs.child_by_field_name("function")?, ctx);
            let target = func.utf8_text(ctx.text.as_bytes()).ok()?;
            let args_node = rhs.child_by_field_name("arguments")?;
            let text = ctx.text;
            let raw_args = || extract_call_arguments(args_node, text).ok();

            // Method-call tuple forms on a plain local receiver: `values,
            // indices = x.topk(k)`, `a, b, c = x.chunk(3)`, `a, b =
            // x.unbind(0)`, `a, b = x.split(2)`, `values, indices =
            // x.kthvalue(k)` / `x.median(dim=1)` / `x.mode(dim=1)`.
            // Distinguished from a qualified free-function path (receiver is
            // an import alias like `jnp`) and from the `self.<attr>` layer
            // case below (handled separately) by requiring the receiver be a
            // plain, non-`self`, non-imported identifier, or a call with a
            // shape: `self.qkv(x).chunk(3, dim=-1)`.
            if func.kind() == "attribute"
                && let Some(obj) = func.child_by_field_name("object")
                && matches!(obj.kind(), "identifier" | "call")
                && let Ok(receiver) = obj.utf8_text(ctx.text.as_bytes())
                && receiver != "self"
                && (obj.kind() == "call" || !is_imported(ctx.imports.at(obj.start_byte()), receiver))
                && let Some(method_name_node) = func.child_by_field_name("attribute")
                && let Ok(method_name) = method_name_node.utf8_text(ctx.text.as_bytes())
                && let Some(known) = classify_method_call(method_name)
                && matches!(
                    known,
                    KnownFunction::TopK
                        | KnownFunction::Chunk
                        | KnownFunction::Unbind
                        | KnownFunction::TorchSplit
                        | KnownFunction::KthValue
                        | KnownFunction::MedianDim
                )
            {
                let raw_args = raw_args()?;
                let receiver = match obj.kind() {
                    "call" => {
                        let shape = shape_of_expression(obj, ctx)?;
                        ctx.bind_synthetic(shape, scope_idx, obj.start_byte(), receiver)
                    }
                    _ => receiver.to_string(),
                };
                let mut method_args = Vec::with_capacity(raw_args.len() + 1);
                method_args.push(CallArgument::Positional { value: receiver });
                method_args.extend(raw_args);
                return tuple_multi_output_shapes(
                    &known,
                    &method_args,
                    args_node,
                    targets,
                    scope_idx,
                    ctx,
                );
            }

            // `loss, grads = jax.value_and_grad(f)(x)`.
            if func.kind() == "call"
                && let Some(grad) = grad_transform(func, args_node, scope_idx, ctx)
            {
                let names = targets.iter().all(|target| matches!(target, TupleTarget::Name(_)));
                return match (grad.with_value, grad.has_aux) {
                    (true, true) if n_targets == 2 => Some(vec![None, grad.gradient]),
                    (true, false) if n_targets == 2 && names => Some(vec![grad.value, grad.gradient]),
                    (false, true) if n_targets == 2 && names => Some(vec![grad.gradient, grad.aux]),
                    _ => None,
                };
            }

            // The layer of `self.<attr>` or of a local name in scope.
            let call_layer = match target.strip_prefix("self.") {
                Some(attr) => ctx.self_attr_layer_at(attr, rhs.start_byte()),
                None if func.kind() == "identifier" => {
                    ctx.local_layer(rhs.start_byte(), target)
                        .map(|record| ctx.layer_at(&record.kind, record.byte_position))
                }
                None => None,
            };

            // `attn_out, attn_weights = self.attn(q, k, v)` where self.attn
            // is a torch MultiheadAttention built in __init__: output has the
            // query's shape; `attention_weights` gives the weights. equinox
            // returns the output only.
            if let Some(layer @ LayerKind::MultiheadAttention { returns_weights, .. }) = call_layer.clone() {
                if n_targets != 2 || !returns_weights {
                    return None;
                }
                let args = raw_args()?;
                let argument = |name: &str, position: usize, default: &'static str| {
                    let keyword = args.iter().find_map(|arg| match arg {
                        CallArgument::Keyword { name: n, value } if n == name => Some(value.trim()),
                        _ => None,
                    });
                    keyword.or_else(|| positional_values(&args).nth(position).map(str::trim)).unwrap_or(default)
                };
                let need_weights = argument("need_weights", 4, "True");
                let average = argument("average_attn_weights", 6, "True");
                let mut positionals = positional_values(&args);
                let query = positionals.next()?;
                let key = positionals.next().unwrap_or(query);
                let query_shape = ctx.resolve_shape(query, scope_idx)?;
                if query_shape.len() < 2 {
                    return None;
                }
                let weights = ctx.resolve_shape(key, scope_idx).and_then(|key_shape| {
                    crate::layers::attention_weights(&layer, &query_shape, &key_shape, need_weights, average)
                });
                return Some(vec![Some(query_shape), weights]);
            }

            // `out, h = self.gru(x)` / `out, (h, c) = self.lstm(x)` —
            // self.<attr> resolves to a torch RNN full-sequence layer
            // (`LayerKind::Rnn`) built in `__init__`; `rnn_outputs` gives the
            // shapes. Element 1 of an LSTM is the `(h, c)` pair: only a nested
            // target binds it, and only when `h` and `c` share one shape. An
            // LSTM cell (`h, c = self.cell(x, (h0, c0))`) binds both names to
            // its output: last dim -> `hidden_size`, min rank 1. The other
            // cells return one tensor.
            if let Some(layer) = call_layer
                && let LayerKind::Rnn { name, input_size, hidden_size, .. }
                | LayerKind::RnnCell { name, input_size, hidden_size, .. } = &layer
            {
                let cell = matches!(layer, LayerKind::RnnCell { .. });
                if n_targets != 2 || hidden_size.contains(UNPROVEN_DIM) || (cell && name != "LSTMCell") {
                    return None;
                }
                let input_shape = shape_of_expression(find_positional_arg_node(args_node, 0)?, ctx)?;
                if input_shape.len() < if cell { 1 } else { 2 } || crate::layers::dims_provably_mismatch(input_size, input_shape.last()?) {
                    return None;
                }
                let mut output = input_shape.clone();
                if cell {
                    *output.last_mut()? = hidden_size.clone();
                    return Some(vec![Some(output.clone()), Some(output)]);
                }
                if input_shape.len() > 3 {
                    return None;
                }
                let outputs = crate::layers::rnn_outputs(&layer, &input_shape);
                if outputs.output.contains(UNPROVEN_DIM) {
                    return None;
                }
                *output.last_mut()? = outputs.output;
                let nested = matches!(targets[1], TupleTarget::Nested(_));
                let state = match (name.as_str(), nested) {
                    ("LSTM", true) if outputs.hidden == outputs.cell => outputs.hidden,
                    ("LSTM", _) | (_, true) => None,
                    _ => outputs.hidden,
                };
                let state = state.filter(|state| !state.iter().any(|dim| dim.contains(UNPROVEN_DIM)));
                return Some(vec![Some(output), state]);
            }

            // `a, b = f(x)`, `a, b = self.m(x)`, `a, b = self.enc(x)`, and
            // `a, b = model.apply(variables, x)`: the items of the tuple that
            // the one `return` of a function of this file gives.
            if let Some(callee) = user_callee(rhs, ctx) {
                return fit_pieces_some(user_tuple_items(rhs, &callee, scope_idx, ctx)?, targets);
            }

            let resolved = resolve_call_target(target, ctx.imports.at(rhs.start_byte()));
            let known = classify_known_function(&resolved);

            // torch: `values, indices = torch.max(x, dim)` and `x.max(dim=1)`
            // give two arrays of the reduced shape. `torch.sort(x)` and
            // `x.sort()` give two arrays of the shape of `x`.
            let method = (func.kind() == "attribute")
                .then(|| func.child_by_field_name("attribute").and_then(|name| ctx.text.get(name.byte_range())))
                .flatten();
            let receiver = func.child_by_field_name("object").filter(|object| {
                ctx.text.get(object.byte_range()).is_some_and(|name| !is_imported(ctx.imports.at(object.start_byte()), name))
            });
            let torch_pair = match (&known, method, receiver) {
                (Some(KnownFunction::TorchMaxMin), ..) => Some(("max", None)),
                (Some(KnownFunction::TorchSort), ..) => Some(("sort", None)),
                (None, Some(method @ ("max" | "min" | "sort")), Some(receiver)) => {
                    // The method of numpy and jax gives one array.
                    if method_backend(ctx) != FileBackend::Torch && !is_torch_value(receiver, ctx, &mut Vec::new()) {
                        return expression_rows(rhs, targets, ctx);
                    }
                    Some((if method == "sort" { "sort" } else { "max" }, Some(receiver)))
                }
                _ => None,
            };
            if let Some((kind, receiver)) = torch_pair {
                if n_targets != 2 {
                    return None;
                }
                let mut args = resolve_call_args(raw_args()?, args_node, scope_idx, ctx)?;
                let input = match receiver {
                    Some(receiver) => {
                        let shape = shape_of_expression(receiver, ctx)?;
                        let text = ctx.text.get(receiver.byte_range()).unwrap_or_default();
                        let name = ctx.bind_synthetic(shape, scope_idx, receiver.start_byte(), text);
                        args.insert(0, CallArgument::Positional { value: name.clone() });
                        name
                    }
                    None => positional_values(&args).next()?.to_string(),
                };
                let shape = if kind == "sort" {
                    ctx.scope_shapes(scope_idx).shape(&input).cloned()?
                } else {
                    let dim = args.iter().skip(1).any(|arg| match arg {
                        CallArgument::Positional { value } => value.trim().parse::<i64>().is_ok(),
                        CallArgument::Keyword { name, .. } => name == "dim",
                    });
                    if !dim {
                        return None;
                    }
                    let reduction = KnownFunction::Reduction { axis: 1, keepdims: Some(2), q: None };
                    let result = apply_known_function(&reduction, &args, &ctx.scope_shapes(scope_idx));
                    ctx.check(result, "", args_node.range())??
                };
                return Some(vec![Some(shape.clone()), Some(shape)]);
            }

            // `final_carry, ys = jax.lax.scan(body, init, xs)` — the carry is
            // invariant, so final_carry gets init's shape. `init` is
            // evaluated as a real node (not just an identifier lookup) so an
            // inline tuple carry (`scan(body, (h0, c0), xs)`) or a
            // previously-bound tuple-literal variable (`init = (mean0,
            // var0)`) both resolve via `shape_of_tuple`'s homogeneous-shape
            // rule, same as a plain single-array carry. `ys` needs the
            // body's per-step output shape: when `body` is a same-file
            // function/closure, seed its params (carry <- init's shape, the
            // per-step element <- `xs`'s shape minus its leading axis) and
            // evaluate its body lazily (`scan_body_ys_shape`); `ys` is then
            // the body's second return element with `xs`'s leading dim
            // prepended. Anything not modelled (qualified/`self.` body,
            // missing `xs`, un-traceable body return, …) evicts any stale
            // `ys` binding rather than guessing.
            if matches!(known, Some(KnownFunction::Scan)) {
                if n_targets != 2 {
                    return None;
                }
                let body_node = find_keyword_arg_node(args_node, "f", ctx.text.as_bytes())
                    .and_then(|kw| kw.child_by_field_name("value"))
                    .or_else(|| find_positional_arg_node(args_node, 0));
                let init_node = scan_init_node(args_node, ctx.text)?;
                let init_is_tuple = is_tuple_value(init_node, scope_idx, ctx);
                let init_items = init_is_tuple.then(|| scan_carry_items(rhs, scope_idx, ctx)).flatten();
                let init_shape = match init_items {
                    Some(_) => None,
                    None => carry_shape(init_node, scope_idx, ctx),
                };
                let init_tree = if init_shape.is_none() { value_of(init_node, ctx).1 } else { None };
                if init_shape.is_none() && init_items.is_none() && init_tree.is_none() {
                    return None;
                }
                let xs_node = find_keyword_arg_node(args_node, "xs", ctx.text.as_bytes())
                    .and_then(|kw| kw.child_by_field_name("value"))
                    .or_else(|| find_positional_arg_node(args_node, 2));

                // `xs=None` steps `length` times, and the body gets `None`.
                let length = find_keyword_arg_node(args_node, "length", ctx.text.as_bytes())
                    .and_then(|kw| kw.child_by_field_name("value"))
                    .or_else(|| find_positional_arg_node(args_node, 3))
                    .and_then(|length| match length.kind() {
                        "integer" => ctx.text.get(length.byte_range())?.parse::<usize>().ok(),
                        "identifier" => integer_constant(length, ctx.text.get(length.byte_range())?, ctx)?.parse().ok(),
                        _ => None,
                    });
                let (ys_shape, ys_tree) = match (body_node, xs_node) {
                    (Some(body_node), Some(xs_node)) => {
                        let xs = if xs_node.kind() == "none" { Err(length) } else { Ok(xs_node) };
                        scan_body_ys_shape(
                            body_node,
                            init_shape.as_deref(),
                            init_items,
                            init_tree.clone(),
                            init_is_tuple,
                            xs,
                            rhs.start_byte(),
                            ctx,
                        )
                        .unwrap_or_default()
                    }
                    _ => (None, None),
                };
                // The carry keeps its shapes.
                let trees = [(Some(0), init_tree), (Some(1), ys_tree)];
                let trees = trees.into_iter().filter_map(|(at, tree)| Some((at, tree?))).collect();
                ctx.last_trees = Some((args_node.start_byte(), trees));

                return Some(vec![init_shape, ys_shape]);
            }

            // JAX tuple returns use the same validation as single-name calls,
            // but keep each output distinct. Resolve inline array expressions.
            if matches!(known, Some(KnownFunction::LaxTopK | KnownFunction::QrMultiply)) {
                let raw_args = raw_args()?;
                let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
                let result = if matches!(known, Some(KnownFunction::LaxTopK)) {
                    crate::known_functions::compute_top_k_shape(&args, &ctx.scope_shapes(scope_idx))
                        .map(|shape| shape.map(|s| vec![s.clone(), s]))
                } else {
                    crate::known_functions::compute_qr_multiply_shapes(&args, &ctx.scope_shapes(scope_idx))
                };
                let outputs = ctx.check(result, "", args_node.range())??;
                return (outputs.len() == n_targets).then(|| outputs.into_iter().map(Some).collect());
            }

            // `sorted_keys, sorted_values = jax.lax.sort_key_val(keys, values)`
            // — each output preserves its own operand's shape.
            if matches!(known, Some(KnownFunction::LaxSortKeyVal)) {
                if n_targets != 2 {
                    return None;
                }
                let args = raw_args()?;
                let mut positionals = positional_values(&args);
                let keys = positionals.next()?;
                let values = positionals.next()?;
                let keys_shape = ctx.resolve_shape(keys, scope_idx)?;
                let values_shape = ctx.resolve_shape(values, scope_idx)?;
                return Some(vec![Some(keys_shape), Some(values_shape)]);
            }

            // `a, b, c = np.hsplit(x, 3)` / `vsplit` / `dsplit` — like
            // `split` but the axis is implied by the function name, not an
            // argument.
            if matches!(
                known,
                Some(KnownFunction::HSplit | KnownFunction::VSplit | KnownFunction::DSplit)
            ) {
                let args = raw_args()?;
                let result = compute_fixed_axis_split_shapes(&known?, &args, &ctx.scope_shapes(scope_idx));
                return Some(ctx.check(result, "", args_node.range())??.into_iter().map(Some).collect());
            }

            // `packed, ps = einops.pack([...], pattern)` — the packed array
            // gets a real shape (restricted case, see
            // `compute_einops_pack_shape`); `ps` (packed_shapes) is a list
            // of shape-tuples, not an array, so it's always `None`.
            if matches!(known, Some(KnownFunction::EinopsPack)) {
                if n_targets != 2 {
                    return None;
                }
                let args = raw_args()?;
                let result = compute_einops_pack_shape(&args, &ctx.scope_shapes(scope_idx));
                return Some(vec![ctx.check(result, "", args_node.range())?, None]);
            }

            // `a, b, ... = einops.unpack(packed, ps, pattern)` — genuinely
            // dynamic (depends on the runtime `ps` value); conservatively
            // unknown for every target.
            if matches!(known, Some(KnownFunction::EinopsUnpack)) {
                if n_targets == 0 {
                    return None;
                }
                return Some(vec![None; n_targets]);
            }

            if matches!(
                known,
                Some(
                    KnownFunction::AtLeast1D
                        | KnownFunction::AtLeast2D
                        | KnownFunction::AtLeast3D
                        | KnownFunction::BroadcastArrays
                )
            ) {
                let raw_args = raw_args()?;
                if raw_args.len() != n_targets
                    || raw_args
                        .iter()
                        .any(|arg| !matches!(arg, CallArgument::Positional { .. }))
                {
                    return None;
                }
                let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
                let known = known.as_ref()?;
                if matches!(known, KnownFunction::BroadcastArrays) {
                    let result = apply_known_function(known, &args, &ctx.scope_shapes(scope_idx));
                    return Some(vec![Some(ctx.check(result, "", args_node.range())??); n_targets]);
                }
                if n_targets < 2 {
                    return None;
                }
                let mut shapes = Vec::with_capacity(n_targets);
                for arg in &args {
                    let result = apply_known_function(known, std::slice::from_ref(arg), &ctx.scope_shapes(scope_idx));
                    shapes.push(Some(ctx.check(result, "", args_node.range())??));
                }
                return Some(shapes);
            }

            // `u, s, vt = np.linalg.svd(a, full_matrices=False)`, `q, r = qr(a)`,
            // `w, v = eigh(x.T @ x)`, `x, res, rank, sv = lstsq(a, b)`,
            // `gx, gy = meshgrid(a, b)`, `hist, edges = histogram(x, bins=10)`.
            // `i, j = jnp.nonzero(x)` and `i, j = jnp.where(x)`.
            if let Some((known, resolved)) = known_tuple_function(rhs, ctx) {
                return fit_pieces_some(known_tuple_items(&known, &resolved, rhs, scope_idx, ctx)?, targets);
            }

            // `values, indices = torch.topk(x, 3)` / `torch.chunk(x, 3)` /
            // `torch.unbind(x)` / `torch.kthvalue(x, 2)` /
            // `torch.median(x, dim=1)` / `torch.mode(x, dim=1)` /
            // `torch.split(x, 3, dim=0)` — the qualified free-function forms
            // of the method-call dispatch handled at the top of this arm.
            if matches!(
                known,
                Some(
                    KnownFunction::TopK
                        | KnownFunction::MinMax
                        | KnownFunction::Chunk
                        | KnownFunction::Unbind
                        | KnownFunction::KthValue
                        | KnownFunction::MedianDim
                        | KnownFunction::TorchSplit
                )
            ) {
                let mut args = raw_args()?;
                if matches!(known, Some(KnownFunction::TopK | KnownFunction::MinMax)) {
                    if let Some((i, input)) = args.iter_mut().enumerate().find(|(_, arg)| {
                        matches!(arg, CallArgument::Positional { .. })
                            || matches!(arg, CallArgument::Keyword { name, .. }
                                if matches!(name.as_str(), "a" | "x" | "input" | "array" | "y"))
                    }) {
                        *input = resolve_call_arg(input.clone(), args_node.named_child(i as u32)?, scope_idx, ctx)?;
                    }
                } else {
                    args = resolve_call_args(args, args_node, scope_idx, ctx)?;
                }
                return tuple_multi_output_shapes(&known?, &args, args_node, targets, scope_idx, ctx);
            }

            if !matches!(known, Some(KnownFunction::Split | KnownFunction::ArraySplit)) {
                return expression_rows(rhs, targets, ctx);
            }
            let args = raw_args()?;
            let result = if matches!(known, Some(KnownFunction::ArraySplit)) {
                compute_array_split_shapes(&args, &ctx.scope_shapes(scope_idx))
            } else {
                compute_split_shapes(&args, &ctx.scope_shapes(scope_idx))
            };
            fit_pieces(ctx.check(result, "", args_node.range())??, targets)
        }
        _ => None,
    }
}

/// `a, b = x` for an array `x` of `shape`: each target gets a row. A literal
/// leading dim must equal the number of targets.
fn array_rows(shape: &[String], targets: &[TupleTarget]) -> Option<Vec<Option<Vec<String>>>> {
    if targets.iter().any(|t| matches!(t, TupleTarget::Nested(_))) {
        return None;
    }
    let (first, rest) = shape.split_first()?;
    if first.parse::<usize>().is_ok_and(|rows| rows != targets.len()) {
        return None;
    }
    Some(vec![Some(rest.to_vec()); targets.len()])
}

/// `array_rows` for an expression that `is_array_expr` proves one array.
fn expression_rows(rhs: Node, targets: &[TupleTarget], ctx: &mut ShapeCtx) -> Option<Vec<Option<Vec<String>>>> {
    if !is_array_expr(rhs, ctx, &mut Vec::new()) {
        return None;
    }
    let errors_before = ctx.errors.len();
    let shape = shape_of_expression(rhs, ctx);
    let first = targets.iter().flat_map(TupleTarget::names).next().unwrap_or_default().to_string();
    name_errors(ctx, errors_before, &first);
    array_rows(&shape?, targets)
}

/// What a call of this file runs, in the order of `shape_of_call`.
enum UserCallee {
    /// A function, or a method of the class of the call (`self.m(x)`).
    Function(usize),
    /// The method `callee` of a module of this file: `self.enc(x)`, `model(x)`,
    /// `model.encode(x)`, and flax `model.apply(variables, x)`.
    Module { module: Submodule, callee: usize, flax_apply: bool },
    /// `jax.vmap(f)(xs)` for a callee that gives a tuple.
    Vmapped { callee: Box<UserCallee>, axes: Vec<(InAxes, isize)>, display: String },
}

fn user_callee(call: Node, ctx: &ShapeCtx) -> Option<UserCallee> {
    let func = unjitted(call.child_by_field_name("function")?, ctx);
    let args_node = call.child_by_field_name("arguments")?;
    if func.kind() == "call" {
        let (callable, axes) = collect_vmap_axes(func, ctx)?;
        let display = ctx.text.get(callable.byte_range())?.to_string();
        let callee = callee_of(callable, func, func.start_byte(), ctx).filter(|callee| returns_tuple(callee, ctx))?;
        return Some(UserCallee::Vmapped { callee: Box::new(callee), axes, display });
    }
    callee_of(func, args_node, call.start_byte(), ctx)
}

/// What the callable `func` runs. `args_node` can bind a name of it
/// (`bound_in_expression`).
fn callee_of(func: Node, args_node: Node, byte: usize, ctx: &ShapeCtx) -> Option<UserCallee> {
    let target = ctx.text.get(func.byte_range())?;
    let module = |module: Submodule| {
        let callee = ctx.module_callee(&module)?;
        Some(UserCallee::Module { module, callee, flax_apply: false })
    };
    match func.kind() {
        "identifier" if target == "self" => ctx.self_call_callee(func, byte).map(UserCallee::Function),
        // `is_loop_module` reads the bindings of the scope, so it comes last.
        "identifier" if !bound_in_expression(args_node, target, ctx.text) => {
            let found = match find_callee_scope(target, byte, ctx.links, ctx.scopes) {
                Some(callee) => UserCallee::Function(callee),
                None => module(name_module(func, target, ctx)?)?,
            };
            (!ctx.is_loop_module(func, target)).then_some(found)
        }
        "attribute" => {
            let object = func.child_by_field_name("object")?;
            let method = ctx.text.get(func.child_by_field_name("attribute")?.byte_range())?;
            if ctx.text.get(object.byte_range()) == Some("self") {
                if ctx.self_attr_layer_at(method, func.start_byte()).is_some() {
                    return None;
                }
                if let Some(field) = ctx.submodule_at(method, func.start_byte()) {
                    let Some(Field::One(Module::Local(held))) = field.module.clone() else {
                        return None;
                    };
                    return module(held);
                }
            }
            let is_super = is_super_call(object, ctx.text);
            if method != "__init__"
                && let Some(callee) = ctx.method_callee(object, is_super, method, byte)
            {
                return Some(UserCallee::Function(callee));
            }
            if is_super {
                return None;
            }
            let (module, callee, flax_apply) = held_module_method(object, method, byte, ctx)?;
            if flax_apply && method == "init" {
                return None;
            }
            Some(UserCallee::Module { module, callee, flax_apply })
        }
        "subscript" => module(indexed_module(func, ctx)?),
        _ => None,
    }
}

/// Whether the return annotation of the function of `callee` is a tuple, or
/// its one `return` is a tuple literal and no annotation stands for the body.
fn returns_tuple(callee: &UserCallee, ctx: &ShapeCtx) -> bool {
    let idx = match callee {
        UserCallee::Function(idx) | UserCallee::Module { callee: idx, .. } => *idx,
        UserCallee::Vmapped { callee, .. } => return returns_tuple(callee, ctx),
    };
    let Some(body) = ctx.scope_function_nodes[idx].and_then(|function| function.child_by_field_name("body")) else {
        return false;
    };
    let mut returns = Vec::new();
    collect_own_return_exprs(body, &mut returns);
    ctx.scopes[idx].return_items.is_some()
        || ctx.scopes[idx].return_shape.is_none() && returned_tuples(&returns)
}

/// The most sections that `split_piece` reads.
const MAX_SECTIONS: usize = 256;

/// The shape of each piece of `jnp.split(x, 4)`: the pieces of `N` equal
/// sections share one.
fn split_piece(call: Node, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let func = call.child_by_field_name("function").filter(|_| call.kind() == "call")?;
    let resolved = resolve_call_target(ctx.text.get(func.byte_range())?, ctx.imports.at(func.start_byte()));
    if resolved.parts.last().is_none_or(|name| name != "split") || !matches!(resolved.parts[0].as_str(), "jax" | "numpy") {
        return None;
    }
    let sections = find_positional_arg_node(call.child_by_field_name("arguments")?, 1)?;
    let count: usize = ctx.text.get(sections.byte_range())?.parse().ok().filter(|count| (1..=MAX_SECTIONS).contains(count))?;
    let scope_idx = ctx.links.scope_index.lookup(call.start_byte())?;
    let pieces = tuple_rhs_shapes(call, &vec![TupleTarget::Name(None); count], scope_idx, ctx)?;
    shared_item(&pieces).cloned()
}

/// The items of the tuple that the call `call` of `callee` gives.
fn user_tuple_items(
    call: Node,
    callee: &UserCallee,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<Option<Vec<String>>>> {
    let args_node = call.child_by_field_name("arguments")?;
    let display = ctx.text.get(call.child_by_field_name("function")?.byte_range())?;
    let raw_args = |ctx: &mut ShapeCtx| {
        let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
        resolve_call_args(raw_args, args_node, scope_idx, ctx)
    };
    let args = match callee {
        UserCallee::Module { flax_apply, .. } => held_module_args(args_node, *flax_apply, scope_idx, ctx)?,
        UserCallee::Function(idx) if ctx.is_transformed(*idx) => return None,
        UserCallee::Function(_) => raw_args(ctx)?,
        UserCallee::Vmapped { callee, axes, display } => {
            let args = raw_args(ctx)?;
            return vmapped_items(&args, axes, scope_idx, args_node, ctx, |peeled, ctx| {
                user_tuple_call(callee, display, peeled, args_node, args_node.start_byte(), scope_idx, ctx)
            });
        }
    };
    user_tuple_call(callee, display, &args, args_node, call.start_byte(), scope_idx, ctx)
}

/// The items of the tuple that `callee` gives for the arguments `args`.
fn user_tuple_call(
    callee: &UserCallee,
    display: &str,
    args: &[CallArgument],
    args_node: Node,
    call_byte: usize,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<Option<Vec<String>>>> {
    match callee {
        UserCallee::Function(idx) => {
            if ctx.is_transformed(*idx) {
                return None;
            }
            let args = without_array_names(args, args_node, scope_idx, ctx);
            let body = apply_seeded_user_tuple(*idx, call_byte, &args, scope_idx, ctx);
            let Some(annotation) = ctx.scopes[*idx].return_items.clone() else {
                return body;
            };
            let bound = bound_parameters(ctx.scope_function_nodes[*idx]?, ctx.text, &args);
            let ints = ctx.int_arguments(*idx, &args, call_byte);
            let declared = &ctx.original_shapes[*idx];
            let result = bind_call(&ctx.scopes[*idx], declared, display, &bound, &ctx.scope_shapes(scope_idx), &ints);
            let binding = ctx.check(result, display, args_node.range())??;
            let body = body.filter(|body| body.len() == annotation.len()).unwrap_or_else(|| vec![None; annotation.len()]);
            let in_caller = |shape: Vec<String>| callee_dims_in_caller(&shape, &binding, &|_| true);
            Some(annotation.into_iter().zip(body).map(|(item, body)| item.map(in_caller).or(body)).collect())
        }
        UserCallee::Module { module, callee, .. } => {
            let range = args_node.range();
            match submodule_scope_result(module, *callee, display, args, call_byte, scope_idx, range, ctx)? {
                Returned::Items(items) => Some(items),
                Returned::One(_) => None,
            }
        }
        UserCallee::Vmapped { .. } => None,
    }
}

/// The item that the subscript `node` (`p[i]`) of a tuple `value` with `len`
/// items picks. Only one integer literal in range picks one.
fn tuple_index(node: Node, value: Node, len: usize, text: &str) -> Option<usize> {
    let mut cursor = node.walk();
    let indices: Vec<Node> = node
        .named_children(&mut cursor)
        .filter(|child| child.id() != value.id() && child.kind() != "comment")
        .collect();
    let [index] = indices[..] else {
        return None;
    };
    let at = text.get(index.byte_range())?.parse::<i64>().ok()?;
    let at = if at < 0 { at + len as i64 } else { at };
    usize::try_from(at).ok().filter(|at| *at < len)
}

/// The shape of each target of `a, *r, b = <pieces>`. Python raises when
/// the count does not fit, so then no target has a shape. A star or a
/// nested target gets no shape: a list, or a piece unpacked again.
fn fit_pieces(pieces: Vec<Vec<String>>, targets: &[TupleTarget]) -> Option<Vec<Option<Vec<String>>>> {
    let star = targets.iter().position(|t| matches!(t, TupleTarget::Star(_)));
    let fits = match star {
        None => pieces.len() == targets.len(),
        Some(_) => pieces.len() + 1 >= targets.len(),
    };
    if !fits {
        return None;
    }
    let after = star.map_or(0, |k| targets.len() - k - 1);
    let front = star.unwrap_or(targets.len());
    let mut pieces = pieces.into_iter().map(Some).collect::<Vec<_>>();
    let back = pieces.split_off(pieces.len() - after);
    pieces.truncate(front);
    let mut out: Vec<Option<Vec<String>>> = pieces;
    if star.is_some() {
        out.push(None);
    }
    out.extend(back);
    for (shape, target) in out.iter_mut().zip(targets) {
        if matches!(target, TupleTarget::Nested(_)) {
            *shape = None;
        }
    }
    Some(out)
}

/// `fit_pieces` for items that can have no shape.
fn fit_pieces_some(items: Vec<Option<Vec<String>>>, targets: &[TupleTarget]) -> Option<Vec<Option<Vec<String>>>> {
    let star = targets.iter().any(|target| matches!(target, TupleTarget::Star(_)));
    let of_name = |(item, target): (Option<Vec<String>>, &TupleTarget)| item.filter(|_| matches!(target, TupleTarget::Name(_)));
    (!star && items.len() == targets.len()).then(|| items.into_iter().zip(targets).map(of_name).collect())
}

/// The values of the positional arguments, as written.
fn positional_values(args: &[CallArgument]) -> impl Iterator<Item = &str> {
    args.iter().filter_map(|a| match a {
        CallArgument::Positional { value } => Some(value.as_str()),
        _ => None,
    })
}

/// Shared math for tuple-unpacked `topk`/`chunk`/`unbind`/`kthvalue`/
/// `median`/`mode` calls, in either their free-function form (`args[0]` is
/// the input) or their method-call form (`args[0]` is the receiver,
/// prepended by the caller) — the argument layout is identical either way.
fn tuple_multi_output_shapes(
    known: &KnownFunction,
    args: &[CallArgument],
    args_node: Node,
    targets: &[TupleTarget],
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<Option<Vec<String>>>> {
    let n_targets = targets.len();
    let range = args_node.range();
    match known {
        KnownFunction::TopK | KnownFunction::KthValue | KnownFunction::MinMax | KnownFunction::MedianDim => {
            if n_targets != 2 {
                return None;
            }
            let positional_count = args
                .iter()
                .filter(|a| matches!(a, CallArgument::Positional { .. }))
                .count();
            let has_dim = positional_count >= 2
                || args
                    .iter()
                    .any(|a| matches!(a, CallArgument::Keyword { name, .. } if name == "dim" || name == "axis"));
            if !has_dim && matches!(known, KnownFunction::MedianDim) {
                // No-dim scalar form (`torch.median(x)`) isn't a 2-tuple.
                return None;
            }
            let result = match known {
                KnownFunction::TopK => apply_known_topk_shape(args, &ctx.scope_shapes(scope_idx)),
                KnownFunction::KthValue => apply_known_kthvalue_shape(args, &ctx.scope_shapes(scope_idx)),
                _ => apply_known_reduction(args, &ctx.scope_shapes(scope_idx)),
            };
            let shape = ctx.check(result, "", range)??;
            Some(vec![Some(shape.clone()), Some(shape)])
        }
        KnownFunction::Unbind => {
            if n_targets == 0 {
                return None;
            }
            let star = targets.iter().any(|t| matches!(t, TupleTarget::Star(_)));
            let result = compute_unbind_shape(args, &ctx.scope_shapes(scope_idx), n_targets, star);
            let shape = ctx.check(result, "", range)??;
            Some(targets.iter().map(|t| matches!(t, TupleTarget::Name(_)).then(|| shape.clone())).collect())
        }
        // `TorchSplit` has real torch semantics (chunk *size*, not section
        // count) — covers both `torch.split(x, ...)` (free function) and
        // `x.split(...)` (method, receiver prepended by the caller).
        // `n_targets` lets the literal-size / symbolic-axis-dim case still
        // bind a chunk list.
        KnownFunction::Chunk | KnownFunction::TorchSplit => {
            let star = targets.iter().any(|t| matches!(t, TupleTarget::Star(_)));
            let result = if matches!(known, KnownFunction::Chunk) {
                compute_chunk_shapes(args, &ctx.scope_shapes(scope_idx))
            } else {
                compute_torch_split_shapes(args, &ctx.scope_shapes(scope_idx), (!star).then_some(n_targets))
            };
            fit_pieces(ctx.check(result, "", range)??, targets)
        }
        _ => None,
    }
}

fn is_tuple_function(known: &KnownFunction) -> bool {
    matches!(
        known,
        KnownFunction::LinalgSvd
            | KnownFunction::LinalgQr
            | KnownFunction::LinalgEig
            | KnownFunction::LinalgSlogdet
            | KnownFunction::LinalgLstsq
            | KnownFunction::Meshgrid
            | KnownFunction::Histogram
            | KnownFunction::Histogram2d
            | KnownFunction::Nonzero
            | KnownFunction::LaxTopK
    )
}

/// The known function of `call` when it returns a tuple.
fn known_tuple_function(call: Node, ctx: &ShapeCtx) -> Option<(KnownFunction, ResolvedTarget)> {
    let func = call.child_by_field_name("function")?;
    let resolved = resolve_call_target(ctx.text.get(func.byte_range())?, ctx.imports.at(func.start_byte()));
    let known = classify_known_function(&resolved)?;
    // `where(x)` is `nonzero(x)`.
    let known = if matches!(known, KnownFunction::Where) {
        let args = extract_call_arguments(call.child_by_field_name("arguments")?, ctx.text).ok()?;
        let rest = args.iter().skip(1).all(|arg| {
            matches!(arg, CallArgument::Keyword { name, .. } if name == "size" || name == "fill_value")
        });
        if !rest || !matches!(args.first(), Some(CallArgument::Positional { .. })) {
            return None;
        }
        KnownFunction::Nonzero
    } else {
        known
    };
    is_tuple_function(&known).then_some((known, resolved))
}

/// The items of the tuple that the known `call` returns (`tuple_outputs`),
/// with inline array arguments resolved.
fn known_tuple_items(
    known: &KnownFunction,
    resolved: &ResolvedTarget,
    call: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<Option<Vec<String>>>> {
    let args_node = call.child_by_field_name("arguments")?;
    let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
    let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
    let torch = resolved.parts.first().is_some_and(|root| root == "torch");
    let clean = |shape: Vec<String>| shape.into_iter().map(without_shape_mark).collect();
    let items = crate::known_functions::tuple_outputs(known, &args, &ctx.scope_shapes(scope_idx), torch)?;
    Some(items.into_iter().map(|item| item.map(clean)).collect())
}

/// Collect the inner expression nodes from return_statement, yield, and
/// assert_statement nodes. These are value-position contexts where
/// shape errors should be detected but no shape is assigned to a variable.
fn collect_value_statements<'a>(
    node: Node<'a>,
    text: &str,
) -> Result<Vec<Node<'a>>, String> {
    let mut result = Vec::new();
    collect_value_statements_recursive(node, text, &mut result)?;
    result.sort_by_key(|n| n.start_byte());
    Ok(result)
}

fn collect_value_statements_recursive<'a>(
    node: Node<'a>,
    text: &str,
    out: &mut Vec<Node<'a>>,
) -> Result<(), String> {
    for i in 0..node.named_child_count() {
        collect_value_statements_of_child(node.named_child(i as u32).unwrap(), text, out)?;
    }
    Ok(())
}

/// The value statements `collect_value_statements_recursive` finds for one
/// child of its node.
fn collect_value_statements_of_child<'a>(
    child: Node<'a>,
    text: &str,
    out: &mut Vec<Node<'a>>,
) -> Result<(), String> {
    match child.kind() {
        "return_statement" | "yield" | "assert_statement" => {
            // The value expression is the first named child.
            // If it's an expression_list (tuple), expand into individual
            // expressions so each element gets evaluated.
            if let Some(expr) = child.named_child(0) {
                if expr.kind() == "expression_list" {
                    for j in 0..expr.named_child_count() {
                        if let Some(elem) = expr.named_child(j as u32) {
                            out.push(elem);
                        }
                    }
                } else {
                    out.push(expr);
                }
            }
        }
        "expression_statement" => {
            // Bare call expressions like `jnp.matmul(x, y)` whose result
            // is discarded.  Also handle yield/return/assert inside
            // expression_statement wrappers.
            // If the immediate child is a call, evaluate it so that
            // shape errors are detected even without an assignment.
            if let Some(expr) = child.named_child(0) {
                match expr.kind() {
                    "call" => out.push(expr),
                    "yield" | "return_statement" | "assert_statement" => {
                        // Unwrap the value expression from these
                        // statement-like wrappers.
                        if let Some(inner) = expr.named_child(0) {
                            if inner.kind() == "expression_list" {
                                for j in 0..inner.named_child_count() {
                                    if let Some(elem) = inner.named_child(j as u32) {
                                        out.push(elem);
                                    }
                                }
                            } else {
                                out.push(inner);
                            }
                        }
                    }
                    _ => {}
                }
            }
            // Don't recurse — assignments inside expression_statement
            // are already handled by collect_assignment_items.
        }
        _ => {
            collect_value_statements_recursive(child, text, out)?;
        }
    }
    Ok(())
}

/// Expand a call to a vmap-bound name.
///
/// `info` describes the vmap binding (wrapped function name, in_axes, out_axes).
/// `args` are the arguments (positional variable names) of the call in the
/// scope `scope_idx`.
///
/// Returns:
/// - `Ok(Some(shape))` — output shape with batch dim prepended.
/// - `Ok(None)` — silently skipped (missing shapes, no annotations, etc.).
/// - `Err(msg)` — shape error (rank mismatch, batch dim disagreement, etc.).
fn apply_vmap_call(
    info: &VmapInfo,
    args: &[CallArgument],
    scope_idx: usize,
    ctx: &ShapeCtx,
) -> Result<Option<Vec<String>>, String> {
    apply_vmap_call_chain(&[(info.in_axes, info.out_axes)], &info.wrapped, info.site, args, scope_idx, ctx)
}

/// The peeled arguments, each with its name, and the size of every peeled axis.
type Peeled<'a> = (Vec<(&'a str, Vec<String>)>, Vec<String>);

/// The positional arguments of a vmapped call with one leading axis peeled per
/// level of `axes`, and the size of each axis. Checks that the arguments agree
/// on every size. `None` when an argument has no shape or there is none.
fn peel_vmap_args<'a>(
    axes: &[(InAxes, isize)],
    args: &'a [CallArgument],
    caller_shapes: &dyn ShapeLookup,
) -> Result<Option<Peeled<'a>>, String> {
    let mut current: Vec<(&str, Vec<String>)> = Vec::new();
    for arg in args {
        let CallArgument::Positional { value } = arg else {
            // Skip non-positional args silently (v1 doesn't pass kwargs through vmap).
            continue;
        };
        let shape = integer_or_shape(value, caller_shapes);
        let Some(shape) = shape.filter(|shape| value.parse::<usize>().is_err() || unmapped_scalar(axes, current.len(), shape)) else {
            // Arg has no known shape — skip silently.
            return Ok(None);
        };
        current.push((value.as_str(), shape));
    }
    if current.is_empty() {
        // No positional args at all — can't determine batch dims.
        return Ok(None);
    }

    let mut batch_dims: Vec<String> = Vec::with_capacity(axes.len());
    let mut conflicts = Conflicts::default();
    for &(in_axes, _) in axes {
        if !in_axes.fits(current.len()) {
            return Ok(None);
        }
        let mut level_dim: Option<String> = None;
        let mut next = Vec::with_capacity(current.len());
        for (position, (name, shape)) in current.iter().enumerate() {
            // `None` in the tuple: the argument goes to each call as it is.
            let Some(axis) = in_axes.of(position, shape) else {
                return Ok(None);
            };
            let Some(axis) = axis else {
                next.push((*name, shape.clone()));
                continue;
            };
            // The position of an axis past a variadic dim is not known.
            if shape.iter().any(|dim| is_variadic_dim(dim)) && fixed_axis(shape, axis).is_none() {
                return Ok(None);
            }
            match peel_batch_dim(shape, axis) {
                Ok((peeled, dim)) => {
                    if let Some(ref existing) = level_dim {
                        if dims_conflict(existing, &dim) {
                            let message = format!("vmap input batch dims disagree: '{}' vs '{}'", existing, dim);
                            conflicts.add(existing, &dim, message)?;
                        }
                    } else {
                        level_dim = Some(dim);
                    }
                    next.push((*name, peeled));
                }
                Err(msg) => {
                    return Err(format!(
                        "vmap: argument '{}' rank insufficient for in_axes={}: {}",
                        name, axis, msg
                    ));
                }
            }
        }
        current = next;
        // No argument is mapped: jax refuses the call.
        let Some(level_dim) = level_dim else {
            return Ok(None);
        };
        batch_dims.push(level_dim);
    }
    conflicts.finish()?;
    Ok(Some((current, batch_dims)))
}

/// Generalized form of `apply_vmap_call` for nested vmaps, e.g.
/// `jax.vmap(jax.vmap(f))(x)`. `axes` holds `(in_axes, out_axes)` pairs
/// ordered outermost-to-innermost — one entry per vmap layer wrapping `f`.
/// Peels one leading batch dim per level (checking cross-argument agreement
/// at each level independently), resolves `f`'s shape on the fully-peeled
/// per-example inputs, then re-prepends the batch dims outward-to-inward
/// in reverse. The callee binds its annotations (`original_shapes`), not the
/// shapes that an earlier call specialized. An `int` parameter has its default,
/// or the argument that no level maps (`ShapeCtx::int_arguments`).
fn apply_vmap_call_chain(
    axes: &[(InAxes, isize)],
    wrapped: &str,
    site: usize,
    args: &[CallArgument],
    scope_idx: usize,
    ctx: &ShapeCtx,
) -> Result<Option<Vec<String>>, String> {
    let (links, scopes) = (ctx.links, &*ctx.scopes);
    let Some((current, batch_dims)) = peel_vmap_args(axes, args, &ctx.scope_shapes(scope_idx))? else {
        return Ok(None);
    };

    // Find the wrapped function's FunctionShapeScope.
    let Some(callee_idx) = find_callee_scope(wrapped, site, links, scopes) else {
        return Ok(None); // wrapped function not found — skip silently
    };
    let Some(original) = ctx.original_shapes.get(callee_idx) else {
        return Ok(None);
    };
    let callee = &FunctionShapeScope { shapes: original.clone(), ..scopes[callee_idx].clone() };

    // If the callee has no jaxtyping annotations at all, skip.
    if callee.shapes.is_empty() && callee.return_shape.is_none() {
        return Ok(None);
    }

    // Map the peeled positional args to the parameters they bind, then bind
    // and substitute.
    let Some(function) = links.function_nodes.get(callee_idx).copied().flatten() else {
        return Ok(None);
    };
    let peeled: Vec<CallArgument> = current
        .iter()
        .map(|(value, _)| CallArgument::Positional { value: value.to_string() })
        .collect();
    let arg_shapes: Vec<(String, Vec<String>)> = bound_parameters(function, links.text, &peeled)
        .into_iter()
        .zip(&current)
        .map(|((param, _), (_, shape))| (param, shape.clone()))
        .collect();
    let arg_shapes: Vec<(&str, Vec<String>)> =
        arg_shapes.iter().map(|(param, shape)| (param.as_str(), shape.clone())).collect();

    // Only an integer that no level maps is the value of each call: a mapped or
    // a keyword argument has the value "", which is no integer.
    let mut shapes = positional_values(args).map(|value| integer_or_shape(value, &ctx.scope_shapes(scope_idx))).enumerate();
    let mut kept = || shapes.next().is_some_and(|(at, shape)| shape.is_some_and(|shape| unmapped_scalar(axes, at, &shape)));
    let given: Vec<CallArgument> = args
        .iter()
        .map(|arg| match arg {
            CallArgument::Positional { value } => {
                CallArgument::Positional { value: if kept() { value.clone() } else { String::new() } }
            }
            CallArgument::Keyword { name, .. } => CallArgument::Keyword { name: name.clone(), value: String::new() },
        })
        .collect();
    let ints = ctx.int_arguments(callee_idx, &given, site);
    let result = bind_and_substitute(callee, wrapped, &arg_shapes, &ints)?;

    // If return_shape is None after substitution, no output to propagate.
    let Some(substituted) = result else {
        return Ok(None);
    };

    // Re-prepend the batch dims, innermost level first.
    let mut output = substituted;
    for (&(_, out_axes), dim) in axes.iter().zip(batch_dims).rev() {
        let Some(batched) = prepend_batch_dim(output, out_axes, dim) else {
            return Ok(None);
        };
        output = batched;
    }

    Ok(Some(output))
}

/// `jax.grad(f)(x, ...)`: the gradient has the shape of the argument that
/// `argnums` names (the first one by default). `has_aux` and `with_logs`
/// (jax 0.12.1) give a tuple, and so does a sequence of `argnums`.
/// `None` when the call is no `jax.grad`, `Some(None)` when it has no shape.
/// `jax.value_and_grad` is a tuple, so one name gets no shape.
fn shape_of_inline_grad(
    inner_call: Node,
    outer_args: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Option<Vec<String>>> {
    let grad = grad_transform(inner_call, outer_args, scope_idx, ctx)?;
    Some(grad.gradient.filter(|_| !grad.with_value && !grad.has_aux))
}

/// The call `rhs` of a function that `value_and_grad` transforms with `has_aux`.
fn value_and_aux(rhs: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<GradCall> {
    let func = unjitted(rhs.child_by_field_name("function").filter(|_| rhs.kind() == "call")?, ctx);
    if func.kind() != "call" || !ctx.text.get(func.byte_range())?.contains("has_aux") {
        return None;
    }
    grad_transform(func, rhs.child_by_field_name("arguments")?, scope_idx, ctx).filter(|grad| grad.with_value && grad.has_aux)
}

/// A call of `jax.grad(f)`, `jax.value_and_grad(f)`, or
/// `equinox.filter_value_and_grad(f)`.
struct GradCall {
    with_value: bool,
    /// `[]`: jax refuses a function with any other result.
    value: Option<Vec<String>>,
    /// The second item that the function gives, for `has_aux=True`.
    has_aux: bool,
    aux: Option<Vec<String>>,
    gradient: Option<Vec<String>>,
}

/// `grad(f)(args)`: the body of `f` runs on the arguments as a direct call
/// runs it. The value and the gradient have a shape only without `with_logs`
/// and a sequence of `argnums`, and for an argument that is no tuple.
fn grad_transform(inner_call: Node, outer_args: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<GradCall> {
    let callee = ctx.text.get(inner_call.child_by_field_name("function")?.byte_range())?;
    let resolved = resolve_call_target(callee, ctx.imports.at(inner_call.start_byte()));
    let (with_value, keywords_only) = match resolved.parts.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["jax", "grad"] => (false, false),
        ["jax", "value_and_grad"] => (true, false),
        ["equinox", "filter_value_and_grad"] => (true, true),
        _ => return None,
    };
    let inner_args = inner_call.child_by_field_name("arguments")?;
    let args = extract_call_arguments(inner_args, ctx.text).ok()?;
    let has_aux = args.iter().any(|arg| matches!(arg, CallArgument::Keyword { name, value } if name == "has_aux" && value == "True"));
    let function = find_positional_arg_node(inner_args, 0).map(|function| unjitted(function, ctx));
    // jax differentiates only a function with a scalar result.
    let (returned, aux) = match function {
        Some(function) if has_aux => {
            let items = differentiated_items(function, outer_args, scope_idx, ctx);
            let [value, aux] = items.and_then(|items| items.try_into().ok()).unwrap_or_default();
            (value, aux)
        }
        Some(function) => (differentiated_value(function, outer_args, scope_idx, ctx), None),
        None => (None, None),
    };
    let value = returned.is_none_or(|shape| shape.is_empty()).then(Vec::new);
    let mut argnum = 0usize;
    let plain = args.iter().enumerate().all(|(position, arg)| match arg {
        CallArgument::Positional { .. } if position == 0 => true,
        CallArgument::Positional { value } if position == 1 && !keywords_only => {
            value.parse().map(|at| argnum = at).is_ok()
        }
        CallArgument::Keyword { name, value } if name == "argnums" && !keywords_only => {
            value.parse().map(|at| argnum = at).is_ok()
        }
        CallArgument::Keyword { name, value } if matches!(name.as_str(), "has_aux" | "with_logs") => {
            value == "False" || name == "has_aux" && has_aux
        }
        CallArgument::Keyword { name, .. } => !keywords_only && matches!(name.as_str(), "holomorphic" | "allow_int"),
        CallArgument::Positional { .. } => false,
    });
    let argument = find_positional_arg_node(outer_args, argnum).filter(|_| plain);
    let (gradient, tree) = match argument {
        Some(argument) if !is_tuple_value(argument, scope_idx, ctx) => value_of(argument, ctx),
        _ => (None, None),
    };
    let place = (with_value || has_aux).then_some(usize::from(with_value));
    ctx.last_trees = Some((outer_args.start_byte(), tree.map(|tree| (place, tree)).into_iter().collect()));
    Some(GradCall { with_value, value: value.filter(|_| plain), has_aux, aux: aux.filter(|_| plain), gradient })
}

/// The items of the tuple that the function of a `grad` with `has_aux` gives.
fn differentiated_items(function: Node, args_node: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<TupleItems> {
    let callee = callee_of(function, function, function.start_byte(), ctx).filter(|callee| returns_tuple(callee, ctx))?;
    let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
    let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
    let display = ctx.text.get(function.byte_range())?;
    user_tuple_call(&callee, display, &args, args_node, function.start_byte(), scope_idx, ctx)
}

/// The return of the function that a `grad` transforms, called on the
/// arguments of the transformed call: a lambda, or a function of this file.
fn differentiated_value(function: Node, args_node: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    if function.kind() == "lambda" {
        return shape_of_direct_lambda(function, args_node, scope_idx, ctx);
    }
    if function.kind() != "identifier" {
        return None;
    }
    if let Some(lambda) = named_lambda(function, scope_idx, ctx) {
        return shape_of_direct_lambda(lambda, args_node, scope_idx, ctx);
    }
    let name = ctx.text.get(function.byte_range())?;
    let call_byte = function.start_byte();
    if bound_in_expression(function, name, ctx.text) {
        return None;
    }
    let callee_idx = find_callee_scope(name, call_byte, ctx.links, ctx.scopes)?;
    let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
    let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
    let call = UserCall { name, display: name.to_string(), args: &args, args_node, call_byte };
    apply_user_function(callee_idx, call, scope_idx, ctx).flatten()
}

/// The lambda that the bare name `function` holds: the one binding of the name
/// in the scope of the call is `name = lambda ...`.
fn named_lambda<'t>(function: Node<'t>, scope_idx: usize, ctx: &ShapeCtx) -> Option<Node<'t>> {
    let name = ctx.text.get(function.byte_range())?;
    // Each called name comes here, so one pass over the lines decides first.
    let lambda_names = ctx.lambda_names.get_or_init(|| {
        ctx.text
            .lines()
            .filter_map(|line| {
                let (target, value) = line.split_once('=')?;
                let target = target.trim();
                let is_name = !target.is_empty() && target.chars().all(|c| c.is_alphanumeric() || c == '_');
                (is_name && value.trim_start().starts_with("lambda")).then(|| target.to_string())
            })
            .collect()
    });
    if !lambda_names.contains(name) {
        return None;
    }
    let NameBinding::Values(values) = nearest_binding(function, name, ctx).1 else {
        return None;
    };
    let [value] = values[..] else {
        return None;
    };
    (value.kind() == "lambda" && ctx.links.scope_index.lookup(value.start_byte()) == Some(scope_idx)).then_some(value)
}

/// Resolve an inline vmap application `vmap(callable)(args)` (issue #35),
/// including nested `vmap(vmap(callable))(args)` chains.
///
/// `inner_call` is the outermost `vmap(...)` call; `outer_args_node` holds
/// the arguments applied to it. Returns the batched output shape, or `None`
/// if the inner call isn't a vmap chain we can model.
fn shape_of_inline_vmap(
    inner_call: Node,
    outer_args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let (callable_node, axes) = collect_vmap_axes(inner_call, ctx)?;
    if callable_node.kind() == "lambda" {
        return vmapped_lambda(callable_node, &axes, outer_args_node, scope_idx, ctx);
    }
    let callable = callable_node.utf8_text(ctx.text.as_bytes()).ok()?.to_string();

    let outer_args = extract_call_arguments(outer_args_node, ctx.text).ok()?;

    // Case A: the vmapped callable is `self.<attr>` resolving to a known layer.
    if let Some(attr) = callable.strip_prefix("self.")
        && let Some(layer) = ctx
            .self_attr_layer_at(attr, outer_args_node.start_byte())
    {
        let outer_args = resolve_call_args(outer_args, outer_args_node, scope_idx, ctx)?;
        return apply_inline_vmap_layer_chain(
            (&callable, &layer),
            &outer_args,
            &axes,
            scope_idx,
            outer_args_node.range(),
            ctx,
        );
    }

    // Case A2: `self.<attr>` is a user module of this file, or a field that is
    // not one (which never falls back to a function of the same name).
    if let Some(attr) = callable.strip_prefix("self.")
        && let Some(field) = ctx
            .submodule_at(attr, outer_args_node.start_byte())
            .map(|field| field.module.clone())
    {
        let Some(Field::One(Module::Local(module))) = field else {
            return None;
        };
        let outer_args = resolve_call_args(outer_args, outer_args_node, scope_idx, ctx)?;
        return apply_vmapped_submodule(&module, &callable, &outer_args, &axes, scope_idx, outer_args_node, ctx);
    }

    // `vmap(self)`: the method that `self(...)` runs, and `vmap(self.m)`.
    let byte = inner_call.start_byte();
    let callee_idx = match callable.strip_prefix("self.") {
        _ if callable == "self" => ctx.self_call_callee(callable_node, byte),
        Some(method) if method != "__init__" && callable_node.kind() == "attribute" => {
            ctx.method_callee(callable_node.child_by_field_name("object")?, false, method, byte)
        }
        _ => None,
    };
    if let Some(callee_idx) = callee_idx {
        let name = ctx.scopes[callee_idx].function_name.clone()?;
        let outer_args = resolve_call_args(outer_args, outer_args_node, scope_idx, ctx)?;
        return vmapped_call(&outer_args, &axes, scope_idx, outer_args_node, ctx, |peeled, ctx| {
            let call = UserCall {
                name: &name,
                display: "self".to_string(),
                args: peeled,
                args_node: outer_args_node,
                call_byte: outer_args_node.start_byte(),
            };
            apply_user_function(callee_idx, call, scope_idx, ctx).flatten()
        });
    }

    // Case B: the callable is a bare identifier — a user function in this file.
    if !callable.contains('.') {
        if bound_in_expression(inner_call, &callable, ctx.text) {
            return None;
        }
        if callable_node.kind() == "identifier"
            && let Some(lambda) = named_lambda(callable_node, scope_idx, ctx)
        {
            return vmapped_lambda(lambda, &axes, outer_args_node, scope_idx, ctx);
        }
        if let Some(record) = ctx.local_layer(inner_call.start_byte(), &callable) {
            let kind = ctx.layer_at(&record.kind, record.byte_position);
            let outer_args = resolve_call_args(outer_args, outer_args_node, scope_idx, ctx)?;
            let range = outer_args_node.range();
            return apply_inline_vmap_layer_chain((&callable, &kind), &outer_args, &axes, scope_idx, range, ctx);
        }
        if let Some(module) = callable_module(callable_node, ctx) {
            let outer_args = resolve_call_args(outer_args, outer_args_node, scope_idx, ctx)?;
            return apply_vmapped_submodule(&module, &callable, &outer_args, &axes, scope_idx, outer_args_node, ctx);
        }
        let outer_args = resolve_call_args(outer_args, outer_args_node, scope_idx, ctx)?;
        let result = apply_vmap_call_chain(&axes, &callable, inner_call.start_byte(), &outer_args, scope_idx, ctx);
        if let Some(shape) = ctx.check(result, "", outer_args_node.range())? {
            return Some(shape);
        }
        let site = inner_call.start_byte();
        return vmapped_user_function(&callable, site, &axes, &outer_args, scope_idx, outer_args_node, ctx);
    }

    None
}

/// `jax.vmap(f)(xs)` for a function `f` of this file that the annotations
/// alone do not answer: the body runs on the arguments of one example, as a
/// direct call runs it (`apply_user_function`).
fn vmapped_user_function(
    callable: &str,
    site: usize,
    axes: &[(InAxes, isize)],
    args: &[CallArgument],
    scope_idx: usize,
    args_node: Node,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let callee_idx = find_callee_scope(callable, site, ctx.links, ctx.scopes)?;
    vmapped_call(args, axes, scope_idx, args_node, ctx, |peeled, ctx| {
        let call = UserCall {
            name: callable,
            display: callable.to_string(),
            args: peeled,
            args_node,
            call_byte: args_node.start_byte(),
        };
        apply_user_function(callee_idx, call, scope_idx, ctx).flatten()
    })
}

/// `jax.vmap(lambda x: ...)(xs)`, also nested: the body is evaluated on the
/// shapes of one example, then the batch dims are put back. A keyword argument,
/// a tuple, or an argument without a shape leaves the result unknown.
fn vmapped_lambda(
    lambda: Node,
    axes: &[(InAxes, isize)],
    args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let mut cursor = args_node.walk();
    let all_arrays = args_node
        .named_children(&mut cursor)
        .filter(|arg| arg.kind() != "comment")
        .all(|arg| is_single_array_argument(arg, scope_idx, ctx));
    if !all_arrays {
        return None;
    }
    let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
    let args = resolve_call_args(raw_args, args_node, scope_idx, ctx)?;
    batched_lambda(lambda, axes, &args, args_node, scope_idx, ctx)
}

/// `vf = jax.vmap(lambda ...)` then `vf(xs)`: the `vmap` call at `site` is
/// read as an inline one. Its lambda must stand in the scope of the call.
fn vmap_target_lambda(site: usize, args_node: Node, scope_idx: usize, ctx: &mut ShapeCtx) -> Option<Vec<String>> {
    let mut node = ctx.root.descendant_for_byte_range(site, site)?;
    while node.kind() != "call" {
        node = node.parent()?;
    }
    let (lambda, axes) = collect_vmap_axes(node, ctx)?;
    if lambda.kind() != "lambda" || ctx.links.scope_index.lookup(lambda.start_byte()) != Some(scope_idx) {
        return None;
    }
    vmapped_lambda(lambda, &axes, args_node, scope_idx, ctx)
}

/// The module that the `vmap` call at `site` maps.
fn vmapped_module(site: usize, ctx: &ShapeCtx) -> Option<(Submodule, Vec<(InAxes, isize)>)> {
    let mut node = ctx.root.descendant_for_byte_range(site, site)?;
    while node.kind() != "call" {
        node = node.parent()?;
    }
    let (callable, axes) = collect_vmap_axes(node, ctx)?;
    Some((callable_module(callable, ctx)?, axes))
}

/// `jax.lax.map(lambda x: ..., xs)`: the lambda runs on one row of `xs`.
fn map_lambda(
    lambda: Node,
    args_node: Node,
    xs: &[CallArgument],
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let mut cursor = args_node.walk();
    let nodes: Vec<Node> = args_node
        .named_children(&mut cursor)
        .filter(|arg| arg.kind() != "comment")
        .collect();
    let [_, xs_node] = nodes[..] else {
        return None;
    };
    if !is_single_array_argument(xs_node, scope_idx, ctx) {
        return None;
    }
    batched_lambda(lambda, &[(InAxes::all(0), 0)], xs, args_node, scope_idx, ctx)
}

fn batched_lambda(
    lambda: Node,
    axes: &[(InAxes, isize)],
    args: &[CallArgument],
    args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let peeled = peel_vmap_args(axes, args, &ctx.scope_shapes(scope_idx));
    let (examples, batch_dims) = ctx.check(peeled, "", args_node.range())??;
    let examples = examples.into_iter().map(|(_, shape)| shape).collect();
    let mut output = shape_of_batched_lambda(lambda, scope_idx, examples, ctx)?;
    for (&(_, out_axes), dim) in axes.iter().zip(batch_dims).rev() {
        output = prepend_batch_dim(output, out_axes, dim)?;
    }
    Some(output)
}

/// `jax.vmap(self.blk)(x)` for a user module: peel the batch dim of every
/// argument, call the module on the per-example shapes, and restore the batch
/// dims. An argument without a shape, a keyword argument, or batch dims that
/// differ leave the result unknown.
fn apply_vmapped_submodule(
    module: &Submodule,
    display: &str,
    args: &[CallArgument],
    axes: &[(InAxes, isize)],
    scope_idx: usize,
    args_node: Node,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    vmapped_call(args, axes, scope_idx, args_node, ctx, |peeled, ctx| {
        apply_submodule_call(module, display, peeled, args_node.start_byte(), scope_idx, args_node.range(), ctx)
    })
}

/// A vmapped call: `call` runs on the arguments of one example, then the
/// batch dims are put back.
fn vmapped_call(
    args: &[CallArgument],
    axes: &[(InAxes, isize)],
    scope_idx: usize,
    args_node: Node,
    ctx: &mut ShapeCtx,
    call: impl FnOnce(&[CallArgument], &mut ShapeCtx) -> Option<Vec<String>>,
) -> Option<Vec<String>> {
    let call = |peeled: &[CallArgument], ctx: &mut ShapeCtx| Some(vec![Some(call(peeled, ctx)?)]);
    vmapped_items(args, axes, scope_idx, args_node, ctx, call)?.pop()?
}

/// The batch dim of two arguments of `vmap`, which jax wants equal.
fn same_batch(level: Option<String>, dim: String) -> Option<String> {
    match level {
        Some(level) if dim == UNKNOWN_DIM => Some(level),
        Some(level) if level != UNKNOWN_DIM && !dims_canonically_equal(&level, &dim) => None,
        _ => Some(dim),
    }
}

/// `vmapped_call` for a callee that gives a tuple: the shape of each item. An
/// argument that no level maps goes to the call as it is, and a mapped one
/// without a shape has no value there.
fn vmapped_items(
    args: &[CallArgument],
    axes: &[(InAxes, isize)],
    scope_idx: usize,
    args_node: Node,
    ctx: &mut ShapeCtx,
    call: impl FnOnce(&[CallArgument], &mut ShapeCtx) -> Option<TupleItems>,
) -> Option<TupleItems> {
    let mut shapes = Vec::with_capacity(args.len());
    let mut kept = Vec::with_capacity(args.len());
    let mut trees: Vec<(usize, Tree)> = Vec::new();
    let mut args = Cow::Borrowed(args);
    let mut keys: Option<String> = None;
    for at in 0..args.len() {
        let CallArgument::Positional { value } = &args[at] else {
            return None;
        };
        let shape = integer_or_shape(value, &ctx.scope_shapes(scope_idx));
        let unmapped = axes.iter().all(|(in_axes, _)| in_axes.at(at) == Some(None));
        kept.push(shape.as_ref().is_none_or(|shape| unmapped_scalar(axes, at, shape)));
        let tree = ctx.trees.get(&(scope_idx, value.clone())).filter(|_| shape.is_none() && !unmapped);
        if let Some(tree) = tree {
            trees.push((at, tree.clone()));
        } else if shape.is_none() && !unmapped {
            let mapped_once = matches!(axes, [(in_axes, _)] if in_axes.at(at) == Some(Some(0)));
            keys = keys.or_else(|| key_count(args_node.named_child(at as u32).filter(|_| mapped_once)?, scope_idx, ctx));
            if value.starts_with('*') || unshaped_parameter(value, scope_idx, ctx) {
                return None;
            }
            args.to_mut()[at] = CallArgument::Positional { value: UNKNOWN_DIM.to_string() };
        }
        shapes.push(shape);
    }
    let mut batch_dims = Vec::with_capacity(axes.len());
    for &(in_axes, _) in axes {
        let mut level: Option<String> = keys.take();
        if !in_axes.fits(shapes.len()) {
            return None;
        }
        for (position, shape) in shapes.iter_mut().enumerate() {
            let Some(shape) = shape else { continue };
            let Some(axis) = in_axes.of(position, shape)? else {
                continue;
            };
            let (peeled, dim) = peel_batch_dim(shape, axis).ok()?;
            level = Some(same_batch(level, dim)?);
            *shape = peeled;
        }
        // `None` in `in_axes` can also stand for one part of a container.
        for (position, tree) in &mut trees {
            let axis = in_axes.at(*position)??;
            for shape in tree.iter_mut().filter_map(|(_, shape)| shape.as_mut()) {
                let (peeled, dim) = peel_batch_dim(shape, axis).ok()?;
                level = Some(same_batch(level, dim)?);
                *shape = peeled;
            }
        }
        batch_dims.push(level?);
    }

    let byte = args_node.start_byte();
    let peeled_args: Vec<CallArgument> = shapes
        .into_iter()
        .zip(args.iter())
        .zip(kept)
        .enumerate()
        .map(|(at, ((shape, arg), kept))| {
            if let Some(found) = trees.iter().position(|(position, _)| *position == at) {
                let tree = trees.swap_remove(found).1;
                let value = ctx.bind_synthetic_value(None, Some(tree), scope_idx, byte, UNKNOWN_DIM);
                return CallArgument::Positional { value };
            }
            let Some(shape) = shape.filter(|_| !kept) else {
                return arg.clone();
            };
            let (CallArgument::Positional { value } | CallArgument::Keyword { value, .. }) = arg;
            let text = ctx.synthetic_text.get(value).unwrap_or(value).clone();
            CallArgument::Positional {
                value: ctx.bind_synthetic(shape, scope_idx, byte, &text),
            }
        })
        .collect();
    ctx.last_trees = None;
    let mut output = call(&peeled_args, ctx);
    let mut trees = ctx.last_trees.take();
    for (&(_, out_axes), dim) in axes.iter().zip(batch_dims).rev() {
        let leaves = trees.iter_mut().flat_map(|(_, trees)| trees).flat_map(|(_, tree)| tree).map(|(_, shape)| shape);
        for item in output.iter_mut().flatten().chain(leaves) {
            *item = item.take().and_then(|item| prepend_batch_dim(item, out_axes, dim.clone()));
        }
    }
    ctx.last_trees = trees.map(|(_, trees)| (byte, trees));
    output
}

/// The number of keys in `node`: `jax.random.split(key, n)`, or a name whose one
/// value is such a call. The shape of a key depends on its kind, so the array
/// has no shape.
fn key_count(node: Node, scope_idx: usize, ctx: &ShapeCtx) -> Option<String> {
    if node.kind() == "identifier" {
        let NameBinding::Values(values) = nearest_binding(node, ctx.text.get(node.byte_range())?, ctx).1 else {
            return None;
        };
        let [value] = values[..] else {
            return None;
        };
        let settled = split_number(value, ctx)?.is_none_or(|number| ctx.is_settled(number));
        return settled.then(|| key_count(value, scope_idx, ctx)).flatten();
    }
    match split_number(node, ctx)? {
        Some(number) => scalar_dim_expr(number, scope_idx, ctx).filter(|count| !count.starts_with('-')),
        None => Some("2".to_string()),
    }
}

/// The argument `num` of a `jax.random.split` call, `Some(None)` without one.
fn split_number<'t>(node: Node<'t>, ctx: &ShapeCtx) -> Option<Option<Node<'t>>> {
    let function = node.child_by_field_name("function").filter(|_| node.kind() == "call")?;
    let resolved = resolve_call_target(ctx.text.get(function.byte_range())?, ctx.imports.at(node.start_byte()));
    if resolved.parts != ["jax", "random", "split"] {
        return None;
    }
    let arguments = node.child_by_field_name("arguments")?;
    let number = find_keyword_arg_node(arguments, "num", ctx.text.as_bytes())
        .and_then(|keyword| keyword.child_by_field_name("value"))
        .or_else(|| find_positional_arg_node(arguments, 1));
    Some(number)
}

/// `Block(features=64)(x)` for a user module of this file, the flax idiom of
/// constructing and applying a submodule in one expression.
fn shape_of_inline_module(
    ctor_call: Node,
    outer_args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let imports = ctx.imports.at(ctor_call.start_byte());
    let module = match constructed_module(ctor_call, ctx.text, imports, ctx.hierarchy) {
        Some(module) => Module::Local(module),
        None => {
            // The arguments are evaluated once the callee is a class.
            let module = imported_module_of(ctor_call, ctx.text, imports)?;
            imported_class(&module, ctx)?;
            Module::Imported(module)
        }
    };
    // The callee names a class only if no scope around the call binds the
    // first name of it: a parameter named like the imported module is not it.
    let callee = ctor_call.child_by_field_name("function")?.utf8_text(ctx.text.as_bytes()).ok()?;
    if shadowed_locally(ctor_call, callee.split('.').next()?, ctx) {
        return None;
    }
    let raw_args = extract_call_arguments(outer_args_node, ctx.text).ok()?;
    let args = resolve_call_args(raw_args, outer_args_node, scope_idx, ctx)?;
    let display = ctor_call.utf8_text(ctx.text.as_bytes()).ok()?;
    apply_module(
        &module,
        display,
        &args,
        outer_args_node.start_byte(),
        scope_idx,
        outer_args_node.range(),
        ctx,
    )
}

/// `self.lstm(x)[0]`: an element of the tuple that a call of a layer field
/// gives (`layer_returns_tuple`), from `tuple_rhs_shapes`. `Some(None)` for an
/// element without a shape, `None` when `value` is no such call.
fn tuple_layer_element(node: Node, value: Node, ctx: &mut ShapeCtx) -> Option<Option<Vec<String>>> {
    if value.kind() != "call" {
        return None;
    }
    let function = value.child_by_field_name("function")?;
    let attr = ctx.text.get(function.byte_range())?.strip_prefix("self.")?;
    if !layer_returns_tuple(&ctx.self_attr_layer_at(attr, value.start_byte())?) {
        return None;
    }
    let mut cursor = node.walk();
    let indices: Vec<Node> = node
        .named_children(&mut cursor)
        .filter(|child| child.id() != value.id() && child.kind() != "comment")
        .collect();
    let at = match indices[..] {
        [index] => match ctx.text.get(index.byte_range()) {
            Some("0" | "-2") => 0,
            Some("1" | "-1") => 1,
            _ => return Some(None),
        },
        _ => return Some(None),
    };
    let Some(scope_idx) = ctx.links.scope_index.lookup(value.start_byte()) else {
        return Some(None);
    };
    let targets = [TupleTarget::Name(None), TupleTarget::Name(None)];
    Some(tuple_rhs_shapes(value, &targets, scope_idx, ctx).and_then(|mut elements| elements.get_mut(at)?.take()))
}

/// Unwind a (possibly nested) `vmap(vmap(...(callable)))` call chain.
///
/// `node` must be a `call` node whose function resolves to `vmap`
/// (`KnownFunction::Vmap`); its first positional argument is either the
/// wrapped callable (base case) or another `vmap(...)` call (recursive
/// case, e.g. `jax.vmap(jax.vmap(self.layer))`).
///
/// Returns the innermost callable node plus the `(in_axes, out_axes)` pairs
/// for each vmap layer, ordered outermost-to-innermost, or `None` if `node`
/// isn't a vmap call, or an inner positional-arg call isn't a recognized
/// vmap either (in which case the whole chain is left unmodeled).
fn collect_vmap_axes<'t>(
    node: Node<'t>,
    ctx: &ShapeCtx,
) -> Option<(Node<'t>, Vec<(InAxes, isize)>)> {
    let func_node = node.child_by_field_name("function")?;
    let target = func_node.utf8_text(ctx.text.as_bytes()).ok()?;
    let resolved = resolve_call_target(target, ctx.imports.at(func_node.start_byte()));
    if !matches!(classify_known_function(&resolved), Some(KnownFunction::Vmap)) {
        return None;
    }

    let args_node = node.child_by_field_name("arguments")?;
    let raw_args = extract_call_arguments(args_node, ctx.text).ok()?;
    let (in_axes, out_axes) = vmap_axes(&raw_args, is_filter_vmap(&resolved))?;
    let callable_node = find_positional_arg_node(args_node, 0)?;

    if callable_node.kind() == "call" {
        let (base, mut rest) = collect_vmap_axes(callable_node, ctx)?;
        rest.insert(0, (in_axes, out_axes));
        return Some((base, rest));
    }

    Some((callable_node, vec![(in_axes, out_axes)]))
}

/// Resolve `Layer(...)(x)` — a catalogued layer constructed and applied in
/// one expression, e.g. flax's `nn.Dense(features=64)(x)` or
/// `eqx.nn.Linear(3, 5)(x)`.
/// Whether a call of the layer gives a tuple: torch `RNN`, `LSTM`, and `GRU`
/// give `(output, h_n)`, an `LSTMCell` of torch or equinox gives `(h, c)`, and
/// torch `MultiheadAttention` gives `(output, weights)`. Equinox
/// `MultiheadAttention` and the other cells give one array.
fn layer_returns_tuple(kind: &LayerKind) -> bool {
    match kind {
        LayerKind::Rnn { .. } => true,
        LayerKind::RnnCell { name, .. } => name == "LSTMCell",
        LayerKind::MultiheadAttention { returns_weights, .. } => *returns_weights,
        _ => false,
    }
}

/// The value of a layer call that one name binds: the rule of the layer, which
/// checks the input, or no shape for a layer that gives a tuple.
pub(super) fn apply_layer_value(
    application: &LayerApplication,
    shapes: &dyn ShapeLookup,
) -> Result<Option<Vec<String>>, String> {
    let output = apply_layer_application(application, shapes)?;
    Ok(output.filter(|_| !layer_returns_tuple(&application.kind)))
}

/// The inputs of a layer call after the first. Only a loss reads one: its
/// target, which is the second positional argument or `target=`.
fn extra_layer_inputs(args: &[CallArgument], kind: &LayerKind) -> Vec<String> {
    if !matches!(kind, LayerKind::Loss { .. }) {
        return Vec::new();
    }
    args.iter()
        .skip(1)
        .find_map(|arg| match arg {
            CallArgument::Positional { value } => Some(value.clone()),
            CallArgument::Keyword { name, value } if name == "target" => Some(value.clone()),
            CallArgument::Keyword { .. } => None,
        })
        .into_iter()
        .collect()
}

/// `layer(x)` for a name that holds the layer `record`.
fn apply_named_layer(
    record: &LayerAssignment,
    target: &str,
    args: &[CallArgument],
    args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let kind = ctx.layer_at(&record.kind, record.byte_position);
    let Some(CallArgument::Positional { value: input }) = args.first().cloned() else {
        return None;
    };
    // The caller (propagate_calls) binds the result to the name of the LHS.
    let application = LayerApplication {
        variable: String::new(),
        layer: target.to_string(),
        input,
        extra_inputs: extra_layer_inputs(args, &kind),
        kind,
        range: args_node.range(),
    };
    let result = apply_layer_value(&application, &ctx.scope_shapes(scope_idx));
    ctx.applications.push(application.clone());
    match result {
        Ok(output) => output,
        Err(message) => {
            // The caller replaces the target with the name of the LHS.
            ctx.report_layer(ShapeError::mismatch(target.to_string(), message, application.range));
            None
        }
    }
}

fn shape_of_inline_layer(
    ctor_call: Node,
    outer_args_node: Node,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let kind = classify_inline_constructor(ctor_call, ctx.text, ctx.imports.at(ctor_call.start_byte()))?;
    let kind = ctx.layer_at(&kind, ctor_call.start_byte());
    let raw_args = extract_call_arguments(outer_args_node, ctx.text).ok()?;
    let args = resolve_call_args(raw_args, outer_args_node, scope_idx, ctx)?;
    let CallArgument::Positional { value: input } = args.first()?.clone() else {
        return None;
    };
    let layer = ctor_call
        .utf8_text(ctx.text.as_bytes())
        .unwrap_or("")
        .to_string();
    let application = LayerApplication {
        variable: String::new(),
        layer,
        input,
        extra_inputs: extra_layer_inputs(&args, &kind),
        kind,
        range: outer_args_node.range(),
    };
    let result = apply_layer_value(&application, &ctx.scope_shapes(scope_idx));
    ctx.check(result, "", outer_args_node.range()).flatten()
}

/// Apply a layer batched over its leading axis: peel the batch dim at
/// `in_axes`, run the layer's normal shape rule on the per-element shape,
/// then re-insert the batch dim at `out_axes`.
fn apply_inline_vmap_layer(
    layer: (&str, &LayerKind),
    outer_args: &[CallArgument],
    in_axes: InAxes,
    out_axes: isize,
    scope_idx: usize,
    range: tree_sitter::Range,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    apply_inline_vmap_layer_chain(layer, outer_args, &[(in_axes, out_axes)], scope_idx, range, ctx)
}

/// Generalized form of `apply_inline_vmap_layer` for nested vmaps, e.g.
/// `jax.vmap(jax.vmap(self.layer))(x)`. `axes` holds `(in_axes, out_axes)`
/// pairs ordered outermost-to-innermost. Peels one leading batch dim per
/// level from the first positional arg's shape, runs the layer's normal
/// shape rule on the fully-peeled per-example shape, then re-prepends the
/// batch dims outward-to-inward in reverse.
fn apply_inline_vmap_layer_chain(
    layer: (&str, &LayerKind),
    outer_args: &[CallArgument],
    axes: &[(InAxes, isize)],
    scope_idx: usize,
    range: tree_sitter::Range,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let (layer_name, layer) = layer;
    let input_name = positional_values(outer_args).next()?;
    let mut shape = ctx.resolve_shape(input_name, scope_idx)?;

    let mut batch_dims: Vec<String> = Vec::with_capacity(axes.len());
    for &(in_axes, _) in axes {
        if !in_axes.fits(positional_values(outer_args).count()) {
            return None;
        }
        let (peeled, dim) = peel_batch_dim(&shape, in_axes.at(0)??).ok()?;
        batch_dims.push(dim);
        shape = peeled;
    }

    let mut output = ctx.check(apply_layer_kind(layer, &shape, layer_name, input_name), "", range)??;
    for (&(_, out_axes), dim) in axes.iter().zip(batch_dims).rev() {
        output = prepend_batch_dim(output, out_axes, dim)?;
    }
    Some(output)
}

/// The function that the bare name `target` means at byte `call`: the closure
/// of the nearest enclosing function that defines one, else the function of
/// the module. A method is not visible through a bare name, and a closure is
/// visible only inside its enclosing function.
///
/// `None` also when the name is defined twice in that place
/// (`ScopeLinks::redefined`), when that place or a scope on the way to it binds
/// the name in another way (`ScopeLinks::hiding`), when a closure rebinds it
/// through `nonlocal`, when a class body holds the call and defines the name,
/// and for a recursive call. A lambda or a comprehension is not a scope here:
/// see `bound_in_expression`.
fn find_callee_scope(
    target: &str,
    call: usize,
    links: &ScopeLinks,
    scopes: &[FunctionShapeScope],
) -> Option<usize> {
    let call_scope = links.scope_index.lookup(call);
    let in_body_of = |class: (usize, usize)| {
        class.0 <= call
            && call < class.1
            && call_scope.is_none_or(|s| s == 0 || class.0 > scopes[s].start_byte)
    };
    if links.methods.get(target).is_some_and(|m| m.iter().any(|&(class, _)| in_body_of(class))) {
        return None;
    }
    let mut best: Option<(usize, usize)> = None; // (enclosing levels to it, scope index)
    for (i, scope) in scopes.iter().enumerate().skip(1) {
        if scope.function_name.as_deref() != Some(target) || links.class_of[i].is_some() {
            continue;
        }
        let levels = match links.parent[i] {
            None => usize::MAX,
            Some(parent) => {
                let mut chain = std::iter::successors(call_scope, |&up| links.enclosing(up));
                match chain.position(|up| up == parent) {
                    Some(levels) => levels,
                    None => continue,
                }
            }
        };
        if best.is_none_or(|(nearest, _)| levels < nearest) {
            best = Some((levels, i));
        }
    }
    let (levels, i) = best?;
    let hides = |s: usize| links.hiding(s, scopes).contains(target) || links.poisoned[s].contains(target);
    let module = links.parent[i].is_none().then_some(0);
    let on_the_way = std::iter::successors(call_scope, |&up| links.enclosing(up)).take(levels.saturating_add(1));
    if on_the_way.chain(module).any(hides) {
        return None;
    }
    if let Some(class) = links.class_index.lookup(call).map(|c| links.class_ranges[c])
        && in_body_of(class)
        && links.class_binds(class, target)
    {
        return None;
    }
    let recursive = scopes[i].start_byte <= call && call < scopes[i].end_byte;
    (!links.redefined[i] && !recursive).then_some(i)
}

/// `super()`, or `super(<class>, <receiver>)`.
fn is_super_call(node: Node, text: &str) -> bool {
    node.kind() == "call"
        && node
            .child_by_field_name("function")
            .is_some_and(|f| &text[f.byte_range()] == "super")
}

/// How a `def` in a class body binds its first parameter.
#[derive(Clone, Copy, PartialEq)]
enum MethodKind {
    Instance,
    Class,
    Static,
    /// A descriptor that a call does not run like a function.
    Property,
}

fn method_kind(function: Node, text: &str) -> MethodKind {
    let Some(definition) = function.parent().filter(|p| p.kind() == "decorated_definition") else {
        return MethodKind::Instance;
    };
    let mut kind = MethodKind::Instance;
    let mut cursor = definition.walk();
    for decorator in definition.named_children(&mut cursor).filter(|n| n.kind() == "decorator") {
        let name = text[decorator.byte_range()].trim_start_matches('@').trim();
        match name.rsplit('.').next().unwrap_or(name) {
            "staticmethod" => kind = MethodKind::Static,
            "classmethod" => kind = MethodKind::Class,
            "property" | "cached_property" | "setter" | "getter" | "deleter" => {
                return MethodKind::Property;
            }
            _ => {}
        }
    }
    kind
}

/// Whether a decorator of `function` can change what a call takes or gives:
/// a transform (`@jax.vmap`, `@jax.grad`, `@partial(jax.vmap, ...)`,
/// `@np.vectorize`, `@pytest.fixture`, `@contextmanager`), or a function that
/// this file defines (`is_local`), which can wrap in any way. The signature
/// then says nothing about a call.
fn has_transform_decorator(function: Node, text: &str, is_local: &dyn Fn(&str) -> bool) -> bool {
    const TRANSFORMS: [&str; 17] = [
        "vmap", "pmap", "grad", "value_and_grad", "jacfwd", "jacrev", "jacobian", "hessian", "vectorize",
        "fixture", "contextmanager", "filter_vmap", "filter_pmap", "filter_grad", "filter_value_and_grad",
        "filter_jacfwd", "filter_jacrev",
    ];
    let Some(definition) = function.parent().filter(|p| p.kind() == "decorated_definition") else {
        return false;
    };
    let mut cursor = definition.walk();
    definition.named_children(&mut cursor).filter(|n| n.kind() == "decorator").any(|decorator| {
        // The names of the decorator, without the text of its strings.
        let mut names = Vec::new();
        let mut stack = vec![decorator];
        while let Some(node) = stack.pop() {
            match node.kind() {
                "string" | "keyword_argument" if node.kind() == "string" => {}
                "identifier" => names.push(&text[node.byte_range()]),
                "keyword_argument" => stack.extend(node.child_by_field_name("value")),
                _ => stack.extend(node.named_children(&mut node.walk())),
            }
        }
        let head = decorator.named_child(0).map(|expression| match expression.kind() {
            "call" => expression.child_by_field_name("function").unwrap_or(expression),
            _ => expression,
        });
        let local = head
            .filter(|head| head.kind() == "identifier")
            .is_some_and(|head| is_local(&text[head.byte_range()]));
        local || names.iter().any(|name| TRANSFORMS.contains(name))
    })
}

impl ShapeCtx<'_> {
    /// `has_transform_decorator` for the function of scope `callee_idx`.
    /// So is a generator: a call gives an iterator, not the `return` value.
    fn is_transformed(&self, callee_idx: usize) -> bool {
        let is_local = |name: &str| self.scopes.iter().any(|scope| scope.function_name.as_deref() == Some(name));
        self.scope_function_nodes[callee_idx].is_some_and(|function| {
            has_transform_decorator(function, self.text, &is_local) || is_generator(function, self.text)
        })
    }
}

/// Whether the body of `function` has a `yield` of its own.
fn is_generator(function: Node, text: &str) -> bool {
    fn yields(node: Node) -> bool {
        let mut cursor = node.walk();
        node.named_children(&mut cursor).any(|child| match child.kind() {
            "yield" => true,
            "function_definition" | "class_definition" | "lambda" => false,
            _ => yields(child),
        })
    }
    text.get(function.byte_range()).is_some_and(|source| source.contains("yield"))
        && function.child_by_field_name("body").is_some_and(yields)
}

/// One call of a function of this file.
struct UserCall<'c, 't> {
    /// The name of the function, for the argument errors.
    name: &'c str,
    /// The callee as the call writes it, for the error.
    display: String,
    args: &'c [CallArgument],
    args_node: Node<'t>,
    call_byte: usize,
}

/// Evaluate a call of the function or method `callee_idx`. `Some` when the
/// call has an answer or an error, `None` when the caller can try other rules.
///
/// Gated on the callee being FULLY annotated (checked against the
/// call-site-independent `original_shapes` snapshot, never the live, mutable
/// `scopes[...].shapes`): the bare-return trace reads `callee.shapes.get(name)`
/// directly, which is only sound when every one of the callee's params was
/// statically annotated (so its body shapes are the same regardless of which
/// call site asks). Once lazy call-site parameter seeding has ever specialized
/// a partially-annotated callee, its `shapes` map holds a PARTICULAR call
/// site's seeded values, and reusing them for a call site with different
/// argument shapes would silently propagate the wrong shape.
/// Partially-annotated callees always go through `apply_seeded_user_function`
/// instead, which re-seeds fresh from `original_shapes` on every call.
fn apply_user_function(
    callee_idx: usize,
    call: UserCall,
    scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Option<Vec<String>>> {
    let UserCall { name, display, args, args_node, call_byte } = call;
    let args = &*without_array_names(args, args_node, scope_idx, ctx);
    if ctx.is_transformed(callee_idx) {
        return Some(None);
    }
    // A tuple is no array.
    if ctx.scopes[callee_idx].return_items.is_some() {
        return Some(None);
    }
    if !callee_all_params_annotated(callee_idx, ctx) {
        return apply_seeded_user_function(callee_idx, call_byte, args, scope_idx, ctx).map(Some);
    }
    // A closure that reads an enclosing function's variable has body shapes
    // that depend on the call, like a partially annotated callee: only its
    // `-> ReturnType` annotation is call-independent.
    let captures = ctx.links.captures[callee_idx];
    let Some(function) = ctx.scope_function_nodes[callee_idx] else {
        return Some(None);
    };
    // The body with the defaults of this call can prove more than the body
    // read at its definition.
    if ctx.scopes[callee_idx].return_shape.is_none()
        && !left_out_defaults(callee_idx, args, ctx).is_empty()
        && let Some(shape) = apply_seeded_user_function(callee_idx, call_byte, args, scope_idx, ctx)
    {
        return Some(Some(shape));
    }
    let bound = bound_parameters(function, ctx.text, args);
    if let Some(result) = bind_user_function_args(
        &ctx.scopes[callee_idx],
        &ctx.original_shapes[callee_idx],
        name,
        &bound,
        &ctx.scope_shapes(scope_idx),
        &ctx.int_arguments(callee_idx, args, call_byte),
        Some((function, ctx.text, &|name| is_tuple_name(callee_idx, name, ctx))),
    ) {
        match ctx.check(result, display, args_node.range()) {
            None => return Some(None),
            Some(Some(shape)) if !captures || ctx.scopes[callee_idx].return_shape.is_some() => {
                return Some(Some(shape));
            }
            Some(_) => {}
        }
    }
    if captures {
        return apply_seeded_user_function(callee_idx, call_byte, args, scope_idx, ctx).map(Some);
    }
    // `return <expression>` with no return annotation: read the body.
    if ctx.scopes[callee_idx].return_shape.is_none() {
        return apply_seeded_user_function(callee_idx, call_byte, args, scope_idx, ctx).map(Some);
    }
    None
}

/// `args` with a mark on each size that has the name of an array of the caller:
/// `f(x.shape[1])` for the dim `b` does not pass the array `b`.
fn without_array_names<'a>(args: &'a [CallArgument], args_node: Node, scope_idx: usize, ctx: &ShapeCtx) -> Cow<'a, [CallArgument]> {
    let mut args = Cow::Borrowed(args);
    for at in 0..args.len() {
        let (CallArgument::Positional { value } | CallArgument::Keyword { value, .. }) = &args[at];
        let written = args_node.named_child(at as u32).and_then(|node| match node.kind() {
            "keyword_argument" => node.child_by_field_name("value"),
            _ => Some(node),
        });
        if !has_mark(value)
            && written.is_some_and(|node| ctx.text.get(node.byte_range()) != Some(value))
            && written.and_then(|node| scalar_dim_expr(node, scope_idx, ctx)).as_ref() == Some(value)
            && ctx.resolve_shape(value, scope_idx).is_some_and(|shape| !shape.is_empty())
        {
            let (CallArgument::Positional { value } | CallArgument::Keyword { value, .. }) = &mut args.to_mut()[at];
            value.insert_str(0, FREE_DIM);
        }
    }
    args
}

fn is_tuple_name(scope: usize, name: &str, ctx: &ShapeCtx) -> bool {
    ctx.tuple_carries.contains_key(&(scope, name.to_string()))
}

/// Bind a callee's parameter dims to provided arg shapes and substitute
/// into the callee's return shape.
///
/// `positional_arg_shapes` is `[(param_name, shape)]` — callers must
/// map argument variable names to the callee's declared parameter names
/// before calling this function. Both the user-function path and the
/// vmap path do this mapping upstream.
///
/// Returns:
/// - `Ok(Some(substituted_return_shape))` if binding and substitution
///   succeeded and the callee has a return annotation.
/// - `Ok(None)` if the callee has no return annotation (or no shapes at all).
/// - `Err(msg)` if there's a rank or dim mismatch.
fn bind_and_substitute(
    callee: &FunctionShapeScope,
    target_name: &str,
    positional_arg_shapes: &[(&str, Vec<String>)],
    ints: &HashMap<String, String>,
) -> Result<Option<Vec<String>>, String> {
    // If the callee has no jaxtyping annotations at all, skip.
    if callee.shapes.is_empty() && callee.return_shape.is_none() {
        return Ok(None);
    }

    let binding = build_dim_binding(&callee.shapes, target_name, positional_arg_shapes, ints)?;

    // Substitute into return_shape.
    let Some(ref return_shape) = callee.return_shape else {
        return Ok(None);
    };

    Ok(Some(callee_dims_in_caller(return_shape, &binding, &|_| true)))
}

/// `shape`, a result of a callee, in the dims of the caller: a name that
/// `binding` holds takes its value, and any other name that `of_callee` accepts
/// is free. Only an argument ties a name of the callee to the caller, so an
/// unbound name of the callee claims nothing in the caller.
fn callee_dims_in_caller(
    shape: &[String],
    binding: &HashMap<String, String>,
    of_callee: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let mut binding = binding.clone();
    for dim in shape {
        for word in dim_words(dim) {
            if word.starts_with(char::is_alphabetic)
                && !has_mark(word)
                && !binding.contains_key(word)
                && of_callee(word)
            {
                binding.insert(word.to_string(), format!("{FREE_DIM}{word}"));
            }
        }
    }
    substitute_dims(shape, &binding)
}

/// The names of `dim` as `substitute_dim` reads them, without the free mark.
fn dim_words(dim: &str) -> impl Iterator<Item = &str> {
    dim.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.'))
        .map(|word| word.strip_prefix(FREE_DIM).unwrap_or(word))
}

/// Build a binding of declared param-dim-name → resolved arg dim from the
/// caller's arg shapes, validating rank/dim compatibility along the way.
/// Extracted from `bind_and_substitute` so the traced-return fallback (see
/// `trace_user_function_return`) can reuse the same binding without also
/// requiring a `-> ReturnType` annotation. A name that no array binds takes the
/// argument of the `int` parameter of that name (`ShapeCtx::int_arguments`).
/// A name that stands only in an expression (`"n*2"`) is unknown.
fn build_dim_binding(
    param_shapes: &HashMap<String, Vec<String>>,
    target_name: &str,
    positional_arg_shapes: &[(&str, Vec<String>)],
    ints: &HashMap<String, String>,
) -> Result<HashMap<String, String>, String> {
    let mut binding: HashMap<String, String> = HashMap::new();
    let mut conflicts = Conflicts::default();
    for (param_name, arg_shape) in positional_arg_shapes {
        let Some(param_shape) = param_shapes.get(*param_name) else {
            continue;
        };

        let Some(axes) = aligned_axes(param_shape, arg_shape) else {
            return Err(format!(
                "call to {}: argument '{}' expected rank {}, got rank {}",
                target_name,
                param_name,
                param_shape.len(),
                arg_shape.len()
            ));
        };

        for (dim_idx, param_dim) in param_shape.iter().enumerate() {
            if is_variadic_dim(param_dim) && !arg_shape.iter().any(|dim| is_variadic_dim(dim)) {
                let after = param_shape.len() - dim_idx - 1;
                let given = joined_axes(&arg_shape[dim_idx..arg_shape.len() - after]);
                let named = param_dim.starts_with('*') && !param_dim.contains('#') && !given.contains(AXIS_BREAK);
                match binding.get(param_dim) {
                    None => drop(binding.insert(param_dim.clone(), given)),
                    Some(known) if named && !known.contains(AXIS_BREAK) => {
                        if dims_conflict(known, &given) {
                            let message = format!("call to {target_name}: dim '{param_dim}' cannot be both '{known}' and '{given}'");
                            conflicts.add(known, &given, message)?;
                        }
                    }
                    Some(known) if dims_canonically_equal(known, &given) => {}
                    // `...` has no name: two arguments can have different axes
                    // there, which can broadcast.
                    Some(_) => drop(binding.insert(param_dim.clone(), UNPROVEN_DIM.to_string())),
                }
                continue;
            }
            let Some(arg_at) = axes[dim_idx] else {
                let unbound = if is_variadic_dim(param_dim) { UNPROVEN_DIM } else { UNKNOWN_DIM };
                binding.insert(param_dim.clone(), unbound.to_string());
                continue;
            };
            let arg_dim = &arg_shape[arg_at];
            if param_dim == UNKNOWN_DIM {
                continue;
            }
            let is_param_concrete = param_dim.parse::<usize>().is_ok();

            if is_param_concrete {
                if dims_conflict(param_dim, arg_dim) {
                    return Err(format!(
                        "call to {}: argument '{}' dim {} expected {}, got {}",
                        target_name, param_name, dim_idx, param_dim, arg_dim
                    ));
                }
            } else if let Some(existing) = binding.get(param_dim) {
                if dims_conflict(existing, arg_dim) {
                    let message = format!(
                        "call to {}: dim '{}' cannot be both '{}' and '{}'",
                        target_name, param_dim, existing, arg_dim
                    );
                    conflicts.add(existing, arg_dim, message)?;
                }
            } else {
                binding.insert(param_dim.clone(), arg_dim.clone());
            }
        }
    }
    conflicts.finish()?;
    for (param, _) in param_shapes.iter().filter(|(_, shape)| shape.is_empty()) {
        let value = || ints.get(param).cloned().unwrap_or_else(|| UNKNOWN_DIM.to_string());
        binding.entry(param.clone()).or_insert_with(value);
    }
    let bound = positional_arg_shapes.iter().filter_map(|(param, _)| param_shapes.get(*param));
    lose_names(&mut binding, bound.flatten().filter(|dim| is_expression_dim(dim)));
    Ok(binding)
}

/// Whether `dim` is computed from other dims: `n*2`, `h//p`, `n+1`.
fn is_expression_dim(dim: &str) -> bool {
    !is_variadic_dim(dim) && dim.contains(['*', '/', '+', '-', '%'])
}

/// Make each name of `dims` that `binding` does not hold unknown: the call
/// says nothing about it.
fn lose_names<'d>(binding: &mut HashMap<String, String>, dims: impl Iterator<Item = &'d String>) {
    for word in dims.flat_map(|dim| dim_words(dim)).filter(|word| word.starts_with(char::is_alphabetic) && !has_mark(word)) {
        if !binding.contains_key(word) {
            binding.insert(word.to_string(), UNKNOWN_DIM.to_string());
        }
    }
}

/// For each dim of `param`, the axis of `arg` that it stands for. A variadic dim
/// stands for any number of axes, so only the dims before and after it have one
/// axis. A dim with `None` has no axis that the file proves. `None` for a count
/// of dims that no variadic dim explains.
fn aligned_axes(param: &[String], arg: &[String]) -> Option<Vec<Option<usize>>> {
    let param_at = param.iter().position(|dim| is_variadic_dim(dim));
    let arg_at = arg.iter().position(|dim| is_variadic_dim(dim));
    let (head, tail) = match (param_at, arg_at) {
        (None, None) if param.len() != arg.len() => return None,
        (None, None) => (param.len(), 0),
        (Some(_), None) if arg.len() + 1 < param.len() => return None,
        (None, Some(_)) if param.len() + 1 < arg.len() => return None,
        (Some(p), Some(a)) => (p.min(a), (param.len() - p - 1).min(arg.len() - a - 1)),
        (Some(p), None) => (p, param.len() - p - 1),
        (None, Some(a)) => (a, arg.len() - a - 1),
    };
    let mut axes = vec![None; param.len()];
    for (at, axis) in axes.iter_mut().enumerate().take(head) {
        *axis = Some(at);
    }
    for back in 1..=tail {
        axes[param.len() - back] = Some(arg.len() - back);
    }
    // One variadic dim that meets one axis, or another variadic dim, is that axis.
    if param.len() == arg.len()
        && let Some(at) = param_at.filter(|at| arg_at.is_none_or(|arg_at| arg_at == *at))
    {
        axes[at] = Some(at);
    }
    Some(axes)
}

fn substitute_dims(shape: &[String], binding: &HashMap<String, String>) -> Vec<String> {
    let mut out = Vec::with_capacity(shape.len());
    for dim in shape {
        let value = substitute_dim(dim, binding);
        match value.contains(AXIS_BREAK) {
            true => out.extend(value.split(AXIS_BREAK).filter(|axis| !axis.is_empty()).map(str::to_string)),
            false => out.push(value),
        }
    }
    out
}

/// Stands between the axes that one variadic dim is bound to.
const AXIS_BREAK: char = '\u{2}';

/// `axes` as the value of a variadic dim. `substitute_dims` splits it.
fn joined_axes(axes: &[String]) -> String {
    if axes.is_empty() { AXIS_BREAK.to_string() } else { axes.join(&AXIS_BREAK.to_string()) }
}

/// `dim` with each name that `binding` holds replaced by its value, so that a
/// form such as `q-1` follows `q`.
fn substitute_dim(dim: &str, binding: &HashMap<String, String>) -> String {
    let bound = |word: &str| binding.get(word.strip_prefix(FREE_DIM).unwrap_or(word));
    if let Some(value) = bound(dim) {
        return value.clone();
    }
    if let Some(at) = dim.rfind(['+', '-'])
        && let Ok(amount) = dim[at..].parse::<i64>()
        && let Some(value) = bound(&dim[..at])
        && let Some(moved) = offset_dim(value, -amount)
    {
        return if is_named_size(value) { moved } else { UNKNOWN_DIM.to_string() };
    }
    let is_word = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
    let mut out = String::with_capacity(dim.len());
    let mut rest = dim;
    while !rest.is_empty() {
        let end = rest.find(|c| !is_word(c)).unwrap_or(rest.len());
        match bound(&rest[..end]) {
            Some(value) if !is_named_size(value) => return UNKNOWN_DIM.to_string(),
            Some(value) if out.len() + value.len() > MAX_DIM_TEXT => return UNKNOWN_DIM.to_string(),
            Some(value) => {
                let product = out.ends_with(['*', '/', '%']) || rest[end..].starts_with(['*', '/', '%']);
                out.push_str(&if product { operand_text(value) } else { factor_text(value) });
            }
            None => out.push_str(&rest[..end]),
        }
        rest = &rest[end..];
        let other = rest.find(is_word).unwrap_or(rest.len());
        out.push_str(&rest[..other]);
        rest = &rest[other..];
    }
    match fold_integers(&out) {
        Some(value) if value >= 0 => value.to_string(),
        _ => bounded_dim(offset_dim(&out, 0).unwrap_or(out)),
    }
}

/// A function, its text, and whether a name of its body holds a tuple.
type TracedFunction<'t, 'x> = (Node<'t>, &'x str, &'x dyn Fn(&str) -> bool);

/// Fallback for a same-file `self.<method>(...)` call whose callee has no
/// `-> ReturnType` annotation (the common `forward(self, x: Float[Array,
/// "..."])` style with only param annotations): trace the callee's body for
/// a single, non-nested `return <name>` statement and use `<name>`'s shape
/// as already computed in the callee's *own* function scope.
///
/// This works without any cross-function seeding because methods are
/// analyzed in one global source-order pass — a callee defined earlier in
/// the same class (like `forward` before a later `loss` that calls it) has
/// already had its own body's assignments shaped using its own param
/// annotations by the time any call site is reached. Only a bare-identifier
/// return is traced; anything else (an inline expression, a tuple, no
/// `return`, or more than one distinct `return` target) stays `None` —
/// matching the project's "approximate, not exhaustive" convention rather
/// than building a general expression re-evaluator across scopes.
fn trace_user_function_return(
    callee: &FunctionShapeScope,
    binding: &HashMap<String, String>,
    (func_node, text, is_tuple): TracedFunction,
) -> Result<Option<Vec<String>>, String> {
    let Some(body) = func_node.child_by_field_name("body") else {
        return Ok(None);
    };
    let mut return_name = None;
    if collect_bare_return_identifiers(body, text, &mut return_name).is_none() {
        return Ok(None);
    }
    let Some(return_name) = return_name else {
        return Ok(None);
    };
    let Some(return_shape) = callee.shapes.get(&return_name).filter(|_| !is_tuple(&return_name)) else {
        return Ok(None);
    };
    let of_object = |dim: &String| if dim.contains(OWNER_MARK) { UNKNOWN_DIM.to_string() } else { dim.clone() };
    let return_shape: Vec<String> = return_shape.iter().map(of_object).collect();
    Ok(Some(callee_dims_in_caller(&return_shape, binding, &|_| true)))
}

/// Walk a function body collecting `return <identifier>` targets. Returns
/// `None` (via the `?` at call sites) as soon as a non-identifier or a
/// second, differently-named return target is seen, signalling "not
/// traceable" to the caller.
fn collect_bare_return_identifiers(
    block: Node,
    text: &str,
    found: &mut Option<String>,
) -> Option<()> {
    for i in 0..block.named_child_count() {
        let child = block.named_child(i as u32)?;
        match child.kind() {
            "return_statement" => {
                let value = child.named_child(0)?;
                if value.kind() != "identifier" {
                    return None;
                }
                let name = value.utf8_text(text.as_bytes()).ok()?.to_string();
                match found {
                    Some(existing) if *existing != name => return None,
                    _ => *found = Some(name),
                }
            }
            "function_definition" | "class_definition" | "lambda" => continue,
            _ => collect_bare_return_identifiers(child, text, found)?,
        }
    }
    Some(())
}

// ── Lazy call-site parameter seeding ────────────────────────────────────
//
// The mechanism above (`bind_user_function_args` / `bind_and_substitute` /
// `trace_user_function_return`) requires the callee's OWN annotations (or,
// for the bare-identifier-return fallback, shapes the callee's body already
// computed from its own annotations in the one global whole-file pass) —
// it can never shape a callee whose parameters aren't annotated, even when
// every call site passes fully-shaped arguments (`llm.txt`'s "Known
// architectural limit"). The functions below are the extension: resolve a
// call to a same-file function/closure/method scope, seed its UN-annotated
// params from this call site's argument shapes, and evaluate its body on
// demand ("lazily", i.e. only when a call site actually needs it).

/// Recursion/cycle guard depth cap for `specialize_callee_call` — deep but
/// non-cyclic call chains bail rather than recursing unboundedly.
const MAX_SPECIALIZATION_DEPTH: usize = 8;

/// The deepest nesting of one expression that the analysis reads. A deeper form
/// has no shape, so that a hostile file cannot use up the stack.
const MAX_EXPRESSION_DEPTH: usize = 200;

/// The expressions that one statement of the file can evaluate, with the bodies
/// of its calls. Each call also costs one step for each node of the callee. The
/// statement that costs the most in `bench/stress` and `corpus` uses 133 steps. A statement
/// that reaches it has no shape, so that the work on a file stays linear in its
/// statements. The limit is per statement, so that a unit gives the same result
/// in an incremental run.
const MAX_STATEMENT_STEPS: usize = 20_000;

/// Outcome of lazily evaluating a same-file callee's body with seeded
/// parameter shapes.
#[derive(Debug, Default)]
struct SpecializedReturn {
    /// Shape of the return expression when it is NOT a bare tuple literal —
    /// covers a bare-identifier return, a general `return <expr>`, and the
    /// "every `return` statement names the same identifier" case.
    single: Option<Vec<String>>,
    /// Per-element shapes when the (single) return statement's expression
    /// is a bare tuple literal `return (a, b, ...)` — needed by `lax.scan`
    /// body seeding, which needs the carry and the per-step output
    /// individually rather than collapsed into one shape.
    tuple: Option<Vec<Option<Vec<String>>>>,
    /// Each returned item that is a container.
    trees: Vec<(Option<usize>, Tree)>,
}

impl SpecializedReturn {
    fn dims_mut(&mut self) -> impl Iterator<Item = &mut String> {
        let leaves = self.trees.iter_mut().flat_map(|(_, tree)| tree).filter_map(|(_, shape)| shape.as_mut());
        self.single.iter_mut().chain(self.tuple.iter_mut().flatten().flatten()).chain(leaves).flatten()
    }
}

/// This function's own `return` statement expression node(s), not
/// descending into nested function/class/lambda bodies (a `return` there
/// belongs to a different scope). Mirrors `collect_bare_return_identifiers`
/// but collects the expression node itself rather than requiring/parsing a
/// bare identifier, so the caller can evaluate arbitrary expressions.
fn collect_own_return_exprs<'t>(block: Node<'t>, out: &mut Vec<Node<'t>>) {
    for i in 0..block.named_child_count() {
        let Some(child) = block.named_child(i as u32) else {
            continue;
        };
        match child.kind() {
            // A `return` with no value gives `None`: the statement stands for it.
            "return_statement" => out.push(child.named_child(0).unwrap_or(child)),
            "function_definition" | "class_definition" | "lambda" => continue,
            _ => collect_own_return_exprs(child, out),
        }
    }
}

/// The shape of one returned value in the live scope. The elements of a tuple
/// literal (also `return a, b`, an `expression_list`) are kept distinct.
fn returned_value(node: Node, ctx: &mut ShapeCtx) -> SpecializedReturn {
    let mut trees = Vec::new();
    let mut value = |at: Option<usize>, node: Node| {
        let (shape, tree) = value_of(node, ctx);
        trees.extend(tree.map(|tree| (at, tree)));
        shape
    };
    let (single, tuple) = match node.kind() {
        "tuple" | "expression_list" => {
            let items = return_items(node).into_iter().enumerate();
            (None, Some(items.map(|(at, item)| value(Some(at), item)).collect()))
        }
        _ => (value(None, node), None),
    };
    SpecializedReturn { single, tuple, trees }
}

/// The return of a callee with the return statements `returns`. A single one is
/// read in the scope at the end of the body. Several were read where they stand
/// (`Event::Return`, `read`), and only a shape that all of them give counts.
fn trace_specialized_return(returns: &[Node], read: Vec<SpecializedReturn>, ctx: &mut ShapeCtx) -> SpecializedReturn {
    if returns.iter().any(|node| node.kind() == "return_statement") {
        return SpecializedReturn::default();
    }
    if let [only] = returns {
        return returned_value(*only, ctx);
    }
    if returns.is_empty() || read.len() != returns.len() {
        return SpecializedReturn::default();
    }
    let same = |values: Vec<Option<Vec<String>>>| values.iter().all(|value| *value == values[0]).then(|| values[0].clone()).flatten();
    let trees = read[0].trees.iter().filter(|tree| read.iter().all(|value| value.trees.contains(tree))).cloned().collect();
    if !returned_tuples(returns) {
        return SpecializedReturn { single: same(read.into_iter().map(|value| value.single).collect()), tuple: None, trees };
    }
    let Some(tuples) = read.into_iter().map(|value| value.tuple).collect::<Option<Vec<_>>>() else {
        return SpecializedReturn::default();
    };
    let items = (0..tuples[0].len()).map(|at| same(tuples.iter().map(|items| items[at].clone()).collect())).collect();
    SpecializedReturn { single: None, tuple: Some(items), trees }
}

fn return_items(node: Node) -> Vec<Node> {
    node.named_children(&mut node.walk()).filter(|item| item.kind() != "comment").collect()
}

/// Whether each of `returns` is a tuple literal, all of one length.
fn returned_tuples(returns: &[Node]) -> bool {
    let len = |node: &Node| {
        let items = return_items(*node);
        let plain = matches!(node.kind(), "tuple" | "expression_list") && items.iter().all(|item| item.kind() != "list_splat");
        plain.then_some(items.len())
    };
    match returns {
        [] => false,
        [only] => matches!(only.kind(), "tuple" | "expression_list"),
        [first, rest @ ..] => len(first).is_some_and(|count| rest.iter().all(|node| len(node) == Some(count))),
    }
}

/// `specialize_callee_call` with the arguments of a call. The body reads a size
/// parameter by its name, which is right for its hints and means nothing in the
/// caller. When the result has such a name, the body runs once more, with no
/// hints, on the values of the arguments.
fn specialize_with_arguments(
    callee_idx: usize,
    mut seeded: Seeded,
    args: &[CallArgument],
    call_byte: usize,
    replace_annotations: bool,
    ctx: &mut ShapeCtx,
) -> Option<SpecializedReturn> {
    let defaults = left_out_defaults(callee_idx, args, ctx);
    let function = (*ctx.scope_function_nodes.get(callee_idx)?)?;
    let bound = bound_parameters(function, ctx.text, args);
    let value_of = |param: &str| bound.iter().find(|(name, _)| name == param).map(|(_, value)| *value);
    seeded.values = plain_values(callee_idx, function, &bound, args, call_byte, ctx);
    seeded.given = given_arguments(callee_idx, &bound, call_byte, ctx);
    // A parameter that is no array. The argument `n` for the parameter `n` has
    // one name in both scopes.
    let of_param = |word: &str, param: &str| word.split('.').next() == Some(param);
    let sizes: Vec<String> = without_receiver(&ctx.scopes[callee_idx].all_params)
        .iter()
        .filter(|param| seeded.shapes.get(*param).is_none_or(Vec::is_empty) && value_of(param) != Some(param))
        .filter(|param| !defaults.iter().any(|(name, _)| name == *param))
        .cloned()
        .collect();
    let names_size = |dim: &String| {
        dim_words(dim).any(|word| sizes.iter().any(|size| of_param(word, size)))
    };
    // A dim of the caller with the name of the parameter: the hints of the body
    // cannot tell the two apart.
    let shares_name = seeded.shapes.values().flatten().chain(seeded.tree_dims()).any(names_size);
    seeded.blind |= shares_name;
    let again = Seeded { blind: true, ..seeded.clone() };
    let runs = ctx.body_runs.len();
    let mut ret = specialize_callee_call(callee_idx, seeded, defaults.clone(), call_byte, replace_annotations, ctx)?;
    let value = |param: &String| {
        let value = value_of(param).and_then(|value| ctx.int_argument(value, call_byte));
        (param.clone(), value.unwrap_or_else(|| UNKNOWN_DIM.to_string()))
    };
    let values: Vec<(String, String)> = sizes.iter().map(value).collect();
    let known = ret.tuple.iter().flatten().chain([&ret.single]).any(Option::is_some) && !ret.dims_mut().any(|dim| dim == UNKNOWN_DIM);
    // The body can need the integer and not the name: `x[n:]`, `range(n)`.
    let needs_values = !known && values.iter().any(|(_, value)| value != UNKNOWN_DIM);
    if needs_values || ret.dims_mut().any(|dim| names_size(dim)) {
        let values = values.into_iter().chain(defaults).collect();
        ret = specialize_callee_call(callee_idx, again, values, call_byte, replace_annotations, ctx)?;
        let (hints, reads_default) = std::mem::take(&mut ctx.silent_hints);
        if let Some(run) = ctx.body_runs[runs..].iter_mut().rfind(|run| run.scope == callee_idx) {
            run.reads_default |= reads_default;
            fill_hints(run, hints);
        }
    }
    // `cfg.n` of the parameter `cfg`.
    for dim in ret.dims_mut() {
        if dim_words(dim).any(|word| word.contains('.') && sizes.iter().any(|size| of_param(word, size))) {
            *dim = UNKNOWN_DIM.to_string();
        }
    }
    Some(ret)
}

/// The parameters of `function` that a call gives a number, `None`, `True`, or
/// `False`, or a tuple of integers (`ShapeCtx::param_values`), as an argument or by the default, when
/// the body never binds them again.
fn plain_values(
    callee_idx: usize,
    function: Node,
    bound: &[(String, &str)],
    args: &[CallArgument],
    call_byte: usize,
    ctx: &ShapeCtx,
) -> Vec<(String, String)> {
    let spread = args.iter().any(|arg| {
        matches!(arg, CallArgument::Positional { value } | CallArgument::Keyword { value, .. } if value.starts_with('*'))
    });
    let is_plain = |value: &str| matches!(value, "None" | "True" | "False") || value.parse::<f64>().is_ok() && !value.trim_start_matches(['+', '-']).starts_with(char::is_alphabetic);
    let given = |value: &str| {
        if is_plain(value) {
            return Some(value.to_string());
        }
        if let Some(items) = value.strip_prefix('(').and_then(|value| value.strip_suffix(')')) {
            let integer = |item: &str| ctx.argument_value(item.trim(), call_byte).filter(|item| item.parse::<i64>().is_ok());
            let items = split_top_level(items.trim_end().trim_end_matches(','));
            let items = items.into_iter().map(integer).collect::<Option<Vec<_>>>()?;
            return Some(format!("({},)", items.join(", ")));
        }
        if !value.chars().all(|c| c.is_alphanumeric() || c == '_') || has_mark(value) {
            return None;
        }
        let at = ctx.root.descendant_for_byte_range(call_byte, call_byte)?;
        let (owner, _) = nearest_binding(at, value, ctx);
        let held = function_scope(owner, ctx).and_then(|scope| ctx.param_values.get(&(scope, value.to_string())));
        held.cloned().or_else(|| integer_tuple_of(at, value, ctx)).or_else(|| name_is_scalar(at, value, ctx, &mut Vec::new()).then(String::new))
    };
    let mut values = Vec::new();
    for param in without_receiver(&ctx.scopes[callee_idx].all_params) {
        let value = match bound.iter().find(|(name, _)| name == param) {
            Some((_, value)) => given(value),
            None if spread => None,
            None => layer_dims::default_text(function, param, ctx.text).filter(|value| is_plain(value)).map(str::to_string),
        };
        let Some(value) = value else { continue };
        let kept = !ctx.links.poisoned[callee_idx].contains(param)
            && ctx.name_values(callee_idx, param, usize::MAX).is_some_and(|values| values.is_empty());
        if kept {
            values.push((param.clone(), value));
        }
    }
    values
}

/// The expression that each parameter gets, when the body never binds the
/// parameter again.
fn given_arguments(callee_idx: usize, bound: &[(String, &str)], call_byte: usize, ctx: &ShapeCtx) -> Vec<(String, (usize, usize))> {
    let mut nodes = Vec::new();
    let mut up = ctx.root.descendant_for_byte_range(call_byte, call_byte);
    // `call_byte` is the start of the call, of the arguments of `vmap(f)(x)`, or
    // of `f` in `grad(f)(x)`. The text of an argument tells which one it is.
    while let Some(node) = up {
        if let Some(arguments) = node.child_by_field_name("arguments").filter(|_| node.kind() == "call") {
            nodes.extend(arguments.named_children(&mut arguments.walk()).map(|node| node.child_by_field_name("value").filter(|_| node.kind() == "keyword_argument").unwrap_or(node)));
        }
        let inside = |parent: &Node| matches!(parent.kind(), "call" | "argument_list" | "attribute" | "parenthesized_expression");
        up = node.parent().filter(inside);
    }
    let argument = |(param, value): &(String, &str)| {
        let text = ctx.synthetic_text.get(*value).map_or(*value, String::as_str);
        let node = nodes.iter().find(|node| ctx.text.get(node.byte_range()) == Some(text))?;
        let kept = !ctx.links.poisoned[callee_idx].contains(param)
            && ctx.name_values(callee_idx, param, usize::MAX).is_some_and(|values| values.is_empty());
        kept.then(|| (param.clone(), (node.start_byte(), node.end_byte())))
    };
    bound.iter().filter_map(argument).collect()
}

/// The parameters that a call seeds with a tuple carry (`tuple_carries`), with
/// the number of its items.
type CarryParams = Vec<(String, usize)>;

/// The parameters that a call gives a value.
#[derive(Clone, Default)]
struct Seeded {
    shapes: HashMap<String, Vec<String>>,
    carries: CarryParams,
    /// The other tuples (`tuple_items`).
    items: Vec<(String, TupleItems)>,
    trees: Vec<(String, Tree)>,
    modules: Vec<(String, Submodule)>,
    values: Vec<(String, String)>,
    /// `ShapeCtx::param_args`.
    given: Vec<(String, (usize, usize))>,
    /// An argument is a parameter without a shape of the caller or of a scope
    /// around it, and no call of that scope runs now: a later call can give it,
    /// so this call writes no hints back.
    blind: bool,
}

impl Seeded {
    fn tree_dims(&self) -> impl Iterator<Item = &String> {
        self.trees.iter().flat_map(|(_, tree)| tree).filter_map(|(_, shape)| shape.as_ref()).flatten()
    }

    /// Each array that a parameter of `params` gets, when it has an annotation,
    /// with an item of a tuple as the parameter `p[i]` (`flat_annotations`).
    fn annotated<'p>(
        &self,
        params: impl Iterator<Item = &'p String>,
        declared: &HashMap<String, Vec<String>>,
        tuples: &HashMap<String, TupleItems>,
    ) -> Vec<(String, Vec<String>)> {
        let mut found = Vec::new();
        for param in params {
            if let Some(shape) = self.shapes.get(param).filter(|_| declared.contains_key(param)) {
                found.push((param.clone(), shape.clone()));
            }
            let given = self.items.iter().find(|(name, _)| name == param).map(|(_, items)| items);
            let fits = |items: &&TupleItems| tuples.get(param).is_some_and(|declared| declared.len() == items.len());
            for (at, item) in given.filter(fits).into_iter().flatten().enumerate() {
                found.extend(item.clone().map(|shape| (format!("{param}[{at}]"), shape)));
            }
        }
        found
    }
}

/// The annotations of a callee, with an item of the tuple parameter `p` as the
/// parameter `p[i]`, so that one rule binds both.
fn flat_annotations<'d>(
    declared: &'d HashMap<String, Vec<String>>,
    tuples: &HashMap<String, TupleItems>,
) -> Cow<'d, HashMap<String, Vec<String>>> {
    if tuples.is_empty() {
        return Cow::Borrowed(declared);
    }
    let mut flat = declared.clone();
    for (param, items) in tuples {
        let items = items.iter().enumerate();
        flat.extend(items.filter_map(|(at, item)| Some((format!("{param}[{at}]"), item.clone()?))));
    }
    Cow::Owned(flat)
}

/// The hints and the final shapes of the body of `scope` in one known call.
struct BodyRun {
    scope: usize,
    hints: Vec<AssignmentShape>,
    shapes: HashMap<String, Vec<String>>,
    /// A dim is the default of a parameter, where other calls show its name.
    reads_default: bool,
}

/// Add what the run with the integers of the call knows and `run`, with the
/// names of the parameters, does not.
fn fill_hints(run: &mut BodyRun, hints: Vec<AssignmentShape>) {
    for hint in hints {
        match run.hints.iter_mut().find(|known| known.line == hint.line && known.name == hint.name) {
            None => {
                run.shapes.entry(hint.name.clone()).or_insert_with(|| hint.shape.clone());
                run.hints.push(hint);
            }
            Some(known) if known.shape.len() == hint.shape.len() => {
                for (dim, given) in known.shape.iter_mut().zip(hint.shape).filter(|(dim, _)| *dim == UNKNOWN_DIM || dim.contains(HIDDEN_NAME)) {
                    *dim = given;
                }
            }
            Some(_) => {}
        }
    }
}

/// What `shape` and `other` have in common: a dim that differs is unknown.
/// `None` when the ranks differ.
fn join_shapes(shape: &[String], other: &[String], keeps: impl Fn(&str) -> bool) -> Option<Vec<String>> {
    if shape == other {
        return Some(shape.to_vec());
    }
    if shape.len() != other.len() || shape.iter().chain(other).any(|dim| is_variadic_dim(dim)) {
        return None;
    }
    let dims = shape.iter().zip(other);
    Some(dims.map(|(a, b)| if a == b || keeps(a) { a.clone() } else { UNKNOWN_DIM.to_string() }).collect())
}

/// The hints of each called body, by scope, that are true for every known
/// call. The scopes get their shapes in the same way, and so do the unknown
/// axes of the hints that the bodies have without a call.
fn join_body_runs(ctx: &mut ShapeCtx) -> Vec<(usize, Vec<AssignmentShape>)> {
    let mut runs = std::mem::take(&mut ctx.body_runs);
    runs.sort_by_key(|run| (run.scope, run.reads_default));
    let mut joined: Vec<(usize, Vec<AssignmentShape>)> = Vec::new();
    let mut runs = runs.into_iter().peekable();
    while let Some(BodyRun { scope, mut hints, mut shapes, reads_default }) = runs.next() {
        while let Some(run) = runs.next_if(|run| run.scope == scope) {
            let params = &ctx.scopes[scope].all_params;
            let keeps = |dim: &str| run.reads_default && params.iter().any(|param| param == dim);
            if hints != run.hints {
                let mut others: HashMap<(u32, &str), &[String]> = HashMap::new();
                for hint in &run.hints {
                    others.entry((hint.line, &hint.name)).or_insert(&hint.shape);
                }
                hints.retain_mut(|hint| {
                    let other = others.get(&(hint.line, hint.name.as_str()));
                    let shape = other.and_then(|other| join_shapes(&hint.shape, other, keeps));
                    shape.map(|shape| hint.shape = shape).is_some()
                });
            }
            if shapes != run.shapes {
                shapes.retain(|name, shape| {
                    let joined = run.shapes.get(name).and_then(|other| join_shapes(shape, other, keeps));
                    let declared = || ctx.original_shapes.get(scope)?.get(name).cloned();
                    let joined = match joined {
                        Some(joined) if joined == *shape => return true,
                        joined => declared().or(joined),
                    };
                    joined.map(|joined| *shape = joined).is_some()
                });
            }
        }
        // The body alone keeps the name of a parameter that has a default.
        if reads_default {
            let own = &mut ctx.scopes[scope].shapes;
            shapes.into_iter().for_each(|(name, shape)| _ = own.entry(name).or_insert(shape));
        } else {
            ctx.scopes[scope].shapes = shapes;
        }
        joined.push((scope, hints));
    }
    // An axis that the body alone does not know has the size of the calls.
    let unknown = |dim: &String| dim == UNKNOWN_DIM || dim.contains(HIDDEN_NAME);
    let mut open: Vec<&mut AssignmentShape> = ctx.assignment_shapes.iter_mut().filter(|hint| hint.shape.iter().any(unknown)).collect();
    if !open.is_empty() {
        let mut known: HashMap<(u32, &str), &[String]> = HashMap::new();
        for hint in joined.iter().flat_map(|(_, hints)| hints) {
            known.entry((hint.line, &hint.name)).or_insert(&hint.shape);
        }
        for hint in &mut open {
            let Some(shape) = known.get(&(hint.line, hint.name.as_str())).filter(|shape| shape.len() == hint.shape.len()) else {
                continue;
            };
            for (dim, given) in hint.shape.iter_mut().zip(*shape).filter(|(dim, _)| unknown(dim)) {
                dim.clone_from(given);
            }
        }
    }
    joined
}

/// Lazily evaluate a same-file callee scope's body with `seeded_params`
/// merged on top of its own jaxtyping annotations, in an ephemeral
/// specialized copy of its scope — so one call site's argument shapes never
/// corrupt another's.
///
/// SPECIALIZATION vs GLOBAL STATE: the first specialization of a scope leaves
/// its shapes in the scope, and every later one puts back what it found. The
/// hints of the body and its hover shapes hold for all calls (`BodyRun`). An
/// error of the body stays when any call proves it.
///
/// `replace_annotations`: seeded shapes replace the annotations of the
/// parameters they name, so the body is evaluated in the caller's dims. Plain
/// seeding only fills the parameters without an annotation.
///
/// Recursion/cycles: re-entering a scope already being specialized (a
/// direct or mutual recursive call) returns `None` immediately, and the
/// active-specialization stack is capped at `MAX_SPECIALIZATION_DEPTH`.
#[allow(clippy::too_many_arguments)]
fn specialize_callee_call(
    callee_idx: usize,
    Seeded { shapes: seeded_params, carries: carry_params, items, trees, modules, values, given, blind }: Seeded,
    defaults: Vec<(String, String)>,
    call_byte: usize,
    replace_annotations: bool,
    ctx: &mut ShapeCtx,
) -> Option<SpecializedReturn> {
    if ctx.active_specializations.contains(&callee_idx)
        || ctx.active_specializations.len() >= MAX_SPECIALIZATION_DEPTH
    {
        return None;
    }
    let func_node = (*ctx.scope_function_nodes.get(callee_idx)?)?;
    // A call reads the whole body, also the parts that use no expression step.
    ctx.steps_left = ctx.steps_left.checked_sub(func_node.descendant_count())?;

    // Always start from the call-site-independent baseline (`original_
    // shapes`), NEVER from the live `scopes[callee_idx].shapes` — the live
    // map may already hold a prior call site's seeded params/locals
    // (first-call-wins write-back), and cloning that would leak this
    // call's un-annotated params from a DIFFERENT call site's shapes.
    let mut specialized_shapes = ctx
        .original_shapes
        .get(callee_idx)
        .cloned()
        .unwrap_or_default();
    for (name, shape) in seeded_params {
        if replace_annotations {
            specialized_shapes.insert(name, shape);
        } else {
            specialized_shapes.entry(name).or_insert(shape);
        }
    }

    // A fully annotated callee already has its own hover shapes from the
    // whole-file pass; a call that replaces annotations must not overwrite them.
    let has_say = !blind && !(replace_annotations && callee_all_params_annotated(callee_idx, ctx));
    let saved_shapes = std::mem::replace(&mut ctx.scopes[callee_idx].shapes, specialized_shapes);
    let saved_carries: Vec<_> = ctx
        .tuple_carries
        .extract_if(|(scope, _), _| *scope == callee_idx)
        .collect();
    ctx.tuple_carries
        .extend(carry_params.into_iter().map(|(param, len)| ((callee_idx, param), len)));
    let saved_items: Vec<_> = ctx.tuple_items.extract_if(|(scope, _), _| *scope == callee_idx).collect();
    let mut tuples = ctx.scopes[callee_idx].tuple_params.clone();
    for (param, items) in items {
        if replace_annotations {
            tuples.insert(param, items);
        } else {
            tuples.entry(param).or_insert(items);
        }
    }
    ctx.tuple_items.extend(tuples.into_iter().map(|(param, items)| ((callee_idx, param), items)));
    let saved_trees: Vec<_> = ctx.trees.extract_if(|(scope, _), _| *scope == callee_idx).collect();
    ctx.trees.extend(trees.into_iter().map(|(param, tree)| ((callee_idx, param), tree)));
    let errors_before = ctx.errors.len();
    let assignments_before = ctx.assignment_shapes.len();
    let runs_before = ctx.body_runs.len();
    let saved_dims: Vec<_> = ctx.scalar_dims.extract_if(|(scope, _), _| *scope == callee_idx).collect();
    let saved_defaults = ctx.call_defaults.clone();
    ctx.call_defaults.extend(defaults.into_iter().map(|(param, value)| ((callee_idx, param), value)));
    let read_before = ctx.default_read.replace(false);

    ctx.param_modules.extend(modules.into_iter().map(|(param, module)| ((callee_idx, param), module)));
    // A check of a name of the body can read the arguments of this call.
    let own_checks = !values.is_empty() || !given.is_empty();
    let saved_checks = own_checks.then(|| ctx.name_checks.take());
    ctx.param_values.extend(values.into_iter().map(|(param, value)| ((callee_idx, param), value)));
    ctx.param_args.extend(given.into_iter().map(|(param, range)| ((callee_idx, param), range)));
    ctx.active_specializations.push(callee_idx);
    let reads_enclosing_live = ctx.links.parent[callee_idx].is_some_and(|parent| {
        ctx.links.scope_index.lookup(call_byte)
            .is_some_and(|call_scope| ctx.call_sees_live(call_scope, parent))
    });
    if reads_enclosing_live {
        ctx.call_time.push(callee_idx);
    }

    // Re-collect just this callee's own assignments (cheap — bounded by its
    // own body size, not the whole file) and replay them through the same
    // per-assignment logic the top-level pass uses. Items whose innermost
    // scope isn't exactly `callee_idx` belong to a nested closure defined
    // inside this body — that closure gets its own scope and is evaluated
    // lazily, on its own, if/when it is itself called.
    let mut returns = Vec::new();
    if let Some(body) = func_node.child_by_field_name("body") {
        collect_own_return_exprs(body, &mut returns);
    }
    let outer_returns = std::mem::replace(&mut ctx.returned, (returns.len() > 1).then(|| (callee_idx, Vec::new())));
    let body_assignments = collect_assignment_items(func_node, ctx.text).unwrap_or_default();
    process_assignment_items(func_node, body_assignments, Some(callee_idx), ctx);
    let read = std::mem::replace(&mut ctx.returned, outer_returns);
    let mut ret = trace_specialized_return(&returns, read.map(|(_, read)| read).unwrap_or_default(), ctx);
    // An integer of the body with no proven dim means nothing in the caller.
    let is_open_local = |word: &str| {
        !ctx.scopes[callee_idx].all_params.iter().any(|param| param == word)
            && !ctx.scalar_dims.contains_key(&(callee_idx, word.to_string()))
            && ctx.scopes[callee_idx].shapes.get(word).is_none_or(Vec::is_empty)
            && ctx.links.hiding(callee_idx, ctx.scopes).contains(word)
    };
    // The next call of the body can hold another object.
    let own_object = format!("{OWNER_MARK}{callee_idx}_");
    for dim in ret.dims_mut() {
        if dim_words(dim).any(is_open_local) || dim.contains(&own_object) {
            *dim = UNKNOWN_DIM.to_string();
        }
    }

    ctx.active_specializations.pop();
    ctx.param_modules.retain(|(scope, _), _| *scope != callee_idx);
    if let Some(saved_checks) = saved_checks {
        ctx.name_checks.replace(saved_checks);
        ctx.param_values.retain(|(scope, _), _| *scope != callee_idx);
        ctx.param_args.retain(|(scope, _), _| *scope != callee_idx);
    }
    if reads_enclosing_live {
        ctx.call_time.pop();
    }
    ctx.call_defaults = saved_defaults;
    // A default holds for this call only, not at the definition.
    let reads_default = ctx.default_read.replace(read_before);
    let is_first = has_say && !reads_default && !ctx.specialized_scopes.contains(&callee_idx);
    // An error in the body is one of its return statements.
    let body = func_node.byte_range();
    for err in ctx.errors[errors_before..].iter_mut().filter(|err| body.contains(&err.range.start_byte)) {
        if !err.named {
            err.variable = String::new();
            err.named = true;
        }
    }

    let hints = ctx.assignment_shapes.split_off(assignments_before);
    if has_say {
        let has_names = ctx.original_shapes.get(callee_idx).is_some_and(|declared| {
            declared.values().flatten().any(|dim| dim.parse::<i64>().is_err())
        });
        // The body mixes the names of its annotations with the dims of this
        // call, so only two integers prove a conflict. An earlier run of the
        // body may have reported an error at the same place.
        let only_integers = !replace_annotations && has_names;
        let new = ctx.errors.split_off(errors_before);
        let repeats = |err: &ShapeError| ctx.errors.iter().any(|seen| seen.range == err.range && seen.kind == err.kind);
        let new: Vec<ShapeError> = new
            .into_iter()
            .filter(|err| (!only_integers || err.kind == ShapeErrorKind::Mismatch) && !repeats(err))
            .collect();
        ctx.errors.extend(new);
        if reads_default {
            ctx.body_runs[runs_before..].iter_mut().for_each(|run| run.reads_default = true);
        }
        let mut shapes = ctx.scopes[callee_idx].shapes.clone();
        for (_, name) in ctx.tuple_carries.keys().filter(|(scope, _)| *scope == callee_idx) {
            shapes.remove(name);
        }
        ctx.body_runs.push(BodyRun { scope: callee_idx, hints, shapes, reads_default });
    } else {
        ctx.errors.truncate(errors_before);
        ctx.body_runs.truncate(runs_before);
        ctx.silent_hints = (hints, reads_default);
    }
    ctx.trees.retain(|(scope, _), _| *scope != callee_idx);
    ctx.trees.extend(saved_trees);
    if is_first {
        ctx.specialized_scopes.insert(callee_idx);
    } else {
        ctx.scopes[callee_idx].shapes = saved_shapes;
        ctx.tuple_carries.retain(|(scope, _), _| *scope != callee_idx);
        ctx.tuple_carries.extend(saved_carries);
        ctx.tuple_items.retain(|(scope, _), _| *scope != callee_idx);
        ctx.tuple_items.extend(saved_items);
        ctx.scalar_dims.retain(|(scope, _), _| *scope != callee_idx);
        ctx.scalar_dims.extend(saved_dims);
    }

    Some(ret)
}

/// Whether every one of a callee's params (`all_params`, skipping a leading
/// `self`/`cls`) was statically annotated at extraction time — checked
/// against the immutable `original_shapes` snapshot, NOT the live (mutable)
/// `scopes[...].shapes`, so a prior specialization's write-back for a
/// DIFFERENT call site never makes this incorrectly report "fully
/// annotated" (see `original_shapes`'s doc comment).
fn callee_all_params_annotated(callee_idx: usize, ctx: &ShapeCtx) -> bool {
    let params = without_receiver(&ctx.scopes[callee_idx].all_params);
    let Some(original) = ctx.original_shapes.get(callee_idx) else {
        return false;
    };
    params.iter().all(|p| original.contains_key(p) || ctx.scopes[callee_idx].tuple_params.contains_key(p))
}

/// Map a call's resolved arguments onto the callee's declared parameters
/// (`bound_parameters`). Returns `(param_name, shape)` for every param whose
/// incoming argument shape is resolvable in the caller's scope; an
/// unresolvable argument just means that param goes unseeded (not a hard
/// bail) — any body expression that actually depends on it stays dark, same
/// as any other unresolvable lookup elsewhere in this evaluator.
fn seed_params_from_call(
    callee_idx: usize,
    args: &[CallArgument],
    caller_scope_idx: usize,
    call_byte: usize,
    ctx: &ShapeCtx,
) -> Seeded {
    let mut seeded = Seeded::default();
    let Some(function) = ctx.scope_function_nodes.get(callee_idx).copied().flatten() else {
        return seeded;
    };
    for (param, value) in bound_parameters(function, ctx.text, args) {
        let annotated = ctx.scopes[callee_idx].tuple_params.contains_key(&param);
        let tree = ctx.trees.get(&(caller_scope_idx, value.to_string()));
        let has_tree = tree.is_some();
        seeded.trees.extend(tree.map(|tree| (param.clone(), tree.clone())));
        let has_items = annotated || ctx.tuple_items.contains_key(&(caller_scope_idx, value.to_string()));
        if let Some(items) = has_items.then(|| ctx.tuple_of(value, caller_scope_idx)).flatten() {
            seeded.items.push((param, items));
        } else if let Some(shape) = ctx.carry_element(value, caller_scope_idx).filter(|_| !annotated) {
            seeded.shapes.insert(param.clone(), shape);
            let len = ctx.tuple_carries.get(&(caller_scope_idx, value.to_string())).copied();
            seeded.carries.push((param, len.unwrap_or(0)));
        } else if let Some(shape) = ctx.resolve_shape(value, caller_scope_idx).filter(|_| !annotated) {
            seeded.shapes.insert(param, shape);
        } else if let Some(module) = argument_module(value, call_byte, ctx) {
            seeded.modules.push((param, module));
        } else if !seeded.blind && !has_tree {
            seeded.blind = unshaped_parameter(value, caller_scope_idx, ctx);
        }
    }
    seeded
}

/// The module that the argument `value` of the call at `call_byte` holds.
fn argument_module(value: &str, call_byte: usize, ctx: &ShapeCtx) -> Option<Submodule> {
    if let Some((class, _)) = value.split_once('(') {
        ctx.hierarchy.class_named(class)?;
        let mut call = ctx.root.descendant_for_byte_range(call_byte, call_byte)?;
        while !matches!(call.kind(), "call" | "module") {
            call = call.parent()?;
        }
        let arguments = call.child_by_field_name("arguments")?;
        let mut cursor = arguments.walk();
        let given = arguments.named_children(&mut cursor).find_map(|argument| {
            let argument = argument.child_by_field_name("value").filter(|_| argument.kind() == "keyword_argument").unwrap_or(argument);
            (ctx.text.get(argument.byte_range()) == Some(value)).then_some(argument)
        })?;
        return constructed_module(given, ctx.text, ctx.imports.at(call_byte), ctx.hierarchy);
    }
    let known = module_holders(ctx).contains(value) || ctx.param_modules.keys().any(|(_, param)| param == value);
    let at = ctx.root.descendant_for_byte_range(call_byte, call_byte).filter(|_| known)?;
    if is_imported(ctx.imports.at(call_byte), value) || bound_in_expression(at, value, ctx.text) {
        return None;
    }
    name_module(at, value, ctx)
}

/// Whether `value` is a parameter of the scope `scope` or of a scope around it,
/// that no call which runs now gives a value.
fn unshaped_parameter(value: &str, mut scope: usize, ctx: &ShapeCtx) -> bool {
    if !value.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return false;
    }
    loop {
        if without_receiver(&ctx.scopes[scope].all_params).iter().any(|param| param == value) {
            return !ctx.active_specializations.contains(&scope);
        }
        match ctx.links.enclosing(scope) {
            Some(outer) if outer != scope => scope = outer,
            _ => return false,
        }
    }
}

/// The parameter of `function` that each argument of a call binds, by the
/// rules of Python, without a first parameter `self` or `cls`. A parameter
/// after `*` or `*args` takes only a keyword, and one before `/` only a
/// position. A splat in the call (`*xs`, `**kw`) may fill any parameter, so
/// no argument from it on binds.
fn bound_parameters<'a>(function: Node, text: &str, args: &'a [CallArgument]) -> Vec<(String, &'a str)> {
    let mut positional: Vec<String> = Vec::new();
    let mut keyword: Vec<String> = Vec::new();
    let mut keyword_only = false;
    if let Some(parameters) = function.child_by_field_name("parameters") {
        let mut cursor = parameters.walk();
        for parameter in parameters.named_children(&mut cursor) {
            let inner = match parameter.kind() {
                "typed_parameter" => parameter.named_child(0).unwrap_or(parameter),
                _ => parameter,
            };
            match inner.kind() {
                "positional_separator" => keyword.clear(),
                "keyword_separator" | "list_splat_pattern" => keyword_only = true,
                "dictionary_splat_pattern" | "comment" => {}
                _ => {
                    let name = match inner.kind() {
                        "identifier" => Some(inner),
                        _ => inner.child_by_field_name("name"),
                    };
                    let Some(name) = name.and_then(|name| text.get(name.byte_range())) else {
                        continue;
                    };
                    if !keyword_only {
                        positional.push(name.to_string());
                    }
                    keyword.push(name.to_string());
                }
            }
        }
    }
    if positional.first().is_some_and(|first| first == "self" || first == "cls") {
        let receiver = positional.remove(0);
        keyword.retain(|name| *name != receiver);
    }
    let mut bound = Vec::new();
    let mut at = 0usize;
    for arg in args {
        match arg {
            CallArgument::Positional { value } if value.starts_with('*') => break,
            CallArgument::Positional { value } => {
                if let Some(param) = positional.get(at) {
                    bound.push((param.clone(), value.as_str()));
                }
                at += 1;
            }
            CallArgument::Keyword { name, value } => {
                if keyword.contains(name) {
                    bound.push((name.clone(), value.as_str()));
                }
            }
        }
    }
    bound
}

/// Fallback for a same-file call whose callee (a top-level function, a
/// nested closure, or a `self.<method>`) has at least one un-annotated
/// parameter: seed the un-annotated params from this call site's resolved
/// argument shapes and evaluate the callee's body on demand. Fully annotated
/// callees use `bind_user_function_args` instead; this returns `None` for
/// them rather than redoing the annotation/bare-return-trace work.
fn apply_seeded_user_function(
    callee_idx: usize,
    call_byte: usize,
    args: &[CallArgument],
    caller_scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let seeded = seed_params_from_call(callee_idx, args, caller_scope_idx, call_byte, ctx);
    let ints = ctx.int_arguments(callee_idx, args, call_byte);
    let dims = CalleeDims::new(callee_idx, &seeded, &ints, ctx)?;
    let result = specialize_with_arguments(callee_idx, seeded, args, call_byte, false, ctx)?;
    ctx.give_trees(call_byte, result.trees, |shape| Some(dims.apply(&shape)));
    Some(dims.apply(&result.single?))
}

/// `apply_seeded_user_function` for a callee whose one `return` gives a
/// tuple: the shape of each item.
fn apply_seeded_user_tuple(
    callee_idx: usize,
    call_byte: usize,
    args: &[CallArgument],
    caller_scope_idx: usize,
    ctx: &mut ShapeCtx,
) -> Option<Vec<Option<Vec<String>>>> {
    let seeded = seed_params_from_call(callee_idx, args, caller_scope_idx, call_byte, ctx);
    let ints = ctx.int_arguments(callee_idx, args, call_byte);
    let dims = CalleeDims::new(callee_idx, &seeded, &ints, ctx)?;
    let result = specialize_with_arguments(callee_idx, seeded, args, call_byte, false, ctx)?;
    ctx.give_trees(call_byte, result.trees, |shape| Some(dims.apply(&shape)));
    let items = result.tuple?;
    Some(items.into_iter().map(|item| item.map(|shape| dims.apply(&shape))).collect())
}

/// How the dims of a specialized callee, which keeps the annotations of its
/// parameters, read in the caller (`callee_dims_in_caller`).
struct CalleeDims {
    /// The names of the annotations of the callee, bound to the arguments.
    binding: HashMap<String, String>,
    /// The names that the annotations of the callee use.
    names: HashSet<String>,
}

impl CalleeDims {
    /// `None` when an argument contradicts the annotation of its parameter.
    /// A name of an annotation that an unannotated argument also brings into
    /// the body has two meanings there, so its axis is unknown.
    fn new(callee_idx: usize, seeded: &Seeded, ints: &HashMap<String, String>, ctx: &ShapeCtx) -> Option<Self> {
        let tuples = &ctx.scopes[callee_idx].tuple_params;
        let declared = &*flat_annotations(ctx.original_shapes.get(callee_idx)?, tuples);
        let annotated = seeded.annotated(ctx.scopes[callee_idx].all_params.iter(), declared, tuples);
        let annotated: Vec<(&str, Vec<String>)> =
            annotated.iter().map(|(param, shape)| (param.as_str(), shape.clone())).collect();
        let mut binding = build_dim_binding(declared, "", &annotated, ints).ok()?;
        let words = |dims: &mut dyn Iterator<Item = &String>| -> HashSet<String> {
            dims.flat_map(|dim| dim_words(dim)).map(str::to_string).collect()
        };
        let brought = words(
            &mut seeded
                .shapes
                .iter()
                .filter(|(param, _)| !declared.contains_key(*param))
                .flat_map(|(_, shape)| shape)
                .chain(seeded.items.iter().filter(|(param, _)| !tuples.contains_key(param)).flat_map(|(_, items)| items.iter().flatten().flatten()))
                .chain(seeded.tree_dims()),
        );
        for (name, value) in &mut binding {
            if brought.contains(name) && !dims_canonically_equal(name, value) {
                *value = UNKNOWN_DIM.to_string();
            }
        }
        let names = words(&mut declared.values().flatten().chain(ctx.scopes[callee_idx].declared_dims()));
        Some(CalleeDims { binding, names })
    }

    fn apply(&self, shape: &[String]) -> Vec<String> {
        callee_dims_in_caller(shape, &self.binding, &|word| self.names.contains(word))
    }
}

/// A method's parameters without the leading `self`/`cls`.
impl ShapeCtx<'_> {
    /// The value of each `int` parameter of a callee that its body never binds
    /// again: an integer, or the name that the call writes, or the default.
    /// Any other argument has no entry.
    fn int_arguments(&self, callee_idx: usize, args: &[CallArgument], call_byte: usize) -> HashMap<String, String> {
        let mut values = HashMap::new();
        let Some(function) = self.scope_function_nodes.get(callee_idx).copied().flatten() else {
            return values;
        };
        // The cheap test first: few functions have a scalar parameter.
        let scalars = self.original_shapes[callee_idx].iter().filter(|(_, shape)| shape.is_empty()).map(|(name, _)| name);
        let scalars: Vec<&String> = scalars
            .filter(|name| has_int_annotation(function, name, self.text))
            .filter(|name| !self.links.poisoned[callee_idx].contains(*name))
            .filter(|name| self.name_values(callee_idx, name, usize::MAX).is_some_and(|values| values.is_empty()))
            .collect();
        if scalars.is_empty() {
            return values;
        }
        let bound = bound_parameters(function, self.text, args);
        let spread = args.iter().any(|arg| {
            matches!(arg, CallArgument::Positional { value } | CallArgument::Keyword { value, .. } if value.starts_with('*'))
        });
        for name in scalars {
            let value = match bound.iter().find(|(param, _)| param == name) {
                Some((_, value)) => self.int_argument(value, call_byte),
                None if spread => None,
                None => self.default_integer(function, name),
            };
            values.extend(value.map(|value| (name.clone(), value)));
        }
        values
    }

    fn int_argument(&self, value: &str, call_byte: usize) -> Option<String> {
        if let Some(dim) = value.strip_suffix(SHAPE_MARK).filter(|dim| dim_symbols(dim).eq([*dim])) {
            return Some(dim.to_string());
        }
        if let Some(dim) = value.strip_prefix(FREE_DIM).filter(|dim| !has_mark(dim)) {
            return Some(dim.to_string());
        }
        let word = value.strip_prefix("self.").unwrap_or(value);
        let is_name = word.starts_with(|c: char| c.is_alphabetic() || c == '_')
            && word.chars().all(|c| c.is_alphanumeric() || c == '_')
            && !has_mark(word)
            && !matches!(word, "None" | "True" | "False");
        if !is_name {
            return value.parse::<usize>().ok().map(|value| value.to_string());
        }
        let args = [CallArgument::Positional { value: value.to_string() }];
        let dim = self.with_free_argument_dims(vec![value.to_string()], &args, call_byte).pop()?;
        (!dim.contains(UNPROVEN_DIM)).then_some(dim)
    }
}

/// The parameters that a call of a scope leaves out, with their integer
/// defaults, when the body never binds them again.
fn left_out_defaults(callee_idx: usize, args: &[CallArgument], ctx: &ShapeCtx) -> Vec<(String, String)> {
    let spread = |value: &str| value.starts_with('*');
    let Some(function) = ctx.scope_function_nodes.get(callee_idx).copied().flatten() else {
        return Vec::new();
    };
    let Some(body) = function.child_by_field_name("body") else {
        return Vec::new();
    };
    if args.iter().any(|arg| matches!(arg, CallArgument::Positional { value } | CallArgument::Keyword { value, .. } if spread(value))) {
        return Vec::new();
    }
    let bound = bound_parameters(function, ctx.text, args);
    without_receiver(&ctx.scopes[callee_idx].all_params)
        .iter()
        .filter(|param| !bound.iter().any(|(name, _)| name == *param))
        .filter(|param| !ctx.links.poisoned[callee_idx].contains(param.as_str()))
        // The default first: it is cheap, and few parameters have one.
        .filter_map(|param| Some((param.clone(), ctx.default_integer(function, param)?)))
        .filter(|(param, _)| {
            let (mut values, mut rebound) = (Vec::new(), false);
            collect_name_values(body, param, ctx.text, &mut values, &mut rebound) && !rebound
        })
        .collect()
}

fn without_receiver(all_params: &[String]) -> &[String] {
    match all_params.first().map(String::as_str) {
        Some("self") | Some("cls") => &all_params[1..],
        _ => all_params,
    }
}

/// Call a user module of this file: run its `__call__` (or `forward`) on the
/// argument shapes. Annotations on the callee's parameters are checked against
/// the arguments, then the body is evaluated in the caller's dims.
///
/// A dim in the result that names a constructor parameter or attribute of the
/// callee (`dim`, `self.features`, see `callee_names`) is replaced by the value
/// the constructor call gave it. The result stays unknown when no such value
/// exists, or when the same name also appears in an argument shape (two
/// meanings of one name).
fn apply_submodule_call(
    module: &Submodule,
    display: &str,
    args: &[CallArgument],
    call_byte: usize,
    caller_scope: usize,
    range: tree_sitter::Range,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    let callee_idx = ctx.module_callee(module)?;
    apply_submodule_scope(module, callee_idx, display, args, call_byte, caller_scope, range, ctx)
}

/// `apply_submodule_call` for the method of the module with the scope
/// `callee_idx`. A method that returns a tuple gives no shape.
#[allow(clippy::too_many_arguments)]
fn apply_submodule_scope(
    module: &Submodule,
    callee_idx: usize,
    display: &str,
    args: &[CallArgument],
    call_byte: usize,
    caller_scope: usize,
    range: tree_sitter::Range,
    ctx: &mut ShapeCtx,
) -> Option<Vec<String>> {
    match submodule_scope_result(module, callee_idx, display, args, call_byte, caller_scope, range, ctx)? {
        Returned::One(shape) => Some(shape),
        Returned::Items(_) => None,
    }
}

/// What a call of a function of this file gives: one array, or the items of
/// the tuple of its one `return`.
enum Returned {
    One(Vec<String>),
    Items(Vec<Option<Vec<String>>>),
}

#[allow(clippy::too_many_arguments)]
fn submodule_scope_result(
    module: &Submodule,
    callee_idx: usize,
    display: &str,
    args: &[CallArgument],
    call_byte: usize,
    caller_scope: usize,
    range: tree_sitter::Range,
    ctx: &mut ShapeCtx,
) -> Option<Returned> {
    if args.iter().any(|arg| matches!(arg, CallArgument::Positional { value } if value.starts_with('*'))) {
        return None;
    }
    let seeded = seed_params_from_call(callee_idx, args, caller_scope, call_byte, ctx);

    // An annotated parameter that this call does not bind would leave the
    // callee's own dim names in the body.
    let (declared, tuples) = (&ctx.original_shapes[callee_idx], &ctx.scopes[callee_idx].tuple_params);
    let annotated = ctx.scopes[callee_idx].return_shape.is_some() || ctx.scopes[callee_idx].return_items.is_some();
    let mut lost: Vec<String> = Vec::new();
    for param in without_receiver(&ctx.scopes[callee_idx].all_params) {
        if let Some(items) = tuples.get(param) {
            let given = seeded.items.iter().any(|(name, given)| name == param && given.len() == items.len());
            if !given && !annotated {
                return None;
            }
            lost.extend(items.iter().flatten().flatten().cloned());
            continue;
        }
        let Some(annotation) = declared.get(param) else {
            continue;
        };
        match seeded.shapes.get(param) {
            Some(_) => {}
            None if annotation.iter().all(|dim| dim.parse::<usize>().is_ok()) => {}
            None => return None,
        }
    }
    let bound = seeded.annotated(ctx.scopes[callee_idx].all_params.iter(), declared, tuples);
    let result = bind_module_dims(&flat_annotations(declared, tuples), display, &bound);
    let binding = ctx.check(result, display, range)?;
    let expressions = bound.iter().filter_map(|(param, _)| declared.get(param)).flatten().filter(|dim| is_expression_dim(dim));
    lost.extend(expressions.cloned());

    let caller_names: HashSet<String> = seeded
        .shapes
        .values()
        .flatten()
        .chain(seeded.items.iter().flat_map(|(_, items)| items.iter().flatten().flatten()))
        .chain(seeded.tree_dims())
        .flat_map(|dim| dim.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.')))
        .map(|word| word.trim_start_matches(FREE_DIM).to_string())
        .collect();
    let annotation = match &ctx.scopes[callee_idx] {
        FunctionShapeScope { return_shape: Some(shape), .. } => Some(Returned::One(shape.clone())),
        FunctionShapeScope { return_items: Some(items), .. } => Some(Returned::Items(items.clone())),
        _ => None,
    };
    let mut trees = Vec::new();
    let (result, binding, in_caller_dims) = match annotation {
        Some(annotation) => {
            let mut binding = binding?;
            // A dim named like a constructor argument that holds a different
            // integer: the module rejects this argument at run time.
            let names = ctx.callee_names(module);
            let conflicts = |(name, dim): (&String, &String)| {
                matches!(names(name), Some(Some(given))
                    if given != *dim && given.parse::<usize>().is_ok() && dim.parse::<usize>().is_ok())
            };
            if binding.iter().any(conflicts) {
                return None;
            }
            let words = lost.iter().flat_map(|dim| dim_words(dim)).filter(|word| names(word).is_none());
            let words: Vec<String> = words.map(str::to_string).collect();
            lose_names(&mut binding, words.iter());
            let ints = ctx.int_arguments(callee_idx, args, call_byte);
            for (param, _) in declared.iter().filter(|(param, shape)| shape.is_empty() && names(param).is_none()) {
                let value = || ints.get(param).cloned().unwrap_or_else(|| UNKNOWN_DIM.to_string());
                binding.entry(param.clone()).or_insert_with(value);
            }
            (Some(annotation), binding, false)
        }
        // The body runs in the dims of the caller.
        None => {
            ctx.instances.push(module.clone());
            let ret = specialize_with_arguments(callee_idx, seeded, args, call_byte, true, ctx);
            ctx.instances.pop();
            let ret = ret?;
            trees = ret.trees;
            let result = ret.tuple.map(Returned::Items).or(ret.single.map(Returned::One));
            (result, HashMap::new(), true)
        }
    };

    let names = ctx.callee_names(module);
    // A name of an annotation of the callee that no argument binds, and that is
    // no field of the instance, is free. A body that runs in the dims of the
    // caller also holds the names of the arguments.
    let declared = &ctx.original_shapes[callee_idx];
    let annotation_names: HashSet<&str> =
        declared.values().flatten().chain(ctx.scopes[callee_idx].declared_dims()).flat_map(|dim| dim_words(dim)).collect();
    let of_callee = |word: &str| {
        annotation_names.contains(word)
            && !(in_caller_dims && caller_names.contains(word))
            && !word.starts_with("self.")
            && names(word).is_none()
    };
    let in_caller = |shape: &[String]| -> Option<Vec<String>> {
        callee_dims_in_caller(shape, &binding, &of_callee)
            .iter()
            .map(|dim| rebind_callee_dim(dim, &names, &caller_names))
            .collect()
    };
    let result = match result {
        Some(Returned::One(shape)) => in_caller(&shape).map(Returned::One),
        Some(Returned::Items(items)) => Some(Returned::Items(items.iter().map(|item| in_caller(item.as_ref()?)).collect())),
        None => None,
    };
    let trees = trees.into_iter().map(|(at, tree)| (at, map_leaves(tree, &mut |shape| in_caller(&shape)))).collect();
    drop(names);
    ctx.last_trees = Some((call_byte, trees));
    result
}

/// Bind the dim names of a module's annotated parameters to the argument
/// dims. Only a rank mismatch or two different integers is an error. A named
/// dim compared with an integer or with another name may be equal at run time,
/// so those never report. `Ok(None)` means the annotations cannot be bound
/// exactly: a dim is not an integer, a name, or an expression (`...`), or one
/// name is bound to two different dims. An expression (`d*2`) binds its own text
/// and none of its names. Only a return annotation needs the binding.
fn bind_module_dims(
    param_shapes: &HashMap<String, Vec<String>>,
    target_name: &str,
    args: &[(String, Vec<String>)],
) -> Result<Option<HashMap<String, String>>, String> {
    let mut binding: HashMap<String, String> = HashMap::new();
    let mut exact = true;
    for (param, arg) in args {
        let Some(declared) = param_shapes.get(param) else {
            continue;
        };
        let readable = |dim: &String| dim.chars().all(|c| c.is_alphanumeric() || "_*/+-%()".contains(c));
        if declared.iter().any(|dim| dim == "_" || is_variadic_dim(dim) || !readable(dim)) {
            exact = false;
            continue;
        }
        if arg.iter().any(|dim| is_variadic_dim(dim)) {
            exact = false;
            continue;
        }
        if declared.len() != arg.len() {
            return Err(format!(
                "call to {target_name}: argument '{param}' expected rank {}, got rank {}",
                declared.len(),
                arg.len()
            ));
        }
        for (i, (want, got)) in declared.iter().zip(arg).enumerate() {
            if want.parse::<usize>().is_ok() {
                if got.parse::<usize>().is_ok() && want != got {
                    return Err(format!(
                        "call to {target_name}: argument '{param}' dim {i} expected {want}, got {got}"
                    ));
                }
            } else if let Some(existing) = binding.get(want) {
                exact &= dims_canonically_equal(existing, got);
            } else {
                binding.insert(want.clone(), got.clone());
            }
        }
    }
    Ok(exact.then_some(binding))
}

/// Replace the names in `dim` that belong to the callee instance (see
/// `apply_submodule_call`). `caller_names` holds the names, and `self.<name>`
/// tokens, found in the argument shapes.
fn rebind_callee_dim(
    dim: &str,
    names: &dyn Fn(&str) -> Option<Option<String>>,
    caller_names: &HashSet<String>,
) -> Option<String> {
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(dim.len());
    let mut rest = dim;
    while let Some(c) = rest.chars().next() {
        if out.len() > MAX_DIM_TEXT {
            return Some(UNKNOWN_DIM.to_string());
        }
        if !is_word(c) {
            out.push(c);
            rest = &rest[c.len_utf8()..];
            continue;
        }
        let end = rest.find(|c: char| !is_word(c)).unwrap_or(rest.len());
        let word = &rest[..end];
        rest = &rest[end..];
        if word == "self"
            && let Some(after_dot) = rest.strip_prefix('.')
        {
            let end = after_dot.find(|c: char| !is_word(c)).unwrap_or(after_dot.len());
            let attr = &after_dot[..end];
            rest = &after_dot[end..];
            if caller_names.contains(&format!("self.{attr}")) {
                return None;
            }
            out.push_str(&names(attr)??);
        } else if let Some(after_dot) = rest.strip_prefix('.')
            && let end = after_dot.find(|c: char| !is_word(c)).unwrap_or(after_dot.len())
            && let word = format!("{}.{}", word.strip_prefix(FREE_DIM).unwrap_or(word), &after_dot[..end])
            && let Some(value) = names(&word)
        {
            if caller_names.contains(&word) {
                return None;
            }
            rest = &after_dot[end..];
            out.push_str(&value?);
        } else if let Some(value) = names(word.strip_prefix(FREE_DIM).unwrap_or(word)) {
            let value = value?;
            let name = word.strip_prefix(FREE_DIM).unwrap_or(word);
            if value.strip_prefix(FREE_DIM).unwrap_or(&value) != name && caller_names.contains(name) {
                return None;
            }
            out.push_str(&value);
        } else {
            out.push_str(word);
        }
    }
    let folded = fold_integers(&out).filter(|&size| size >= 0 && out != dim);
    Some(folded.map_or_else(|| bounded_dim(out), |size| size.to_string()))
}

/// `jax.lax.scan` body seeding (the flagship consumer of lazy call-site
/// parameter seeding): given the scan's `body` callable node, `init`'s
/// already-computed shape, and the `xs` node, seed `body`'s first param
/// with the carry shape and its second with `xs`'s shape minus its leading
/// (scan) axis, evaluate `body`'s return lazily, and return `ys` — the
/// body's second return element (`y`) with `xs`'s leading dim prepended
/// back on. Only a bare same-file function/closure `body` is modelled (a
/// qualified name or `self.<method>` isn't traced here); `None` for
/// anything not statically derivable (missing `xs` shape, body not found,
/// body's return isn't a 2-tuple, …).
#[allow(clippy::too_many_arguments)]
fn scan_body_ys_shape(
    body_node: Node,
    init_shape: Option<&[String]>,
    init_items: Option<TupleItems>,
    init_tree: Option<Tree>,
    init_is_tuple: bool,
    xs: Result<Node, Option<usize>>,
    scan_call_byte: usize,
    ctx: &mut ShapeCtx,
) -> Option<(Option<Vec<String>>, Option<Tree>)> {
    // The number of steps and the element: the leading dim of `xs` and the
    // rest of it, or the `length` of a scan over `None`.
    let step = |single: bool, ctx: &mut ShapeCtx| match xs {
        Ok(xs_node) => {
            let scope_idx = ctx.links.scope_index.lookup(scan_call_byte)?;
            if single && !is_single_array_argument(xs_node, scope_idx, ctx) {
                return None;
            }
            let xs_shape = shape_of_expression(xs_node, ctx)?;
            let (leading, rest) = xs_shape.split_first()?;
            Some((leading.clone(), Some(rest.to_vec())))
        }
        Err(length) => Some((length?.to_string(), None)),
    };
    if body_node.kind() == "lambda" {
        if init_tree.is_some() && !init_is_tuple {
            return None;
        }
        let scope_idx = ctx.links.scope_index.lookup(scan_call_byte)?;
        let (leading, rest) = step(true, ctx)?;
        let output = scan_lambda_output(
            body_node,
            init_shape.unwrap_or_default().to_vec(),
            init_is_tuple,
            rest,
            scope_idx,
            ctx,
        )?;
        return Some((Some(std::iter::once(leading).chain(output).collect()), None));
    }
    let body_name = body_node.utf8_text(ctx.text.as_bytes()).ok()?;
    if body_name.contains('.') || bound_in_expression(body_node, body_name, ctx.text) {
        return None;
    }
    // `scan(f, init, (a, b))`: the body gets one row of each item.
    let scope_idx = ctx.links.scope_index.lookup(scan_call_byte)?;
    let mut element_items = None;
    let mut element_tree = None;
    let (leading, rest) = match xs {
        Ok(node) if is_tuple_value(node, scope_idx, ctx) => {
            let items = plain_tuple_items(node, scope_idx, "", ctx)?;
            let mut leads = items.iter().flatten().filter_map(|shape| shape.first());
            let leading = leads.next()?.clone();
            if leads.any(|lead| !dims_canonically_equal(lead, &leading)) || is_variadic_dim(&leading) {
                return None;
            }
            element_items = Some(items.into_iter().map(|item| Some(item?.split_first()?.1.to_vec())).collect());
            (leading, None)
        }
        Ok(node) if let (None, Some(mut tree)) = value_of(node, ctx) => {
            let mut leading: Option<String> = None;
            for shape in tree.iter_mut().filter_map(|(_, shape)| shape.as_mut()) {
                let (lead, rest) = shape.split_first()?;
                if is_variadic_dim(lead) || leading.as_ref().is_some_and(|leading| !dims_canonically_equal(lead, leading)) {
                    return None;
                }
                leading = Some(lead.clone());
                *shape = rest.to_vec();
            }
            element_tree = Some(tree);
            (leading?, None)
        }
        _ => step(false, ctx)?,
    };

    let callee_idx = find_callee_scope(body_name, scan_call_byte, ctx.links, ctx.scopes)?;
    let all_params = ctx.scopes[callee_idx].all_params.clone();
    let mut seeded = Seeded::default();
    if let Some(carry_param) = all_params.first() {
        let annotated = ctx.scopes[callee_idx].tuple_params.get(carry_param).map(Vec::len);
        if let Some(items) = init_items {
            seeded.items.push((carry_param.clone(), items));
        } else if let Some(len) = annotated.filter(|_| init_is_tuple) {
            seeded.items.push((carry_param.clone(), vec![init_shape.map(<[String]>::to_vec); len]));
        } else if let Some(init_shape) = init_shape {
            seeded.shapes.insert(carry_param.clone(), init_shape.to_vec());
            if init_is_tuple {
                seeded.carries.push((carry_param.clone(), 0));
            }
        }
    }
    seeded.trees.extend(all_params.first().cloned().zip(init_tree));
    seeded.trees.extend(all_params.get(1).cloned().zip(element_tree));
    if let Some(elem_param) = all_params.get(1)
        && let Some(rest) = rest
    {
        seeded.shapes.insert(elem_param.clone(), rest);
    }

    if let (Some(elem_param), Some(items)) = (all_params.get(1), element_items) {
        seeded.items.push((elem_param.clone(), items));
    }

    let dims = CalleeDims::new(callee_idx, &seeded, &HashMap::new(), ctx)?;
    let result = specialize_callee_call(callee_idx, seeded, Vec::new(), scan_call_byte, false, ctx)?;
    let mut elems = result.tuple?;
    if elems.len() != 2 {
        return None;
    }
    let stacked = |shape: Vec<String>| Some(std::iter::once(leading.clone()).chain(dims.apply(&shape)).collect());
    let tree = result.trees.into_iter().find(|(at, _)| *at == Some(1));
    Some((elems.remove(1).and_then(stacked), tree.map(|(_, tree)| map_leaves(tree, &mut { stacked }))))
}

/// Bind a callee's declared parameter shapes to the caller's argument shapes
/// and substitute into its return shape. Shared by `shape_of_call`
/// (same-file helpers, callee found via `find_callee_scope`) and
/// `apply_imported_user_function` (cross-file helpers, callee found by
/// resolving the import and extracting its jaxtyping annotations on disk).
///
/// Returns `None` if the callee has no jaxtyping annotations at all (let the
/// caller fall through to the known-function branch); `Some(Ok(None))` if
/// annotations exist but an argument's shape couldn't be resolved (v1
/// intentionally bails on the whole call rather than partially validating);
/// `Some(Ok(Some(shape)))` / `Some(Err(msg))` otherwise.
///
/// Each argument binds a parameter by the rules of Python, over the full
/// parameter list (`bound`). Fresh output dims (not in the binding) pass
/// through unchanged. Imported helpers pass no `function` and use their
/// annotations only.
fn bind_user_function_args(
    callee: &FunctionShapeScope,
    declared: &HashMap<String, Vec<String>>,
    target: &str,
    bound: &[(String, &str)],
    caller_shapes: &dyn ShapeLookup,
    ints: &HashMap<String, String>,
    function: Option<TracedFunction>,
) -> Option<Result<Option<Vec<String>>, String>> {
    // If the callee has no jaxtyping annotations at all, fall through to
    // the known-function branch.
    if declared.is_empty() && callee.declared_dims().next().is_none() && callee.return_shape.is_none() {
        return None;
    }
    let binding = match bind_call(callee, declared, target, bound, caller_shapes, ints) {
        Ok(Some(binding)) => binding,
        other => return Some(other.map(|_| None)),
    };
    if let Some(shape) = &callee.return_shape {
        Some(Ok(Some(callee_dims_in_caller(shape, &binding, &|_| true))))
    } else if let Some(function) = function {
        Some(trace_user_function_return(callee, &binding, function))
    } else {
        Some(Ok(None))
    }
}

/// The dims that a call gives the names of the annotations of `callee`.
/// `Ok(None)` skips the call: an array parameter gets no shape. For a tuple
/// parameter, and when the callee returns a tuple, only the names of that
/// parameter are unknown then.
fn bind_call(
    callee: &FunctionShapeScope,
    declared: &HashMap<String, Vec<String>>,
    target: &str,
    bound: &[(String, &str)],
    caller_shapes: &dyn ShapeLookup,
    ints: &HashMap<String, String>,
) -> Result<Option<HashMap<String, String>>, String> {
    let mut seeded = Seeded::default();
    let mut lost: Vec<&String> = Vec::new();
    for (param, value) in bound {
        if let Some(items) = callee.tuple_params.get(param) {
            seeded.items.extend(caller_shapes.tuple(value).map(|given| (param.clone(), given)));
            lost.extend(items.iter().flatten().flatten());
            continue;
        }
        let Some(annotation) = declared.get(param) else {
            continue;
        };
        match caller_shapes.shape(value) {
            Some(shape) => drop(seeded.shapes.insert(param.clone(), shape.clone())),
            None if annotation.is_empty() => {}
            None if callee.return_items.is_some() => lost.extend(annotation),
            None => return Ok(None),
        }
    }
    let annotated = seeded.annotated(bound.iter().map(|(param, _)| param), declared, &callee.tuple_params);
    let annotated: Vec<(&str, Vec<String>)> =
        annotated.iter().map(|(param, shape)| (param.as_str(), shape.clone())).collect();
    let flat = flat_annotations(declared, &callee.tuple_params);
    let mut binding = build_dim_binding(&flat, target, &annotated, ints)?;
    lose_names(&mut binding, lost.into_iter());
    Ok(Some(binding))
}

/// Cross-file counterpart of the same-file path in `shape_of_call`: resolve
/// `target` through the import map to a function in another file, extract its
/// jaxtyping parameter + return shape annotations, and apply the same
/// bind-and-substitute logic. `None` means "not an imported function we can
/// resolve, or it has no jaxtyping annotations" — the caller falls through to
/// the known-function branch, same contract as `bind_user_function_args`.
#[allow(clippy::too_many_arguments)]
fn apply_imported_user_function(
    target: &str,
    args: &[CallArgument],
    caller_shapes: &dyn ShapeLookup,
    import_map: &HashMap<String, ImportPath>,
    search_roots: &[PathBuf],
    read_file: &dyn Fn(&PathBuf) -> Option<String>,
    max_depth: usize,
    cache: Option<&ResolutionCache>,
    int_argument: &dyn Fn(&str) -> Option<String>,
) -> Option<Result<Option<Vec<String>>, String>> {
    let callee = match resolve_imported_function_shape(
        target, import_map, search_roots, read_file, max_depth, cache,
    ) {
        Ok(Some(scope)) => scope,
        Ok(None) => return None,
        Err(message) => return Some(Err(message)),
    };
    if callee.shapes.is_empty() && callee.tuple_params.is_empty() && callee.return_shape.is_none() {
        return None;
    }
    let signature = match resolve_imported_function_signature(
        target, import_map, search_roots, read_file, max_depth, cache,
    ) {
        Ok(Some(signature)) => signature,
        Ok(None) => return Some(Ok(None)),
        Err(message) => return Some(Err(message)),
    };
    let Some(bindings) = bind_call_arguments(&signature, args) else {
        return Some(Ok(None));
    };
    let bound: Vec<(String, &str)> = signature
        .params
        .iter()
        .filter_map(|param| Some((param.clone(), bindings.get(param)?.as_str())))
        .collect();
    let sizes = bound.iter().filter(|(param, _)| callee.size_params.contains(param));
    let ints = sizes.filter_map(|(param, value)| Some((param.clone(), int_argument(value)?))).collect();
    bind_user_function_args(&callee, &callee.shapes, target, &bound, caller_shapes, &ints, None)
}

fn apply_matmul_shape(
    left: &[String],
    right: &[String],
    left_name: &str,
    right_name: &str,
) -> Result<Option<Vec<String>>, String> {
    if left.is_empty() || right.is_empty() {
        return Ok(None);
    }
    // A vector operand is a row on the left and a column on the right. The
    // result drops the added axis.
    let (left_vector, right_vector) = (left.len() == 1, right.len() == 1);
    if left_vector || right_vector {
        if (left_vector && is_variadic_dim(&left[0])) || (right_vector && is_variadic_dim(&right[0])) {
            return Ok(None);
        }
        let mut row = left.to_vec();
        if left_vector {
            row.insert(0, "1".to_string());
        }
        let mut column = right.to_vec();
        if right_vector {
            column.push("1".to_string());
        }
        let Some(mut output) = apply_matmul_shape(&row, &column, left_name, right_name)? else {
            return Ok(None);
        };
        if right_vector {
            output.pop();
        }
        if left_vector {
            output.remove(output.len() - if right_vector { 1 } else { 2 });
        }
        return Ok(Some(output));
    }

    // Batch dims broadcast numpy-style: align right, missing or literal-1
    // dims broadcast, anything else must match exactly (symbolic equality).
    let left_batch = &left[..left.len() - 2];
    let right_batch = &right[..right.len() - 2];
    let batch_rank = left_batch.len().max(right_batch.len());
    let mut batch = Vec::with_capacity(batch_rank);
    let mut conflicts = Conflicts::default();
    for k in (1..=batch_rank).rev() {
        let l = left_batch.len().checked_sub(k).map(|i| &left_batch[i]);
        let r = right_batch.len().checked_sub(k).map(|i| &right_batch[i]);
        match (l, r) {
            (Some(l), Some(r)) if l == "1" => batch.push(r.clone()),
            (Some(l), Some(r)) if r == "1" => batch.push(l.clone()),
            (Some(l), Some(r)) if !dims_conflict(l, r) => batch.push(unified_dim(l, r)),
            (Some(_), Some(_))
                if left_batch.iter().chain(right_batch).any(|dim| is_variadic_dim(dim)) =>
            {
                return Ok(None);
            }
            (Some(l), Some(r)) => {
                let message = format!(
                    "matmul batch dimension mismatch: {} has {}, {} has {} (align from the right)",
                    left_name, l, right_name, r
                );
                conflicts.add(l, r, message)?;
            }
            (Some(d), None) | (None, Some(d)) => batch.push(d.clone()),
            (None, None) => unreachable!(),
        }
    }

    // Last dim of LHS must equal second-to-last dim of RHS.
    // Invariant: left.len() >= 2 and right.len() >= 2 (guard above).
    let lhs_last = left
        .last()
        .expect("invariant: left.len() >= 2 checked above");
    let rhs_second_last = &right[right.len() - 2];

    if dims_conflict(lhs_last, rhs_second_last) {
        let message = format!(
            "matmul dimension mismatch: {} last dim {} != {} second-to-last dim {}",
            left_name, lhs_last, right_name, rhs_second_last
        );
        conflicts.add(lhs_last, rhs_second_last, message)?;
    }
    conflicts.finish()?;

    let mut output = batch;
    output.push(left[left.len() - 2].clone());
    output.push(
        right
            .last()
            .expect("invariant: right.len() >= 2 checked above")
            .clone(),
    );
    Ok(Some(output))
}

fn apply_elementwise_shape(
    left: &[String],
    right: &[String],
    op: BinaryOp,
) -> Result<Option<Vec<String>>, String> {
    // A resolved rank-0 ("scalar") shape — e.g. a plain `decay: float`
    // function parameter (seeded as `[]` by `extract_jaxtyping_shapes`), or
    // an int unpacked from `x.shape` — broadcasts against anything, same as
    // a literal scalar (numpy semantics: a 0-d array is a scalar).
    if left.is_empty() && right.is_empty() {
        return Ok(Some(Vec::new()));
    }
    if left.is_empty() {
        return Ok(Some(right.to_vec()));
    }
    if right.is_empty() {
        return Ok(Some(left.to_vec()));
    }

    let op_symbol = match op {
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
        BinaryOp::Elementwise(symbol) => symbol,
        BinaryOp::MatMul => unreachable!(),
    };

    let rank = left.len().max(right.len());
    let mut result = Vec::with_capacity(rank);
    let mut conflicts = Conflicts::default();
    for i in 0..rank {
        // right-align: None = leading pad of the shorter operand
        let a = (i + left.len()).checked_sub(rank).map(|j| &left[j]);
        let b = (i + right.len()).checked_sub(rank).map(|j| &right[j]);
        let dim = match (a, b) {
            (Some(a), None) => a.clone(),
            (None, Some(b)) => b.clone(),
            (Some(a), Some(b)) => {
                if b == "1" {
                    a.clone()
                } else if a == "1" {
                    b.clone()
                } else if !dims_conflict(a, b) {
                    unified_dim(a, b)
                } else if left[left.len() + i - rank..]
                    .iter()
                    .chain(&right[right.len() + i - rank..])
                    .any(|dim| is_variadic_dim(dim))
                {
                    // A variadic dim on the right of this pair moves the axes.
                    return Ok(None);
                } else {
                    // Two different names can be equal at run time: such a
                    // conflict gives an `Approximation` and no shape.
                    let message = format!(
                        "elementwise {} incompatible shapes, got [{}] and [{}]",
                        op_symbol,
                        left.join(", "),
                        right.join(", ")
                    );
                    conflicts.add(a, b, message)?;
                    a.clone()
                }
            }
            (None, None) => unreachable!("i < max(left.len(), right.len())"),
        };
        result.push(dim);
    }

    conflicts.finish()?;
    Ok(Some(result))
}

/// Check if a resolved call target is a shape-preserving function
/// (elementwise math or activation) that isn't in the `KnownFunction` enum.
///
/// These functions always return the input array's shape unchanged,
/// so we can handle them with a simple "return first arg's shape" rule
/// without adding each one to the enum.
fn is_shape_preserving_call(resolved: &ResolvedTarget) -> bool {
    let Some((name, module)) = resolved.parts.split_last() else {
        return false;
    };
    let name: &str = name;

    // jax.nn activations
    if module == ["jax", "nn"] {
        // `one_hot` is intentionally excluded — it appends a `num_classes`
        // dim rather than preserving shape; see `KnownFunction::OneHot`.
        return matches!(name,
            "relu" | "sigmoid" | "softplus" | "silu" | "swish" | "gelu"
            | "elu" | "leaky_relu" | "selu" | "hard_sigmoid" | "hard_silu"
            | "hard_tanh" | "hard_swish" | "mish" | "celu" | "log_sigmoid"
            | "log_softmax" | "softmax" | "standardize" | "tanh"
        );
    }

    // flax.linen activations (same set as jax.nn — flax re-exports them)
    if module == ["flax", "linen"] {
        return matches!(
            name,
            "relu" | "sigmoid" | "softplus" | "silu" | "swish" | "gelu"
                | "elu" | "leaky_relu" | "selu" | "celu" | "log_sigmoid"
                | "log_softmax" | "softmax" | "tanh" | "standardize"
        );
    }

    // jax.numpy / numpy elementwise math
    if module == ["jax", "numpy"] || module == ["numpy"] {
        return matches!(name,
            "exp" | "exp2" | "expm1" | "log" | "log2" | "log10" | "log1p"
            | "sqrt" | "cbrt" | "square" | "abs" | "fabs" | "sign" | "conj"
            | "real" | "imag" | "angle" | "clip" | "ceil" | "floor" | "trunc"
            | "rint" | "round" | "around" | "fix" | "positive" | "negative"
            | "absolute" | "reciprocal"
            | "sin" | "cos" | "tan" | "arcsin" | "arccos" | "arctan"
            | "sinh" | "cosh" | "tanh" | "arcsinh" | "arccosh" | "arctanh"
            | "deg2rad" | "rad2deg" | "degrees" | "radians" | "logical_not"
            | "isnan" | "isfinite" | "isinf" | "isneginf" | "isposinf" | "signbit"
            | "nan_to_num"
        ) || is_binary_elementwise_call(resolved);
    }

    // torch elementwise math + activations
    if module == ["torch"] {
        return matches!(name,
            "exp" | "log" | "sqrt" | "abs" | "sign" | "clip" | "ceil" | "floor"
            | "sin" | "cos" | "tan" | "arcsin" | "arccos" | "arctan"
            | "sinh" | "cosh" | "tanh" | "sigmoid" | "relu" | "gelu"
            | "silu" | "mish" | "softplus" | "softsign" | "prelu"
            | "add" | "sub" | "mul" | "div" | "pow" | "neg"
            | "isnan" | "isfinite" | "isinf"
        ) || is_binary_elementwise_call(resolved);
    }

    false
}

/// The two-operand members of `is_shape_preserving_call`: numpy, jax and torch
/// broadcast both operands, so the result is not the first operand's shape.
/// `torch.max` and `torch.min` have their own rule in `KnownFunction`.
fn is_binary_elementwise_call(resolved: &ResolvedTarget) -> bool {
    let Some((name, module)) = resolved.parts.split_last() else {
        return false;
    };
    if module == ["jax", "numpy"] || module == ["numpy"] {
        return matches!(name.as_str(),
            "add" | "subtract" | "multiply" | "divide" | "true_divide"
            | "floor_divide" | "power" | "float_power" | "remainder" | "mod"
            | "fmod" | "maximum" | "minimum" | "fmax" | "fmin" | "copysign"
            | "heaviside" | "logical_and" | "logical_or" | "logical_xor"
            | "equal" | "not_equal" | "less" | "less_equal" | "greater"
            | "greater_equal" | "nextafter" | "arctan2" | "hypot" | "logaddexp"
        );
    }
    module == ["torch"]
        && matches!(name.as_str(),
            "add" | "sub" | "mul" | "div" | "pow" | "maximum" | "minimum" | "fmax"
            | "fmin" | "fmod" | "remainder" | "atan2" | "floor_divide"
            | "true_divide" | "multiply" | "subtract" | "divide" | "eq" | "ne"
            | "lt" | "le" | "gt" | "ge" | "logical_and" | "logical_or"
            | "logical_xor" | "hypot" | "logaddexp" | "copysign"
        )
}

#[cfg(test)]
mod shape_of_expression_tests {
    use super::*;
    use crate::python_ast::extract_jaxtyping_shapes;
    use tree_sitter::Parser;

    fn parse(code: &str) -> tree_sitter::Tree {
        let mut parser = Parser::new();
        let language = tree_sitter_python::LANGUAGE;
        parser.set_language(&language.into()).unwrap();
        parser.parse(code, None).unwrap()
    }

    fn analyze(code: &str) -> LayerShapeAnalysis {
        let tree = parse(code);
        analyze_layer_shapes(tree.root_node(), code, &[], |_| None, 5, None).unwrap()
    }

    fn shape(dims: &[&str]) -> Vec<String> {
        dims.iter().map(|dim| dim.to_string()).collect()
    }

    fn analyze_simple(code: &str) -> LayerShapeAnalysis {
        let tree = parse(code);
        let imports = ImportScopes::new(tree.root_node(), code).unwrap();
        let mut scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();
        let pass = PassInput {
            node: tree.root_node(),
            text: code,
            imports: &imports,
            layer_records: &[],
            self_attr_layers: &HashMap::new(),
            aliases: &HashMap::new(),
            self_attr_writes: &[],
            hierarchy: &ClassHierarchy::default(),
            search_roots: &[],
            read_file: &|_| None,
            max_depth: 5,
            cache: None,
        };
        let ((applications, errors, _), ()) = with_propagation(&pass, &mut scopes, |ctx| {
            for (lhs, rhs_node, _) in collect_assignment_items(tree.root_node(), code)? {
                let Lhs::Single(lhs_name) = lhs else {
                    continue;
                };
                let Some(scope_idx) = ctx.links.scope_index.lookup(rhs_node.start_byte()) else {
                    continue;
                };
                if let Some(shape) = shape_of_expression(rhs_node, ctx) {
                    ctx.scopes[scope_idx].shapes.insert(lhs_name, shape);
                }
            }
            Ok(())
        })
        .unwrap();
        LayerShapeAnalysis {
            scopes,
            layers: HashMap::new(),
            applications,
            errors,
            assignment_shapes: Vec::new(),
        }
    }

    fn find_shape<'a>(analysis: &'a LayerShapeAnalysis, var: &str) -> Option<&'a Vec<String>> {
        analysis.scopes.iter().find_map(|s| s.shapes.get(var))
    }

    /// noxton `nn/transformer.py`: a name of a callee annotation that no
    /// argument binds is no name of the caller.
    #[test]
    fn test_an_unbound_callee_name_is_free_in_the_caller() {
        let code = r#"
import equinox as eqx
from jaxtyping import Float, Array

def blk(x: Float[Array, "n d"]) -> Float[Array, "n e"]:
    return x

def blk2(x: Float[Array, "seq_len d"], flag) -> Float[Array, "seq_len d"]:
    return x

def f(tgt: Float[Array, "tgt_len d"], u: Float[Array, "e d"], v: Float[Array, "tgt_len k"]):
    a = v + blk(tgt)
    b = tgt + blk2(g(tgt), 1)
    c = tgt + blk2(tgt, 1)
    h = u + blk2(g(tgt), 1)

class Inner(eqx.Module):
    def __call__(self, x: Float[Array, "n d"]) -> Float[Array, "n e"]:
        return x

class L(eqx.Module):
    inner: Inner

    def __init__(self):
        self.inner = Inner()

    def _sa_block(self, x: Float[Array, "seq_len d"], mask, key=None) -> Float[Array, "seq_len d"]:
        return x

    def __call__(self, tgt: Float[Array, "tgt_len d"], m, w: Float[Array, "tgt_len k"]):
        y = tgt + self._sa_block(g(tgt), m)
        z = tgt + self._sa_block(tgt, m)
        s = w + self.inner(tgt)
"#;
        let analysis = analyze(code);
        assert!(analysis.errors.is_empty(), "{:?}", analysis.errors);
        for (name, dims) in [
            ("a", ["tgt_len", "k"]),
            ("b", ["tgt_len", "d"]),
            ("c", ["tgt_len", "d"]),
            ("h", ["e", "d"]),
            ("y", ["tgt_len", "d"]),
            ("z", ["tgt_len", "d"]),
            ("s", ["tgt_len", "k"]),
        ] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&dims)), "{name}");
        }
    }

    /// `equinox.filter_vmap` maps like `jax.vmap`, but takes its options by
    /// keyword only. An option that the rule does not model gives unknown.
    #[test]
    fn test_filter_vmap_options_are_the_options_of_vmap() {
        let cases: &[(&str, Option<&[&str]>)] = &[
            ("jax.vmap(f)(x)", Some(&["t", "d", "2"])),
            ("eqx.filter_vmap(f)(x)", Some(&["t", "d", "2"])),
            ("eqx.filter_vmap(f, in_axes=1)(x)", Some(&["d", "t", "2"])),
            ("eqx.filter_vmap(f, out_axes=1)(x)", Some(&["d", "t", "2"])),
            ("eqx.filter_vmap(f, axis_name=\"i\")(x)", Some(&["t", "d", "2"])),
            ("jax.vmap(f, 1)(x)", Some(&["d", "t", "2"])),
            ("jax.vmap(f, 0, 1)(x)", Some(&["d", "t", "2"])),
            ("jax.vmap(f, spmd_axis_name=\"i\")(x)", Some(&["t", "d", "2"])),
            ("eqx.filter_vmap(f, 1)(x)", None),
            ("eqx.filter_vmap(f, axis_size=3)(x)", None),
            ("eqx.filter_vmap(f, spmd_axis_name=\"i\")(x)", None),
            ("jax.vmap(f, axis_size=3)(x)", None),
            ("jax.vmap(f, 1, in_axes=1)(x)", None),
            ("eqx.filter_vmap(f, foo=3)(x)", None),
            ("jax.vmap(f, *a)(x)", None),
        ];
        for (call, want) in cases {
            for code in [
                format!("import jax\nimport equinox as eqx\ndef f(x: Float[Array, \"d\"]) -> Float[Array, \"d 2\"]:\n    return x\ndef g(x: Float[Array, \"t d\"]):\n    y = {call}\n"),
                format!("import jax\nimport equinox as eqx\ndef f(x: Float[Array, \"d\"]) -> Float[Array, \"d 2\"]:\n    return x\ndef g(x: Float[Array, \"t d\"]):\n    vf = {}\n    y = vf(x)\n", call.trim_end_matches("(x)")),
            ] {
                let analysis = analyze(&code);
                assert_eq!(find_shape(&analysis, "y"), want.map(shape).as_ref(), "{code}");
            }
        }
    }

    /// noxton `nn/xlstm.py`: a chunk of `split` may equal any name, and the
    /// broadcast keeps the name. `(n+1)` is `n+1`.
    #[test]
    fn test_a_split_chunk_and_a_bracketed_dim_are_no_conflict() {
        let code = r#"
import jax
import jax.numpy as jnp

def f(raw: Float[Array, "hidden_dim_x4"], m: Float[Array, "hidden_dim"], p: Float[Array, "(n+1) d"], q: Float[Array, "n+1 d"]):
    iraw, fraw, zraw, oraw = jnp.split(raw, 4)
    logfplusm = m + jax.nn.log_sigmoid(fraw)
    s = p + q
"#;
        let analysis = analyze(code);
        assert!(analysis.errors.is_empty(), "{:?}", analysis.errors);
        assert_eq!(find_shape(&analysis, "logfplusm"), Some(&shape(&["hidden_dim"])));
        assert_eq!(find_shape(&analysis, "s"), Some(&shape(&["(n+1)", "d"])));
    }

    /// noxton `functions/attention.py`: a size argument that is a name gives
    /// `[n]` only for a proven integer, and the dims of the tuple or list that
    /// is its one binding.
    #[test]
    fn test_a_size_name_gives_its_integer_or_its_tuple() {
        let three: &[&str] = &["1", "h", "e"];
        let cases: &[(&str, Option<&[&str]>)] = &[
            ("jnp.zeros(s)", Some(three)),
            ("jnp.ones(s)", Some(three)),
            ("jnp.empty(s)", Some(three)),
            ("jnp.full(s, 0.0)", Some(three)),
            ("jnp.zeros(shape=s)", Some(three)),
            ("torch.zeros(s)", Some(three)),
            ("torch.randn(s)", Some(three)),
            ("torch.zeros(size=s)", Some(three)),
            ("x.new_zeros(s)", Some(three)),
            ("x.reshape(s)", Some(three)),
            ("x.view(s)", Some(three)),
            ("jnp.reshape(x, s)", Some(three)),
            ("jnp.broadcast_to(x, s)", Some(three)),
            ("jnp.zeros(lst)", Some(&["2", "3"])),
            ("jnp.zeros(n)", Some(&["n"])),
            ("torch.zeros(n)", Some(&["n"])),
            ("jnp.zeros(m)", Some(&["4"])),
            ("jnp.zeros(t)", None),
            ("jnp.zeros(u)", None),
            ("jnp.zeros(w)", None),
            ("jnp.zeros(e)", None),
            ("jnp.zeros(x)", None),
            ("x.reshape(t)", None),
            ("torch.zeros(t)", None),
        ];
        for (call, want) in cases {
            let code = format!(
                "import jax.numpy as jnp\nimport torch\ndef f(x: Float[Array, \"a b\"], h: int, e, n: int, c):\n    s = (1, h, e)\n    lst = [2, 3]\n    m = 4\n    t = load()\n    u = (1, 2) if c else (3,)\n    if c:\n        w = (1, 2)\n    else:\n        w = (3,)\n    y = {call}\n"
            );
            let analysis = analyze(&code);
            assert_eq!(find_shape(&analysis, "y"), want.map(shape).as_ref(), "{call}");
        }
        let code = "import jax.numpy as jnp\ndef f(k: Float[Array, \"s h d\"], num_heads: int, head_dim):\n    zero_attn_shape = (1, num_heads, head_dim)\n    k_zeros = jnp.zeros(zero_attn_shape)\n    k = jnp.concatenate([k, k_zeros], axis=0)\n";
        let analysis = analyze(code);
        assert!(analysis.errors.is_empty(), "{:?}", analysis.errors);
        assert_eq!(find_shape(&analysis, "k"), Some(&shape(&["s+1", "h", "d"])));
    }

    /// A call binds the parameters of a function of the file by the rules of
    /// Python: `*args` takes no named parameter, a parameter after it takes a
    /// keyword only, one before `/` a position only, and a splat in the call
    /// binds nothing after it.
    #[test]
    fn test_a_call_binds_parameters_like_python() {
        let code = r#"
import jax
from jaxtyping import Float, Array

def star(first, *rest, b=None):
    return rest

def after_star(*xs, b=None):
    return b

def two(a, b):
    return b

def slash(a, /, **kw):
    return a

def scalar_first(n: int, x: Float[Array, "q"]) -> Float[Array, "q"]:
    return x

def mapped(scale, x: Float[Array, "e"]) -> Float[Array, "e 2"]:
    return x

def f(x: Float[Array, "a"], y: Float[Array, "b c"], xs, s: Float[Array, "t"], ys: Float[Array, "t e"]):
    k = y.shape[0]
    r1 = star(x, y)
    r2 = after_star(x, y)
    r3 = two(*xs, y)
    r4 = slash(x, a=y)
    r5 = scalar_first(k, x)
    r6 = jax.vmap(mapped)(s, ys)
"#;
        let analysis = analyze(code);
        assert!(analysis.errors.is_empty(), "{:?}", analysis.errors);
        for name in ["r1", "r2", "r3"] {
            assert_eq!(find_shape(&analysis, name), None, "{name}");
        }
        assert_eq!(find_shape(&analysis, "r4"), Some(&shape(&["a"])));
        assert_eq!(find_shape(&analysis, "r5"), Some(&shape(&["a"])));
        assert_eq!(find_shape(&analysis, "r6"), Some(&shape(&["t", "e", "2"])));
    }

    /// An error in the `return` of a callee that a call specializes is one
    /// error, not one of the call and one of the statement.
    #[test]
    fn test_an_error_in_a_callee_return_is_reported_once() {
        let code = r#"
import jax.numpy as jnp
from jaxtyping import Float, Array

def g(x: Float[Array, "n 4"], y):
    return x + jnp.zeros((3, 5))

def g3(x, y):
    return x + y

def h(a: Float[Array, "k 4"], b: Float[Array, "k 2"]):
    r = g(a, 1)
    r3 = g3(a, b)
"#;
        let analysis = analyze(code);
        let rows: Vec<usize> = analysis.errors.iter().map(|e| e.range.start_point.row).collect();
        assert_eq!(rows, [5, 8], "{:?}", analysis.errors);
    }

    /// A layer call that gives a tuple binds no shape to one name: torch
    /// `LSTM`, `GRU`, `RNN`, `MultiheadAttention`, and an `LSTMCell`. Equinox
    /// `MultiheadAttention` and `GRUCell` give one array. `[0]` and `[1]`
    /// pick an element.
    #[test]
    fn test_a_tuple_of_a_layer_is_no_array() {
        let code = r#"import torch
import torch.nn as nn
import equinox as eqx
from jaxtyping import Float, Array


class T(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(8, 16, batch_first=True)
        self.gru = nn.GRU(8, 16)
        self.rnn = nn.RNN(8, 16)
        self.attn = nn.MultiheadAttention(8, 2)
        self.cell = nn.LSTMCell(8, 16)
        self.gcell = nn.GRUCell(8, 16)

    def forward(self, x: Float[Array, "b t 8"], q: Float[Array, "l b 8"], c: Float[Array, "b 8"]):
        o1 = self.lstm(x)
        o2, _ = self.lstm(x)
        o3 = self.lstm(x)[0]
        o4 = self.gru(x)
        o5 = self.rnn(x)
        o6 = self.attn(q, q, q)
        o7, w7 = self.attn(q, q, q)
        o8 = self.attn(q, q, q)[0]
        o9 = self.cell(c)
        o10 = self.gcell(c)
        o11 = self.gru(x)[1]


class E(eqx.Module):
    def __init__(self, key):
        self.mha = eqx.nn.MultiheadAttention(2, 8, key=key)
        self.cell = eqx.nn.LSTMCell(8, 16, key=key)
        self.gcell = eqx.nn.GRUCell(8, 16, key=key)

    def __call__(self, q: Float[Array, "l 8"], h: Float[Array, "8"], s: Float[Array, "16"]):
        e1 = self.mha(q, q, q)
        e2 = self.cell(h, (s, s))
        e3, e4 = self.cell(h, (s, s))
        e5 = self.gcell(h, s)
"#;
        let analysis = analyze(code);
        assert!(analysis.errors.is_empty(), "{:?}", analysis.errors);
        for name in ["o1", "o4", "o5", "o6", "o9", "e2"] {
            assert_eq!(find_shape(&analysis, name), None, "{name}");
        }
        for (name, dims) in [
            ("o2", &["b", "t", "16"][..]),
            ("o3", &["b", "t", "16"]),
            ("o7", &["l", "b", "8"]),
            ("o8", &["l", "b", "8"]),
            ("o10", &["b", "16"]),
            ("o11", &["1", "t", "16"]),
            ("e1", &["l", "8"]),
            ("e3", &["16"]),
            ("e5", &["16"]),
        ] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(dims)), "{name}");
        }
    }

    /// A conflict that rests only on two different names is an
    /// `Approximation` with no shape: the names can be equal at run time. An
    /// integer on a side keeps a `Mismatch`.
    #[test]
    fn test_a_conflict_of_two_names_is_an_approximation() {
        use ShapeErrorKind::{Approximation, Mismatch};
        let cases = [
            ("x + z", Approximation),
            ("x @ z.T @ w", Approximation),
            ("jnp.concatenate([x, z], axis=1)", Approximation),
            ("jnp.stack([x, z])", Approximation),
            ("jnp.einsum(\"ij,ij->i\", x, z)", Approximation),
            ("same(x, z)", Approximation),
            ("jax.vmap(row)(x, z)", Approximation),
            ("x + four", Approximation),
            ("three + four", Mismatch),
            ("y + z", Approximation),
            ("jnp.concatenate([x, four], axis=1)", Approximation),
        ];
        for (expression, kind) in cases {
            let code = format!(
                "import jax\nimport jax.numpy as jnp\ndef same(a: Float[Array, \"p d\"], b: Float[Array, \"p d\"]) -> Float[Array, \"p d\"]:\n    return a\ndef row(a: Float[Array, \"d\"], b: Float[Array, \"d\"]) -> Float[Array, \"d\"]:\n    return a\ndef f(x: Float[Array, \"n d\"], z: Float[Array, \"m d\"], w: Float[Array, \"n d\"], y: Float[Array, \"m 3\"], four: Float[Array, \"4 d\"], three: Float[Array, \"3 d\"]):\n    r = {expression}\n"
            );
            let analysis = analyze(&code);
            let kinds: Vec<ShapeErrorKind> = analysis.errors.iter().map(|e| e.kind).collect();
            assert_eq!(kinds, [kind], "{expression}: {:?}", analysis.errors);
            assert!(analysis.errors.iter().all(|e| !e.message.contains(NAMES_ONLY)), "{expression}");
            assert_eq!(find_shape(&analysis, "r"), None, "{expression}");
        }
    }

    #[test]
    fn test_a_substitution_stops_at_the_dim_limit() {
        let long = "m".repeat(200);
        let binding = HashMap::from([("n".to_string(), long.clone())]);
        assert_eq!(substitute_dim("n+1", &binding), format!("{long}+1"));
        assert_eq!(substitute_dim("n*n*n*n", &binding), UNKNOWN_DIM);
        let names = |word: &str| (word == "n").then(|| Some(long.clone()));
        assert_eq!(rebind_callee_dim("n", &names, &HashSet::new()).as_deref(), Some(long.as_str()));
        assert_eq!(rebind_callee_dim("n*n*n", &names, &HashSet::new()).as_deref(), Some(UNKNOWN_DIM));
    }

    #[test]
    fn test_nested_call_jnp_exp_reshape() {
        let code = r#"
import jax.numpy as jnp
def f(x: Float[Array, "4 8"]):
    y = jnp.exp(jnp.reshape(x, (4, 8)))
"#;
        let analysis = analyze_simple(code);
        assert_eq!(
            find_shape(&analysis, "y"),
            Some(&shape(&["4", "8"]))
        );
    }

    #[test]
    fn test_unary_minus_preserves_shape() {
        let code = r#"
def f(x: Float[Array, "3 5"]):
    y = -x
"#;
        let analysis = analyze_simple(code);
        assert_eq!(
            find_shape(&analysis, "y"),
            Some(&shape(&["3", "5"]))
        );
    }

    #[test]
    fn test_parenthesized_expression_preserves_shape() {
        let code = r#"
def f(x: Float[Array, "3 5"]):
    y = (x)
"#;
        let analysis = analyze_simple(code);
        assert_eq!(
            find_shape(&analysis, "y"),
            Some(&shape(&["3", "5"]))
        );
    }

    #[test]
    fn test_chained_method_call_reshape_sum() {
        let code = r#"
def f(x: Float[Array, "3 4"]):
    y = x.reshape(3, 4).sum(axis=1)
"#;
        let analysis = analyze_simple(code);
        // reshape(3,4) → [3, 4], sum(axis=1) → [3]
        assert_eq!(
            find_shape(&analysis, "y"),
            Some(&shape(&["3"]))
        );
    }

    #[test]
    fn test_existing_single_call_still_works() {
        let code = r#"
import jax.numpy as jnp
def f(x: Float[Array, "3 5"]):
    y = jnp.reshape(x, (5, 3))
"#;
        let analysis = analyze_simple(code);
        assert_eq!(
            find_shape(&analysis, "y"),
            Some(&shape(&["5", "3"]))
        );
    }

    #[test]
    fn test_nested_call_two_levels() {
        let code = r#"
import jax.numpy as jnp
def f(x: Float[Array, "12"]):
    y = jnp.exp(jnp.reshape(x, (3, 4)))
"#;
        let analysis = analyze_simple(code);
        // reshape [12] → [3, 4], exp preserves shape → [3, 4]
        assert_eq!(
            find_shape(&analysis, "y"),
            Some(&shape(&["3", "4"]))
        );
    }

    #[test]
    fn test_jax_nn_softplus_shape_preserving() {
        let code = r#"
import jax.numpy as jnp
def f(x: Float[Array, "3 5"]):
    y = jax.nn.softplus(x)
"#;
        let analysis = analyze_simple(code);
        assert_eq!(
            find_shape(&analysis, "y"),
            Some(&shape(&["3", "5"]))
        );
    }

    #[test]
    fn test_tuple_literal_homogeneous_shape() {
        let code = r#"
def f(a: Float[Array, "features"], b: Float[Array, "features"]):
    pair = (a, b)
"#;
        let analysis = analyze_simple(code);
        assert_eq!(find_shape(&analysis, "pair"), None);
        assert!(analysis.assignment_shapes.is_empty());
    }

    #[test]
    fn test_tuple_literal_heterogeneous_shape_stays_unshaped() {
        let code = r#"
def f(a: Float[Array, "m"], b: Float[Array, "n"]):
    pair = (a, b)
"#;
        let analysis = analyze_simple(code);
        assert_eq!(find_shape(&analysis, "pair"), None);
    }

    #[test]
    fn test_tuple_literal_unresolvable_element_stays_unshaped() {
        let code = r#"
def f(a: Float[Array, "features"], b):
    pair = (a, b)
"#;
        let analysis = analyze_simple(code);
        assert_eq!(find_shape(&analysis, "pair"), None);
    }

    #[test]
    fn test_chained_method_reshape_then_flatten() {
        let code = r#"
def f(x: Float[Array, "3 4"]):
    y = x.reshape(3, 4).flatten()
"#;
        let analysis = analyze_simple(code);
        // reshape(3,4) → [3, 4], flatten() → [12]
        assert_eq!(
            find_shape(&analysis, "y"),
            Some(&shape(&["12"]))
        );
    }

    #[test]
    fn test_unary_tilde_preserves_shape() {
        let code = r#"
def f(x: Float[Array, "3 5"]):
    y = ~x
"#;
        let analysis = analyze_simple(code);
        assert_eq!(
            find_shape(&analysis, "y"),
            Some(&shape(&["3", "5"]))
        );
    }

    /// A lone (single-entry, whole-file-range) scoped alias binding, for
    /// tests that don't care about class scoping.
    fn lone_alias(value: &str) -> Vec<ScopedSelfAttrAlias> {
        vec![ScopedSelfAttrAlias {
            class_start: 0,
            class_end: usize::MAX,
            value: value.to_string(),
        }]
    }

    #[test]
    fn test_normalize_dim_self_attr_alias() {
        let mut aliases: HashMap<String, Vec<ScopedSelfAttrAlias>> = HashMap::new();
        aliases.insert("dt_rank".to_string(), lone_alias("dt_rank"));
        aliases.insert("d_state".to_string(), lone_alias("d_state"));
        let h = ClassHierarchy::default();
        // single token
        assert_eq!(normalize_dim("self.dt_rank", &aliases, &h, 0), "dt_rank");
        // inside an expression, multiple tokens
        assert_eq!(
            normalize_dim("self.dt_rank + self.d_state", &aliases, &h, 0),
            "dt_rank + d_state"
        );
        // unaliased self.attr is left untouched
        assert_eq!(normalize_dim("self.unknown", &aliases, &h, 0), "self.unknown");
        // prefix collision: self.dt_rank must not match self.dt_rank2
        assert_eq!(normalize_dim("self.dt_rank2", &aliases, &h, 0), "self.dt_rank2");
        // no self. → unchanged
        assert_eq!(normalize_dim("seq_length", &aliases, &h, 0), "seq_length");
    }

    #[test]
    fn test_normalize_dim_class_scoped_alias_no_cross_class_collision() {
        // Two classes both alias `self.rank`, to different identifiers.
        // `resolve_alias_at` must pick the binding whose class range
        // contains the use-site byte, not silently take whichever was
        // inserted last (the bug the file-global alias map had).
        let mut aliases: HashMap<String, Vec<ScopedSelfAttrAlias>> = HashMap::new();
        aliases.insert(
            "rank".to_string(),
            vec![
                ScopedSelfAttrAlias {
                    class_start: 0,
                    class_end: 100,
                    value: "dt_rank".to_string(),
                },
                ScopedSelfAttrAlias {
                    class_start: 100,
                    class_end: 200,
                    value: "other_rank".to_string(),
                },
            ],
        );

        let h = ClassHierarchy::standalone(&[(0, 100), (100, 200)]);
        assert_eq!(normalize_dim("self.rank", &aliases, &h, 50), "dt_rank");
        assert_eq!(normalize_dim("self.rank", &aliases, &h, 150), "other_rank");
        // Outside every class range: left untouched.
        assert_eq!(normalize_dim("self.rank", &aliases, &h, 250), "self.rank");
    }

    #[test]
    fn test_subscript_integer_drops_leading_axis() {
        let code = r#"
def f(x: Float[Array, "3 5"]):
    y = x[0]
"#;
        let analysis = analyze_simple(code);
        // x[0] drops the leading axis -> rank-1.
        assert_eq!(find_shape(&analysis, "y"), Some(&shape(&["5"])));
    }

    #[test]
    fn test_parenthesized_call_preserves_shape() {
        let code = r#"
import jax.numpy as jnp
def f(x: Float[Array, "3 5"]):
    y = (jnp.sum(x, axis=1))
"#;
        let analysis = analyze_simple(code);
        assert_eq!(
            find_shape(&analysis, "y"),
            Some(&shape(&["3"]))
        );
    }

    #[test]
    fn test_jax_nn_softplus_wrapping_shaped_call() {
        // Acceptance criteria: jax.nn.softplus(some_already_shaped_call(...)) gets a shape
        let code = r#"
import jax.numpy as jnp
def f(x: Float[Array, "3 5"]):
    y = jax.nn.softplus(jnp.reshape(x, (5, 3)))
"#;
        let analysis = analyze_simple(code);
        assert_eq!(
            find_shape(&analysis, "y"),
            Some(&shape(&["5", "3"]))
        );
    }

    #[test]
    fn test_no_synth_keys_leak_into_scope_shapes() {
        // After analyzing code with nested calls, no __synth_* keys should
        // appear in any scope's public shapes map.
        let code = r#"
import jax.numpy as jnp
def f(x: Float[Array, "3 5"]):
    y = jnp.exp(jnp.reshape(x, (5, 3)))
"#;
        let analysis = analyze_simple(code);
        for scope in &analysis.scopes {
            for key in scope.shapes.keys() {
                assert!(
                    !key.starts_with("__synth_"),
                    "__synth_* key leaked into scope.shapes: {}",
                    key
                );
            }
        }
    }

    #[test]
    fn test_broadcast_equal_shapes_unchanged() {
        let l = shape(&["batch", "features"]);
        assert_eq!(
            apply_elementwise_shape(&l, &l, BinaryOp::Add),
            Ok(Some(shape(&["batch", "features"])))
        );
    }

    #[test]
    fn test_broadcast_trailing_one_each_side() {
        let a = shape(&["3", "1"]);
        let b = shape(&["3", "5"]);
        assert_eq!(
            apply_elementwise_shape(&a, &b, BinaryOp::Mul),
            Ok(Some(shape(&["3", "5"])))
        );
        assert_eq!(
            apply_elementwise_shape(&b, &a, BinaryOp::Mul),
            Ok(Some(shape(&["3", "5"])))
        );
    }

    #[test]
    fn test_broadcast_rank_mismatch_leading_dims_pass_through() {
        let x = shape(&["batch", "f"]);
        let bias = shape(&["f"]);
        assert_eq!(
            apply_elementwise_shape(&x, &bias, BinaryOp::Add),
            Ok(Some(shape(&["batch", "f"])))
        );
        assert_eq!(
            apply_elementwise_shape(&bias, &x, BinaryOp::Add),
            Ok(Some(shape(&["batch", "f"])))
        );
    }

    #[test]
    fn test_broadcast_rank_zero_broadcasts_like_scalar() {
        // A resolved rank-0 ("scalar") shape — e.g. a plain `decay: float`
        // function parameter seeded as `[]` by `extract_jaxtyping_shapes`
        // — broadcasts against anything, same as a literal scalar (numpy
        // semantics: a 0-d array is a scalar). Needed for lazy call-site
        // parameter seeding to shape binops like `mean + (1 - decay) * delta`.
        let x = shape(&["3", "5"]);
        assert_eq!(apply_elementwise_shape(&[], &x, BinaryOp::Add), Ok(Some(x.clone())));
        assert_eq!(apply_elementwise_shape(&x, &[], BinaryOp::Add), Ok(Some(x)));
        assert_eq!(
            apply_elementwise_shape(&[], &[], BinaryOp::Add),
            Ok(Some(Vec::new()))
        );
    }

    #[test]
    fn test_broadcast_incompatible_concrete_dims() {
        assert!(apply_elementwise_shape(&shape(&["3"]), &shape(&["4"]), BinaryOp::Add).is_err());
    }

    #[test]
    fn test_broadcast_incompatible_symbolic_dims() {
        assert!(
            apply_elementwise_shape(&shape(&["batch"]), &shape(&["seq"]), BinaryOp::Add).is_err()
        );
    }

    #[test]
    fn test_minmax_tuple_reduction_and_binding_safety() {
        let code = r#"import jax.numpy as jnp
from jax.numpy import minmax as mm
def f(x: Float[Array, "2 3 5"]):
    low, high = mm(jnp.exp(x), axis=1, keepdims=True)
    kw_low, kw_high = mm(a=jnp.exp(x), axis=2)
    reordered_low, reordered_high = mm(axis=1, a=jnp.exp(x))
    all_low, all_high = jnp.minmax(x)
    single = jnp.minmax(x, axis=1)
    extra_a, extra_b, extra_c = jnp.minmax(x, axis=1)
    bad_low, bad_high = mm(x, axis=3)
"#;
        let analysis = analyze(code);
        for name in ["low", "high"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["2", "1", "5"])));
        }
        for name in ["kw_low", "kw_high"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["2", "3"])));
        }
        for name in ["reordered_low", "reordered_high"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["2", "5"])));
        }
        for name in ["all_low", "all_high"] {
            assert_eq!(find_shape(&analysis, name), Some(&Vec::new()));
        }
        for name in ["single", "extra_a", "extra_b", "extra_c", "bad_low", "bad_high"] {
            assert_eq!(find_shape(&analysis, name), None);
        }
        assert_eq!(analysis.errors.len(), 1, "{:?}", analysis.errors);
        let range = &analysis.errors[0].range;
        assert_eq!(&code[range.start_byte..range.end_byte], "(x, axis=3)");
    }

    #[test]
    fn test_topk_tuple_axis_alias_nested_and_bounds() {
        let code = r#"import jax.numpy as jnp
from jax.numpy import top_k as tk
import torch
def f(x: Float[Array, "2 3 5"], k: int):
    v, i = jnp.top_k(jnp.exp(x), 2, axis=1)
    v_alias, i_alias = tk(x, 3, axis=-1)
    single = jnp.top_k(x, 2, axis=0)
    extra_a, extra_b, extra_c = tk(x, 2, axis=0)
    symbolic_v, symbolic_i = tk(x, k, axis=1)
    unknown_v, unknown_i = tk(x, jnp.sum(x), axis=1)
    bad_k_v, bad_k_i = tk(x, 6, axis=2)
    bad_v, bad_i = tk(x, 2, axis=3)
def g(t: Float[Array, "2 3 5"]):
    v_kw, i_kw = torch.topk(input=torch.exp(t), k=1, dim=0)
    v_torch, i_torch = torch.topk(t, 4, dim=2)
"#;
        let analysis = analyze(code);
        for name in ["v", "i"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["2", "2", "5"])));
        }
        for name in ["v_alias", "i_alias"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["2", "3", "3"])));
        }
        for name in ["symbolic_v", "symbolic_i"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["2", "k", "5"])));
        }
        for name in ["v_kw", "i_kw"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["1", "3", "5"])));
        }
        for name in ["v_torch", "i_torch"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["2", "3", "4"])));
        }
        for name in ["single", "extra_a", "extra_b", "extra_c", "unknown_v", "unknown_i", "bad_k_v", "bad_k_i", "bad_v", "bad_i"] {
            assert_eq!(find_shape(&analysis, name), None);
        }
        assert_eq!(analysis.errors.len(), 2, "{:?}", analysis.errors);
        assert!(analysis.errors[0].message.contains("top_k k=6 exceeds axis size 5"));
        assert!(analysis.errors[1].message.contains("out of bounds"));
        let ranges: Vec<_> = analysis.errors.iter().map(|error| {
            &code[error.range.start_byte..error.range.end_byte]
        }).collect();
        assert_eq!(ranges, ["(x, 6, axis=2)", "(x, 2, axis=3)"]);
    }

    #[test]
    fn test_multi_input_atleast_keeps_each_array_shape() {
        let code = r#"import jax.numpy as jnp
import torch
def f(s: float, v: Float[Array, "5"], m: Float[Array, "2 5"]):
    a, b = jnp.atleast_1d(s, v)
    c, d = jnp.atleast_2d(jnp.exp(v), m)
    e, g, h = jnp.atleast_3d(s, v, m)
    t, u = torch.atleast_2d(v, m)
    one = jnp.atleast_2d(v)
    not_a, not_b = jnp.atleast_2d((v, v))
    unpacked_a, unpacked_b = jnp.atleast_2d(v)
    unpacked_one, = jnp.atleast_2d(v)
    packed = jnp.atleast_2d(v, m)
    torch_packed = torch.atleast_2d(v, m)
"#;
        let analysis = analyze(code);
        for (name, dims) in [
            ("a", &["1"][..]),
            ("b", &["5"][..]),
            ("c", &["1", "5"][..]),
            ("d", &["2", "5"][..]),
            ("e", &["1", "1", "1"][..]),
            ("g", &["1", "5", "1"][..]),
            ("h", &["2", "5", "1"][..]),
            ("t", &["1", "5"][..]),
            ("u", &["2", "5"][..]),
            ("one", &["1", "5"][..]),
        ] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(dims)), "{name}");
        }
        assert_eq!(find_shape(&analysis, "not_a"), None);
        for name in ["not_b", "unpacked_a", "unpacked_b", "unpacked_one", "packed", "torch_packed"] {
            assert_eq!(find_shape(&analysis, name), None);
        }
        assert!(analysis.errors.is_empty(), "{:?}", analysis.errors);
    }

    #[test]
    fn test_broadcast_array_tuple_uses_shared_shape_and_reports_mismatch() {
        let code = r#"import jax.numpy as jnp
import torch
def f(x: Float[Array, "3 1"], y: Float[Array, "1 5"], bad: Float[Array, "4 5"]):
    a, b = jnp.broadcast_arrays(jnp.exp(x), y)
    c, d = torch.broadcast_tensors(x, y)
    single = jnp.broadcast_arrays(x, y)
    wrong_a, wrong_b = jnp.broadcast_arrays(x, bad)
"#;
        let analysis = analyze(code);
        for name in ["a", "b", "c", "d"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["3", "5"])));
        }
        for name in ["single", "wrong_a", "wrong_b"] {
            assert_eq!(find_shape(&analysis, name), None);
        }
        assert_eq!(analysis.errors.len(), 1, "{:?}", analysis.errors);
        let range = &analysis.errors[0].range;
        assert_eq!(&code[range.start_byte..range.end_byte], "(x, bad)");
    }

    #[test]
    fn test_resolve_nested_positional_and_keyword_keeps_error_range() {
        let code = r#"import jax.numpy as jnp
def f(x: Float[Array, "2 3"]):
    positional = jnp.sum(jnp.exp(x), axis=1)
    keyword = jnp.sum(x=jnp.exp(x), axis=0)
    bad = jnp.sum(jnp.exp(x), axis=(0, 3))
"#;
        let analysis = analyze(code);
        assert_eq!(find_shape(&analysis, "positional"), Some(&shape(&["2"])));
        assert_eq!(find_shape(&analysis, "keyword"), Some(&shape(&["3"])));
        assert_eq!(find_shape(&analysis, "bad"), None);
        assert_eq!(analysis.errors.len(), 1, "{:?}", analysis.errors);
        let range = &analysis.errors[0].range;
        assert_eq!(
            &code[range.start_byte..range.end_byte],
            "(jnp.exp(x), axis=(0, 3))"
        );
    }

    #[test]
    fn test_polynomial_coefficients_keep_sequence_text() {
        let code = r#"import jax
import jax.numpy as jnp
def f(x: Float[Array, "1 4"], a: Float[Array, "3 1"], b: Float[Array, "3 1"], bad: Float[Array, "2 5"]):
    tuple_coeffs = jax.lax.polynomial(x, (a, b))
    list_coeffs = jax.lax.polynomial(jnp.exp(x), [1., a, 3])
    scalar_coeffs = jax.lax.polynomial(x, (1., 2.))
    keyword_coeffs = jax.lax.polynomial(coeffs=(a, b), x=jnp.exp(x))
    unknown_coeffs = jax.lax.polynomial(x, [missing])
    bad_coeffs = jax.lax.polynomial(x, [bad])
"#;
        let analysis = analyze(code);
        for name in ["tuple_coeffs", "list_coeffs", "keyword_coeffs"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["3", "4"])), "{name}");
        }
        assert_eq!(find_shape(&analysis, "scalar_coeffs"), Some(&shape(&["1", "4"])));
        assert_eq!(find_shape(&analysis, "unknown_coeffs"), None);
        assert_eq!(find_shape(&analysis, "bad_coeffs"), None);
        assert_eq!(analysis.errors.len(), 1, "{:?}", analysis.errors);
        let range = &analysis.errors[0].range;
        assert_eq!(&code[range.start_byte..range.end_byte], "(x, [bad])");
    }

    #[test]
    fn test_new_known_calls_preserve_scalars_and_error_locations() {
        let code = r#"import jax
import jax.numpy as jnp
import numpy as np
import torch
def f(key, dynamic, y: Float[Array, "2 3"], s: float, p: Float[Array, "7"], batched: Float[Array, "2 7"], arr: Float[Array, "n 4"]):
    inv = jax.scipy.special.erfcinv(y=y)
    scalar_inv = jax.scipy.special.erfcinv(y=s)
    logarithm = jax.lax.log2(jnp.exp(y))
    one_minus_square = jax.lax.one_minus_square(y)
    sample = jax.random.multinomial(key, n=3, p=p, shape=())
    unknown = jax.random.multinomial(key, 3, p, shape=dynamic)
    bad_batch = jax.random.multinomial(key, 3, p=batched, shape=())
    padded_valid = np.pad(arr, pad_width=1)
    padded = np.pad(arr, pad_width={0: (1, 2), -1: 3})
    bad_pad = np.pad(arr, pad_width={2: 1})
def g(mat: Float[Array, "2 3 3"], nonsquare: Float[Array, "2 3 4"]):
    root = torch.linalg.matrix_sqrth(A=mat)
    bad_root = torch.linalg.matrix_sqrth(A=nonsquare)
"#;
        let analysis = analyze(code);
        assert_eq!(find_shape(&analysis, "inv"), Some(&shape(&["2", "3"])));
        assert_eq!(find_shape(&analysis, "scalar_inv"), Some(&Vec::new()));
        assert_eq!(find_shape(&analysis, "logarithm"), Some(&shape(&["2", "3"])));
        assert_eq!(find_shape(&analysis, "one_minus_square"), Some(&shape(&["2", "3"])));
        assert_eq!(find_shape(&analysis, "sample"), Some(&shape(&["7"])));
        assert_eq!(find_shape(&analysis, "padded_valid"), Some(&shape(&["n+2", "6"])));
        assert_eq!(find_shape(&analysis, "padded"), Some(&shape(&["n+3", "10"])));
        assert_eq!(find_shape(&analysis, "root"), Some(&shape(&["2", "3", "3"])));
        for name in ["unknown", "bad_batch", "bad_pad", "bad_root"] {
            assert_eq!(find_shape(&analysis, name), None, "{name}");
        }
        let ranges: Vec<_> = analysis.errors.iter().map(|error| {
            &code[error.range.start_byte..error.range.end_byte]
        }).collect();
        assert_eq!(ranges, ["(key, 3, p=batched, shape=())", "(arr, pad_width={2: 1})", "(A=nonsquare)"]);
    }

    #[test]
    fn test_array_split_tuple_defaults_uneven_parts_and_unknown_axes() {
        let code = r#"import numpy as np
import jax.numpy as jnp
import torch
def f(x: Float[Array, "4"], uneven: Float[Array, "7"], symbolic: Float[Array, "n"], axis: int):
    left, right = np.split(x, 2)
    a, b, c = np.array_split(uneven, 3)
    d, e, f = jnp.array_split(uneven, 3)
    g, h, i = torch.tensor_split(uneven, 3)
    single = np.array_split(uneven, 3)
    dyn_a, dyn_b, dyn_c = np.array_split(uneven, 3, axis=axis)
    sym_a, sym_b, sym_c = np.array_split(symbolic, 3)
    wrong_a, wrong_b, wrong_c = np.split(x, 3)
"#;
        let analysis = analyze(code);
        for name in ["left", "right", "b", "c", "e", "f", "h", "i"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["2"])), "{name}");
        }
        for name in ["a", "d", "g"] {
            assert_eq!(find_shape(&analysis, name), Some(&shape(&["3"])), "{name}");
        }
        for name in ["single", "dyn_a", "dyn_b", "dyn_c", "sym_a", "sym_b", "sym_c", "wrong_a", "wrong_b", "wrong_c"] {
            assert_eq!(find_shape(&analysis, name), None, "{name}");
        }
        assert_eq!(analysis.errors.len(), 1, "{:?}", analysis.errors);
        let range = &analysis.errors[0].range;
        assert_eq!(&code[range.start_byte..range.end_byte], "(x, 3)");
    }

    fn reference_global_names(node: Node, text: &str, out: &mut HashSet<String>) {
        if node.kind() == "global_statement" {
            insert_identifiers(node, text, out);
            return;
        }
        let mut cursor = node.walk();
        for child in node.named_children(&mut cursor) {
            reference_global_names(child, text, out);
        }
    }

    fn global_names_both(code: &str) -> (HashSet<String>, HashSet<String>) {
        let tree = parse(code);
        let (mut fast, mut slow) = (HashSet::new(), HashSet::new());
        collect_global_names(tree.root_node(), code, &mut fast);
        reference_global_names(tree.root_node(), code, &mut slow);
        (fast, slow)
    }

    #[test]
    fn global_statements_are_found_wherever_a_statement_can_stand() {
        let code = "g1 = 0\ndef f():\n    global a, b\n    if c:\n        global d\n    else:\n        global e\n    for i in x:\n        global f1\n    while y:\n        global g\n    try:\n        global h\n    except E:\n        global i1\n    finally:\n        global j\n    with m:\n        global k\n    match z:\n        case 1:\n            global l\n    class C:\n        global n\n        def m(self):\n            global o\n    if q: global p\n@dec\ndef g():\n    global r\nasync def h():\n    async with a:\n        global s\n    async for i in b:\n        global t\nx = lambda: 1\n";
        let (fast, slow) = global_names_both(code);
        assert_eq!(fast, slow);
        assert_eq!(fast.len(), 17, "{fast:?}");
    }

    #[test]
    fn global_statements_of_the_project_files_are_found() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut checked = 0;
        for dir in ["corpus", "bench/stress", "bench"] {
            let Ok(entries) = std::fs::read_dir(root.join(dir)) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().is_some_and(|e| e == "py")
                    && let Ok(code) = std::fs::read_to_string(&path)
                {
                    let (fast, slow) = global_names_both(&code);
                    assert_eq!(fast, slow, "{}", path.display());
                    checked += 1;
                }
            }
        }
        assert!(checked > 20);
    }
}
