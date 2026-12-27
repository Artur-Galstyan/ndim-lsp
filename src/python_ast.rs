use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use tree_sitter::{Node, Query, QueryCursor, Range, StreamingIterator};

use crate::analysis::{collect_name_values, has_int_annotation};
use crate::imports::{ImportScopes, keeps_signature};
use crate::types::*;

#[cfg(test)]
use crate::resolution::bind_call_arguments;

fn node_text(node: Node, text: &str) -> Result<String, String> {
    node.utf8_text(text.as_bytes())
        .map(|s| s.to_string())
        .map_err(|e| e.to_string())
}

pub fn extract_callable_signature(
    node: Node,
    text: &str,
    symbol: &PythonSymbol,
) -> Result<Option<PythonCallableSignature>, String> {
    fn definition_name(node: Node, text: &str) -> Result<Option<String>, String> {
        node.child_by_field_name("name")
            .map(|name| node_text(name, text))
            .transpose()
    }

    fn parameter_name(node: Node, text: &str) -> Result<Option<String>, String> {
        if node.kind() == "identifier" {
            return Ok(Some(node_text(node, text)?));
        }

        if let Some(name) = node.child_by_field_name("name") {
            return Ok(Some(node_text(name, text)?));
        }

        for i in 0..node.named_child_count() {
            let Some(child) = node.named_child(i as u32) else {
                continue;
            };
            if child.kind() == "identifier" {
                return Ok(Some(node_text(child, text)?));
            }
        }

        Ok(None)
    }

    fn params_from_function(node: Node, text: &str) -> Result<Option<Vec<String>>, String> {
        let Some(params_node) = node.child_by_field_name("parameters") else {
            return Ok(None);
        };

        // A bare `*` and `/` stay in the list, and a splat keeps its stars,
        // for `bind_call_arguments`.
        let mut params = Vec::new();
        for i in 0..params_node.named_child_count() {
            let Some(child) = params_node.named_child(i as u32) else {
                continue;
            };
            let inner = match child.kind() {
                "typed_parameter" => child.named_child(0).unwrap_or(child),
                _ => child,
            };
            let name = match inner.kind() {
                "keyword_separator" => Some("*".to_string()),
                "positional_separator" => Some("/".to_string()),
                "list_splat_pattern" => parameter_name(inner, text)?.map(|name| format!("*{name}")),
                "dictionary_splat_pattern" => parameter_name(inner, text)?.map(|name| format!("**{name}")),
                _ => parameter_name(child, text)?,
            };
            params.extend(name);
        }

        Ok(Some(params))
    }

    fn top_level_function_signature(
        node: Node,
        text: &str,
        name: &str,
    ) -> Result<Option<PythonCallableSignature>, String> {
        for i in 0..node.named_child_count() {
            let Some(child) = node.named_child(i as u32).map(undecorated) else {
                continue;
            };
            if child.kind() != "function_definition" {
                continue;
            }
            if definition_name(child, text)?.as_deref() != Some(name) {
                continue;
            }
            let Some(params) = params_from_function(child, text)? else {
                return Ok(None);
            };
            return Ok(Some(PythonCallableSignature {
                owner: None,
                name: name.to_string(),
                params,
            }));
        }

        Ok(None)
    }

    fn class_init_signature(
        node: Node,
        text: &str,
        class_name: &str,
    ) -> Result<Option<PythonCallableSignature>, String> {
        for i in 0..node.named_child_count() {
            let Some(class_node) = node.named_child(i as u32).map(undecorated) else {
                continue;
            };
            if class_node.kind() != "class_definition" {
                continue;
            }
            if definition_name(class_node, text)?.as_deref() != Some(class_name) {
                continue;
            }

            let Some(body) = class_node.child_by_field_name("body") else {
                return Ok(None);
            };

            for j in 0..body.named_child_count() {
                let Some(method) = body.named_child(j as u32) else {
                    continue;
                };
                if method.kind() != "function_definition" {
                    continue;
                }
                if definition_name(method, text)?.as_deref() != Some("__init__") {
                    continue;
                }
                let Some(params) = params_from_function(method, text)? else {
                    return Ok(None);
                };
                return Ok(Some(PythonCallableSignature {
                    owner: Some(class_name.to_string()),
                    name: "__init__".to_string(),
                    params,
                }));
            }
        }

        Ok(None)
    }

    match symbol {
        PythonSymbol::Class { name } => class_init_signature(node, text, name),
        PythonSymbol::Function { name } => top_level_function_signature(node, text, name),
        PythonSymbol::Import { .. } => Ok(None),
    }
}

/// The class or function of a decorated definition, or `node` itself.
pub(crate) fn undecorated(node: Node) -> Node {
    match node.kind() {
        "decorated_definition" => node.child_by_field_name("definition").unwrap_or(node),
        _ => node,
    }
}

pub fn extract_call_arguments(args_node: Node, text: &str) -> Result<Vec<CallArgument>, String> {
    let mut args = Vec::new();

    for i in 0..args_node.named_child_count() {
        let Some(child) = args_node.named_child(i as u32) else {
            continue;
        };

        if child.kind() == "keyword_argument" {
            let Some(name_node) = child.child_by_field_name("name") else {
                return Err("keyword_argument missing name".to_string());
            };
            let Some(value_node) = child.child_by_field_name("value") else {
                return Err("keyword_argument missing value".to_string());
            };
            args.push(CallArgument::Keyword {
                name: node_text(name_node, text)?,
                value: node_text(value_node, text)?,
            });
        } else {
            args.push(CallArgument::Positional {
                value: node_text(child, text)?,
            });
        }
    }

    Ok(args)
}

/// Whether `node` is in a class body, with no function between: the names
/// it binds belong to the class, not to the scope around it.
pub(crate) fn directly_in_class(node: Node) -> bool {
    let mut up = node.parent();
    while let Some(owner) = up {
        match owner.kind() {
            "class_definition" => return true,
            "function_definition" => return false,
            _ => up = owner.parent(),
        }
    }
    false
}

/// The names in the text of a dimension: `2*D+k` has `D` and `k`.
pub(crate) fn dim_symbols(dim: &str) -> impl Iterator<Item = &str> {
    dim.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|token| token.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_'))
}

/// The attribute that a `getattr`, `setattr`, or `delattr` call names with a
/// string literal: `getattr(self, "layers")` names `layers`.
pub(crate) fn dynamic_attribute<'a>(call: Node, text: &'a str) -> Option<&'a str> {
    // Most calls are something else: look at the text before the tree.
    let source = text.get(call.start_byte()..)?;
    if !["getattr", "setattr", "delattr"].iter().any(|name| source.starts_with(name)) {
        return None;
    }
    let function = call.child_by_field_name("function")?;
    if function.kind() != "identifier"
        || !matches!(&text[function.byte_range()], "getattr" | "setattr" | "delattr")
    {
        return None;
    }
    let name = call.child_by_field_name("arguments")?.named_child(1)?;
    if name.kind() != "string" || name.named_child_count() != 3 {
        return None;
    }
    let content = name.named_child(1).filter(|c| c.kind() == "string_content")?;
    Some(&text[content.byte_range()])
}

pub fn extract_jaxtyping_shapes(node: Node, text: &str) -> Result<Vec<FunctionShapeScope>, String> {
    fn first_identifier(node: Node, text: &str) -> Result<Option<String>, String> {
        if node.kind() == "identifier" {
            return Ok(Some(node_text(node, text)?));
        }
        if let Some(name) = node.child_by_field_name("name") {
            return Ok(Some(node_text(name, text)?));
        }
        let type_node = node.child_by_field_name("type");
        for i in 0..node.named_child_count() {
            let Some(child) = node.named_child(i as u32) else {
                continue;
            };
            if type_node == Some(child) {
                continue;
            }
            if let Some(name) = first_identifier(child, text)? {
                return Ok(Some(name));
            }
        }
        Ok(None)
    }

    fn find_string_literal<'tree>(node: Node<'tree>) -> Option<Node<'tree>> {
        if node.kind() == "string" {
            return Some(node);
        }
        for i in 0..node.named_child_count() {
            let Some(child) = node.named_child(i as u32) else {
                continue;
            };
            if let Some(value) = find_string_literal(child) {
                return Some(value);
            }
        }
        None
    }

    fn contains_type_name(node: Node, text: &str, type_name: &str) -> Result<bool, String> {
        let value = node_text(node, text)?;
        if (node.kind() == "identifier" && value == type_name)
            || (node.kind() == "attribute" && value.ends_with(&format!(".{type_name}")))
        {
            return Ok(true);
        }

        for i in 0..node.named_child_count() {
            let Some(child) = node.named_child(i as u32) else {
                continue;
            };
            if contains_type_name(child, text, type_name)? {
                return Ok(true);
            }
        }

        Ok(false)
    }

    fn contains_array_type(node: Node, text: &str) -> Result<bool, String> {
        Ok(contains_type_name(node, text, "Array")?
            || (contains_type_name(node, text, "NDArray")?
                && contains_type_name(node, text, "Shape")?)
            || contains_library_array(node, text)?)
    }

    /// `Float[Tensor, "..."]` or `Int32[np.ndarray, "..."]`: a jaxtyping dtype
    /// with a torch or numpy array as its first argument. The dtype must be
    /// one of jaxtyping, since `Union[Tensor, "Name"]` is not a shape.
    fn contains_library_array(node: Node, text: &str) -> Result<bool, String> {
        const DTYPES: [&str; 12] = [
            "Shaped", "Bool", "Key", "Num", "Inexact", "Float", "BFloat", "Complex", "Integer", "UInt", "Int", "Real",
        ];
        let last = |name: &str| name.trim().rsplit('.').next().unwrap_or_default().to_string();
        if matches!(node.kind(), "generic_type" | "subscript")
            && let Some((dtype, arguments)) = node_text(node, text)?.split_once('[')
            && let Some((array, _)) = arguments.split_once(',')
            && DTYPES.contains(&last(dtype).trim_end_matches(|c: char| c.is_ascii_digit()))
            && matches!(last(array).as_str(), "Tensor" | "ndarray")
        {
            return Ok(true);
        }
        for i in 0..node.named_child_count() {
            if let Some(child) = node.named_child(i as u32)
                && contains_library_array(child, text)?
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// What an annotation says about the arrays of a value.
    enum Annotation<'t> {
        /// No array in it.
        Plain,
        /// One array, with its shape string.
        Array(Node<'t>),
        /// `tuple[A, B]`: one entry for each item.
        Tuple(Vec<Annotation<'t>>),
        /// Arrays in any other form: `list[...]`, `tuple[A, ...]`, a union of two arrays.
        Other(Vec<Annotation<'t>>),
    }

    impl<'t> Annotation<'t> {
        fn read(node: Node<'t>, text: &str) -> Result<Self, String> {
            let children = |node: Node<'t>| -> Vec<Node<'t>> {
                node.named_children(&mut node.walk()).filter(|child| child.kind() != "comment").collect()
            };
            let read_all = |nodes: &[Node<'t>]| nodes.iter().map(|node| Self::read(*node, text)).collect::<Result<Vec<_>, _>>();
            let (head, args) = match node.kind() {
                "type" | "parenthesized_expression" => {
                    return node.named_child(0).map_or(Ok(Self::Plain), |inner| Self::read(inner, text));
                }
                "union_type" | "binary_operator" => return Ok(Self::union(read_all(&children(node))?, text)),
                "list" | "tuple" => return Ok(Self::other(read_all(&children(node))?)),
                "generic_type" | "subscript" => {
                    let mut parts = children(node);
                    if parts.is_empty() {
                        return Ok(Self::Plain);
                    }
                    let head = node_text(parts.remove(0), text)?;
                    let args = if node.kind() == "subscript" { parts } else { parts.into_iter().flat_map(children).collect() };
                    (head, args)
                }
                _ => return Ok(Self::Plain),
            };
            let is_ellipsis = |arg: &Node| text.get(arg.byte_range()) == Some("...");
            match head.rsplit('.').next().unwrap_or_default().trim() {
                "Optional" | "Union" => return Ok(Self::union(read_all(&args)?, text)),
                "Annotated" | "Final" | "ClassVar" => return args.first().map_or(Ok(Self::Plain), |arg| Self::read(*arg, text)),
                "tuple" | "Tuple" if !args.iter().any(is_ellipsis) => return Ok(Self::Tuple(read_all(&args)?)),
                "tuple" | "Tuple" | "list" | "List" | "dict" | "Dict" | "Mapping" | "Callable" => {}
                "NDArray" if contains_type_name(node, text, "Shape")? => {
                    return Ok(find_string_literal(node).map_or(Self::Plain, Self::Array));
                }
                _ => {
                    let shape = args.get(1).map(|arg| if arg.kind() == "type" { arg.named_child(0).unwrap_or(*arg) } else { *arg });
                    if let Some(shape) = shape.filter(|shape| shape.kind() == "string")
                        && find_string_literal(args[0]).is_none()
                        && contains_array_type(node, text)?
                    {
                        return Ok(Self::Array(shape));
                    }
                }
            }
            Ok(Self::other(read_all(&args)?))
        }

        fn other(parts: Vec<Self>) -> Self {
            if parts.iter().all(|part| matches!(part, Self::Plain)) { Self::Plain } else { Self::Other(parts) }
        }

        /// A union with one form that holds arrays has that form:
        /// `Float[Array, "n"] | None`.
        fn union(mut members: Vec<Self>, text: &str) -> Self {
            members.retain(|member| !matches!(member, Self::Plain));
            let shape = |member: &Self| match member {
                Self::Array(shape) => text.get(shape.byte_range()).map(str::to_string),
                _ => None,
            };
            let first = members.first().and_then(shape);
            if members.len() == 1 || (first.is_some() && members.iter().all(|member| shape(member) == first)) {
                return members.swap_remove(0);
            }
            Self::other(members)
        }

        /// The dims of each shape string, with their places.
        fn sites(&self, binding: Option<&str>, text: &str, out: &mut Vec<ShapeDimensionSite>) -> Result<(), String> {
            match self {
                Self::Plain => {}
                Self::Array(shape) => {
                    for (axis, (value, range)) in shape_dims(*shape, text)?.into_iter().flatten().enumerate() {
                        out.push(ShapeDimensionSite { binding: binding.map(str::to_string), axis, value, range });
                    }
                }
                Self::Tuple(parts) | Self::Other(parts) => {
                    for part in parts {
                        part.sites(None, text, out)?;
                    }
                }
            }
            Ok(())
        }

        fn shape(&self, text: &str) -> Result<Option<Vec<String>>, String> {
            let Self::Array(shape) = self else {
                return Ok(None);
            };
            let dims = shape_dims(*shape, text)?;
            Ok(dims.map(|dims| dims.into_iter().map(|(value, _)| bounded_dim(value)).collect()))
        }

        /// The items of a tuple with an array in it.
        fn items(&self, text: &str) -> Result<Option<TupleItems>, String> {
            let Self::Tuple(parts) = self else {
                return Ok(None);
            };
            let items = parts.iter().map(|part| part.shape(text)).collect::<Result<TupleItems, _>>()?;
            Ok(items.iter().any(Option::is_some).then_some(items))
        }
    }

    fn point_for_byte(node: Node, text: &str, byte: usize) -> tree_sitter::Point {
        // The string node already locates us in the file. Scan only its text,
        // including any newlines in triple-quoted annotations.
        let prefix = &text.as_bytes()[node.start_byte()..byte];
        let base = node.start_position();
        let row = base.row + prefix.iter().filter(|&&b| b == b'\n').count();
        let column = prefix
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(base.column + prefix.len(), |i| prefix.len() - i - 1);
        tree_sitter::Point::new(row, column)
    }

    /// The dims of a shape string. `None` when the node is no plain string. A
    /// string with only whitespace is a scalar: no dims.
    fn shape_dims(node: Node, text: &str) -> Result<Option<Vec<(String, tree_sitter::Range)>>, String> {
        let raw = node_text(node, text)?;
        let trimmed = raw.trim();
        let trim_start = raw.len() - raw.trim_start().len();
        let Some(quote_start) = trimmed.find(['"', '\'']) else {
            return Ok(None);
        };
        let prefix = trimmed[..quote_start].to_ascii_lowercase();
        if prefix.chars().any(|c| c != 'r' && c != 'u') {
            return Ok(None);
        }

        let quoted = &trimmed[quote_start..];
        let quote = quoted
            .chars()
            .next()
            .expect("invariant: quote_start points to a quote char");
        let triple = quote.to_string().repeat(3);
        let quote_len = if quoted.starts_with(&triple) && quoted.ends_with(&triple) {
            3
        } else if quoted.starts_with(quote) && quoted.ends_with(quote) {
            1
        } else {
            return Ok(None);
        };
        // A lone quote in broken text passes both the opening and closing checks.
        if quoted.len() < quote_len * 2 {
            return Ok(None);
        }
        let unquoted = &quoted[quote_len..quoted.len() - quote_len];
        let base_byte = node.start_byte() + trim_start + quote_start + quote_len;
        let mut spans = Vec::new();
        let mut token_start = None;

        for (offset, ch) in unquoted.char_indices() {
            if ch.is_whitespace() || ch == ',' {
                if let Some(start) = token_start.take() {
                    spans.push((start, offset));
                }
            } else if token_start.is_none() {
                token_start = Some(offset);
            }
        }
        if let Some(start) = token_start {
            spans.push((start, unquoted.len()));
        }

        Ok(Some(spans
            .into_iter()
            .map(|(start, end)| {
                let start_byte = base_byte + start;
                let end_byte = base_byte + end;
                (
                    unquoted[start..end].to_string(),
                    tree_sitter::Range {
                        start_byte,
                        end_byte,
                        start_point: point_for_byte(node, text, start_byte),
                        end_point: point_for_byte(node, text, end_byte),
                    },
                )
            })
            .collect()))
    }

    fn visit(
        node: Node,
        text: &str,
        scopes: &mut Vec<FunctionShapeScope>,
        current_scope_idx: usize,
    ) -> Result<(), String> {
        // Determine the scope index children should use.
        // For function_definition we push a new scope; otherwise inherit.
        let child_scope_idx = if node.kind() == "function_definition" {
            let function_name = node
                .child_by_field_name("name")
                .and_then(|n| n.utf8_text(text.as_bytes()).ok())
                .map(|s| s.to_string());
            let mut function_shapes = HashMap::new();
            let mut param_order = Vec::new();
            let mut all_params = Vec::new();
            let mut dimension_sites = Vec::new();
            let mut tuple_params = HashMap::new();
            if let Some(parameters) = node.child_by_field_name("parameters") {
                for i in 0..parameters.named_child_count() {
                    let Some(parameter) = parameters.named_child(i as u32) else {
                        continue;
                    };
                    if let Some(name) = first_identifier(parameter, text)? {
                        all_params.push(name);
                    }
                    let Some(type_node) = parameter.child_by_field_name("type") else {
                        continue;
                    };
                    let annotation = Annotation::read(type_node, text)?;
                    let Some(name) = first_identifier(parameter, text)? else {
                        continue;
                    };
                    // `*xs: Float[Array, "n"]` is a tuple of arrays.
                    if parameter.named_child(0).is_some_and(|inner| inner.kind().ends_with("splat_pattern")) {
                        annotation.sites(None, text, &mut dimension_sites)?;
                        continue;
                    }
                    if matches!(annotation, Annotation::Plain) {
                        // Plain scalar-typed params (`decay: float = 0.9`)
                        // can never be array-shaped — seed them as rank-0
                        // ("scalar") so they broadcast correctly in binops
                        // (e.g. `mean + (1 - decay) * delta`) instead of
                        // going dark for lack of any shape info at all.
                        // Anything else non-array (str, a custom class,
                        // Optional[...], etc.) is left untouched.
                        if matches!(type_node.utf8_text(text.as_bytes()), Ok("int" | "float" | "bool" | "complex")) {
                            function_shapes.insert(name, Vec::new());
                        }
                        continue;
                    }
                    annotation.sites(Some(&name), text, &mut dimension_sites)?;
                    if let Some(shape) = annotation.shape(text)? {
                        function_shapes.insert(name.clone(), shape);
                        param_order.push(name);
                    } else if let Some(items) = annotation.items(text)? {
                        tuple_params.insert(name, items);
                    }
                }
            }
            let returned = node.child_by_field_name("return_type").map(|node| Annotation::read(node, text)).transpose()?;
            let returned = returned.unwrap_or(Annotation::Plain);
            returned.sites(None, text, &mut dimension_sites)?;
            let (return_shape, return_items) = (returned.shape(text)?, returned.items(text)?);

            let new_idx = scopes.len();
            let mut scope = FunctionShapeScope {
                function_name,
                start_byte: node.start_byte(),
                end_byte: node.end_byte(),
                shapes: function_shapes,
                return_shape,
                return_items,
                tuple_params,
                size_params: Vec::new(),
                param_order,
                all_params,
                dimension_sites,
            };
            if let Some(body) = node.child_by_field_name("body") {
                let mut words: Vec<&str> = scope.declared_dims().flat_map(|dim| dim_symbols(dim)).collect();
                words.sort_unstable();
                words.dedup();
                words.retain(|word| scope.shapes.get(*word).is_some_and(Vec::is_empty) && has_int_annotation(node, word, text));
                words.retain(|word| {
                    let (mut values, mut bound) = (Vec::new(), false);
                    collect_name_values(body, word, text, &mut values, &mut bound) && !bound
                });
                scope.size_params = words.into_iter().map(str::to_string).collect();
            }
            scopes.push(scope);
            new_idx
        } else {
            current_scope_idx
        };

        // Handle annotated assignments: x: Float[Array, "dims"] = value
        // or forward declarations: x: Float[Array, "dims"]
        //
        // Note: class-body annotations (e.g. equinox.Module fields like
        // `weight: Float[Array, "in out"]`) also match here. Since we
        // don't push a scope for class_definition, they land in the
        // enclosing scope (usually module scope). This is the current
        // intended behavior — a future increment can add class scoping
        // once `self.x` lookups are wired.
        if node.kind() == "assignment"
            && let Some(type_node) = node.child_by_field_name("type")
            && let Some(left_node) = node.child_by_field_name("left")
            && left_node.kind() == "identifier"
            && (current_scope_idx == 0 || !directly_in_class(node))
        {
            let annotation = Annotation::read(type_node, text)?;
            let name = node_text(left_node, text)?;
            annotation.sites(Some(&name), text, &mut scopes[child_scope_idx].dimension_sites)?;
            if let Some(shape) = annotation.shape(text)? {
                scopes[child_scope_idx].shapes.insert(name, shape);
            }
        }

        for i in 0..node.named_child_count() {
            let Some(child) = node.named_child(i as u32) else {
                continue;
            };
            visit(child, text, scopes, child_scope_idx)?;
        }

        Ok(())
    }

    let mut scopes = vec![FunctionShapeScope {
        function_name: None,
        start_byte: node.start_byte(),
        end_byte: node.end_byte(),
        shapes: HashMap::new(),
        return_shape: None,
        return_items: None,
        tuple_params: HashMap::new(),
        size_params: Vec::new(),
        param_order: Vec::new(),
        all_params: Vec::new(),
        dimension_sites: Vec::new(),
    }];
    visit(node, text, &mut scopes, 0)?;
    Ok(scopes)
}

pub(crate) fn insert_identifiers(node: Node, text: &str, out: &mut HashSet<String>) {
    if node.kind() == "identifier" {
        if let Ok(name) = node.utf8_text(text.as_bytes()) {
            out.insert(name.to_string());
        }
        return;
    }
    for i in 0..node.named_child_count() {
        if let Some(child) = node.named_child(i as u32) {
            insert_identifiers(child, text, out);
        }
    }
}

pub(crate) fn insert_target_names(target: Node, text: &str, out: &mut HashSet<String>) {
    match target.kind() {
        "identifier" => insert_identifiers(target, text, out),
        "pattern_list" | "tuple_pattern" | "list_pattern" | "list_splat_pattern"
        | "parenthesized_expression" | "expression_list" | "tuple" | "list" => {
            for i in 0..target.named_child_count() {
                if let Some(child) = target.named_child(i as u32) {
                    insert_target_names(child, text, out);
                }
            }
        }
        _ => {}
    }
}

/// `a, b = A(), B()`: each name with its call, when the targets are distinct
/// names, each value is a call or a subscript, the counts are equal, and no value reads a
/// target (`a, b = f(b), g(a)` reads the old values).
pub(crate) fn tuple_bound_calls<'t>(left: Node<'t>, right: Node<'t>, text: &str) -> Option<Vec<(String, Node<'t>)>> {
    if !matches!(left.kind(), "pattern_list" | "tuple_pattern") || !matches!(right.kind(), "expression_list" | "tuple") {
        return None;
    }
    let items = |node: Node<'t>| -> Vec<Node<'t>> {
        let mut cursor = node.walk();
        node.named_children(&mut cursor).filter(|n| n.kind() != "comment").collect()
    };
    let (targets, values) = (items(left), items(right));
    let names: Vec<String> = targets
        .iter()
        .map(|t| if t.kind() == "identifier" { node_text(*t, text).ok() } else { None })
        .collect::<Option<_>>()?;
    let distinct: HashSet<&String> = names.iter().collect();
    let mut read = HashSet::new();
    for value in &values {
        insert_identifiers(*value, text, &mut read);
    }
    let fits = names.len() == values.len()
        && distinct.len() == names.len()
        && values.iter().all(|v| matches!(v.kind(), "call" | "subscript"))
        && !names.iter().any(|name| read.contains(name));
    fits.then(|| names.into_iter().zip(values).collect())
}

/// The names the `global` statements under `node` mention. The text finds the
/// keyword, and the tree confirms it, so the common file does not walk the tree.
pub(crate) fn collect_global_names(node: Node, text: &str, out: &mut HashSet<String>) {
    for statement in global_statements(node, text) {
        insert_identifiers(statement, text, out);
    }
}

fn global_statements<'t>(node: Node<'t>, text: &str) -> Vec<Node<'t>> {
    let start = node.start_byte();
    text[node.byte_range()]
        .match_indices("global")
        .filter_map(|(at, keyword)| {
            let word = node.descendant_for_byte_range(start + at, start + at + keyword.len());
            word.and_then(|w| w.parent()).filter(|p| p.kind() == "global_statement")
        })
        .collect()
}

/// The places where module code binds `name`, the wildcard imports, and with
/// `wraps` the rebindings `name = T(name)` apart from the places. A class or a
/// function body binds names of its own.
type Bindings = (Vec<usize>, Vec<usize>, Vec<(usize, SelfWrap)>);

fn module_bindings(root: Node, text: &str, name: &str, wraps: bool) -> Result<Bindings, String> {
    let mentions = |node: Node| {
        let mut names = HashSet::new();
        insert_identifiers(node, text, &mut names);
        names.contains(name)
    };
    let mut bindings = Vec::new();
    let mut wildcards = Vec::new();
    let mut self_wraps = Vec::new();
    // `import a.b` and `import a.c` both bind `a` to the package `a`.
    let mut package_at = None;
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        let bound = match n.kind() {
            "function_definition" | "class_definition" => {
                if n.child_by_field_name("name").is_some_and(|d| &text[d.byte_range()] == name) {
                    bindings.push(n.start_byte());
                }
                continue;
            }
            "lambda" => continue,
            "import_statement" | "import_from_statement" => {
                let mut cursor = n.walk();
                if n.named_children(&mut cursor).any(|c| c.kind() == "wildcard_import") {
                    wildcards.push(n.start_byte());
                } else if text[n.byte_range()].contains(name)
                    && let Some(path) = build_import_map(n, text)?.remove(name)
                {
                    if path.dots == 0 && path.module.is_empty() && path.name == name {
                        package_at = package_at.max(Some(n.start_byte()));
                    } else {
                        bindings.push(n.start_byte());
                    }
                }
                continue;
            }
            "delete_statement" | "case_pattern" | "type_alias_statement" => {
                if mentions(n) {
                    bindings.push(n.start_byte());
                }
                continue;
            }
            "assignment" | "augmented_assignment" | "for_statement" => {
                n.child_by_field_name("left").is_some_and(|left| {
                    let mut targets = HashSet::new();
                    insert_target_names(left, text, &mut targets);
                    targets.contains(name)
                })
            }
            "named_expression" | "as_pattern" => n
                .child_by_field_name("name")
                .or_else(|| n.child_by_field_name("alias"))
                .is_some_and(mentions),
            _ => false,
        };
        if let Some(wrap) = self_wrap(n, name, text).filter(|_| bound && wraps) {
            self_wraps.push((n.start_byte(), wrap));
        } else if bound {
            bindings.push(n.start_byte());
        }
        let mut cursor = n.walk();
        stack.extend(n.named_children(&mut cursor));
    }
    bindings.extend(package_at);
    Ok((bindings, wildcards, self_wraps))
}

/// Whether the module binds `name` anywhere, or names it in a `global`
/// statement. Wildcard imports are not read.
pub(crate) fn binds_name(root: Node, text: &str, name: &str) -> Result<bool, String> {
    if !module_bindings(root, text, name, false)?.0.is_empty() {
        return Ok(true);
    }
    let mut globals = HashSet::new();
    if text.contains("global") {
        collect_global_names(root, text, &mut globals);
    }
    Ok(globals.contains(name))
}

/// Whether the module binds `name` in one place only, with no `global`
/// statement for it and no wildcard import after the binding. With `wraps`,
/// a rebinding that keeps the signature (`keeps_signature`) is not a second
/// place.
fn bound_once(root: Node, text: &str, name: &str, wraps: bool) -> Result<bool, String> {
    let (bindings, wildcards, self_wraps) = module_bindings(root, text, name, wraps)?;
    let [binding] = bindings[..] else {
        return Ok(false);
    };
    if !self_wraps.is_empty() {
        let imports = ImportScopes::new(root, text)?;
        if !self_wraps.iter().all(|(at, wrap)| keeps_signature(wrap, imports.at(*at))) {
            return Ok(false);
        }
    }
    if wildcards.iter().any(|&wildcard| wildcard > binding) {
        return Ok(false);
    }
    let mut globals = HashSet::new();
    if text.contains("global") {
        collect_global_names(root, text, &mut globals);
    }
    Ok(!globals.contains(name))
}

/// The class, function, or import that `name` is at module level. `None` when
/// the module has no such statement directly in it, or binds the name again.
pub fn find_top_level_symbol(
    node: Node,
    text: &str,
    name: &str,
) -> Result<Option<PythonSymbol>, String> {
    const QUERY_STRING: &str = r#"
        (module (class_definition name: (_) @cls_def))
        (module (decorated_definition definition: (class_definition name: (_) @cls_def)))
        (module (function_definition name: (_) @fn_def))
        (module (decorated_definition definition: (function_definition name: (_) @fn_def)))
        (module (import_statement) @import)
        (module (import_from_statement) @import)
    "#;

    static QUERY: LazyLock<Query> = LazyLock::new(|| {
        Query::new(&tree_sitter_python::LANGUAGE.into(), QUERY_STRING).expect("static query")
    });
    let query = &*QUERY;
    let Some(class_idx) = query.capture_index_for_name("cls_def") else {
        return Err("Failed to find capture index for 'cls_def'".to_string());
    };

    let Some(fn_idx) = query.capture_index_for_name("fn_def") else {
        return Err("Failed to find capture index for 'fn_def'".to_string());
    };
    let Some(import_idx) = query.capture_index_for_name("import") else {
        return Err("Failed to find capture index for 'import'".to_string());
    };

    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(query, node, text.as_bytes());
    let mut found = None;

    // Decorators are ignored, the same as for a function of the open file.
    while let Some(match_) = matches.next() {
        for capture in match_.captures {
            if capture.index == class_idx || capture.index == fn_idx {
                if node_text(capture.node, text)? == name {
                    found = Some(if capture.index == class_idx {
                        PythonSymbol::Class { name: name.to_string() }
                    } else {
                        PythonSymbol::Function { name: name.to_string() }
                    });
                }
            } else if capture.index == import_idx
                && let Some(path) = build_import_map(capture.node, text)?.remove(name)
            {
                found = Some(PythonSymbol::Import {
                    name: name.to_string(),
                    path,
                });
            }
        }
    }

    match found {
        Some(symbol) if bound_once(node, text, name, !matches!(symbol, PythonSymbol::Class { .. }))? => {
            Ok(Some(symbol))
        }
        _ => Ok(None),
    }
}

pub fn build_import_map(node: Node, text: &str) -> Result<HashMap<String, ImportPath>, String> {
    let mut import_map = HashMap::new();
    visit_imports(node, text, |_, alias, path| {
        import_map.insert(alias, path);
    })?;
    Ok(import_map)
}

/// Calls `found` with a node of each import statement under `node`, the name
/// that it binds, and the path of the name.
pub(crate) fn visit_imports<'t>(
    node: Node<'t>,
    text: &str,
    mut found: impl FnMut(Node<'t>, String, ImportPath),
) -> Result<(), String> {
    fn plain_import_dotted_name_to_vec(
        dotted_name: &str,
    ) -> Result<(Vec<String>, String, String), String> {
        let parts: Vec<&str> = dotted_name.split(".").collect();
        let module: Vec<String> = parts[..parts.len() - 1]
            .iter()
            .map(|p| p.to_string())
            .collect();
        let Some(name) = parts.last() else {
            return Err("Failed to fetch the last part of the import path".to_string());
        };
        let Some(first) = parts.first() else {
            return Err("Empty import path".to_string());
        };
        Ok((module, name.to_string(), first.to_string()))
    }

    const QUERY_STRING: &str = r#"
        (import_statement name: (_) @import)
        (import_from_statement module_name: (_) @module_name name: (_) @name)
    "#;
    static QUERY: LazyLock<Query> = LazyLock::new(|| {
        Query::new(&tree_sitter_python::LANGUAGE.into(), QUERY_STRING).expect("static query")
    });
    let query = &*QUERY;

    let Some(import_statement_idx) = query.capture_index_for_name("import") else {
        return Err("Failed to capture index for name 'import'".to_string());
    };

    let Some(module_name_idx) = query.capture_index_for_name("module_name") else {
        return Err("Failed to capture index for name 'module_name'".to_string());
    };
    let Some(name_idx) = query.capture_index_for_name("name") else {
        return Err("Failed to capture index for name 'name'".to_string());
    };

    let mut cursor = QueryCursor::new();
    for statement in statements(node, &["import_statement", "import_from_statement"]) {
        let mut matches = cursor.matches(query, statement, text.as_bytes());
        while let Some(match_) = matches.next() {
            if match_.pattern_index == 0 {
                for capture in match_.captures {
                    if capture.index == import_statement_idx {
                        match capture.node.kind() {
                            // `import a.b.c` binds `a` to the top package.
                            "dotted_name" => {
                                let dotted_name = node_text(capture.node, text)?;
                                let (_, _, first) = plain_import_dotted_name_to_vec(&dotted_name)?;
                                found(
                                    capture.node,
                                    first.clone(),
                                    ImportPath {
                                        dots: 0,
                                        module: Vec::new(),
                                        name: first,
                                    },
                                );
                            }
                            "aliased_import" => {
                                let Some(name_child) = capture.node.child_by_field_name("name") else {
                                    return Err("aliased_import missing name".to_string());
                                };
                                let dotted_name = node_text(name_child, text)?;
                                let (module, name, _) = plain_import_dotted_name_to_vec(&dotted_name)?;

                                let Some(alias_node) = capture.node.child_by_field_name("alias") else {
                                    return Err("aliased_import missing alias".to_string());
                                };
                                let alias = node_text(alias_node, text)?;

                                found(
                                    capture.node,
                                    alias,
                                    ImportPath {
                                        dots: 0,
                                        module,
                                        name,
                                    },
                                );
                            }
                            _ => {}
                        }
                    }
                }
            } else if match_.pattern_index == 1 {
                let mut module: Vec<String> = Vec::new();
                let mut name = String::new();
                let mut alias = String::new();
                let mut dots = 0;
                for capture in match_.captures {
                    if capture.index == module_name_idx {
                        let n = capture.node;
                        match n.kind() {
                            "dotted_name" => {
                                let identifier =
                                    node_text(n, text)?;
                                module = identifier.split(".").map(|f| f.to_string()).collect();
                            }
                            "relative_import" => {
                                let mut child_cursor = n.walk();
                                for child in n.named_children(&mut child_cursor) {
                                    match child.kind() {
                                        "import_prefix" => {
                                            let prefix = node_text(child, text)?;
                                            dots = prefix.len();
                                        }
                                        "dotted_name" => {
                                            let dotted = node_text(child, text)?;
                                            module = dotted.split(".").map(|f| f.to_string()).collect();
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            _ => {}
                        }
                    } else if capture.index == name_idx {
                        let n = capture.node;
                        match n.kind() {
                            "dotted_name" => {
                                name = node_text(n, text)?;
                                alias = name.clone();
                            }
                            "aliased_import" => {
                                let Some(alias_child_node) = n.child_by_field_name("alias") else {
                                    return Err("aliased_import has no alias field".to_string());
                                };
                                alias = node_text(alias_child_node, text)?;

                                let Some(dotted_name_idx) = n.child_by_field_name("name") else {
                                    return Err("aliased_import has no name field".to_string());
                                };
                                let dotted_name = node_text(dotted_name_idx, text)?;
                                name = dotted_name;
                            }
                            _ => {}
                        }
                    }
                }

                found(match_.captures[0].node, alias, ImportPath { dots, module, name });
            }
        }
    }

    Ok(())
}

pub fn extract_calls(node: Node, text: &str) -> Result<Vec<CallInfo>, String> {
    let mut result: Vec<CallInfo> = Vec::new();
    const QUERY_STRING: &str = r#"
        (assignment
          left: (identifier) @var
          right: (call
            function: [
              (identifier) @fn_id
              (attribute) @fn_attr
            ]
          )
        ) @assignment
        (assignment
          left: [(pattern_list) (tuple_pattern)]
          right: [(expression_list) (tuple)]) @tuple
    "#;

    static QUERY: LazyLock<Query> = LazyLock::new(|| {
        Query::new(&tree_sitter_python::LANGUAGE.into(), QUERY_STRING).expect("static query")
    });
    let query = &*QUERY;

    let Some(var_idx) = query.capture_index_for_name("var") else {
        return Err("var not found".to_string());
    };

    let Some(fn_id_idx) = query.capture_index_for_name("fn_id") else {
        return Err("fn_id not found".to_string());
    };

    let Some(fn_attr_idx) = query.capture_index_for_name("fn_attr") else {
        return Err("fn_attr not found".to_string());
    };

    let Some(assignment_idx) = query.capture_index_for_name("assignment") else {
        return Err("assignment not found".to_string());
    };

    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(query, node, text.as_bytes());

    let mut tuples = false;
    while let Some(match_) = matches.next() {
        // `a, b = A(), B()`: each name with its call.
        if match_.pattern_index == 1 {
            let assignment = match_.captures[0].node;
            let (Some(left), Some(right)) = (assignment.child_by_field_name("left"), assignment.child_by_field_name("right"))
            else {
                continue;
            };
            for (variable, call) in tuple_bound_calls(left, right, text).unwrap_or_default() {
                let (Some(function), Some(arguments)) =
                    (call.child_by_field_name("function"), call.child_by_field_name("arguments"))
                else {
                    continue;
                };
                if matches!(function.kind(), "identifier" | "attribute") {
                    tuples = true;
                    result.push(CallInfo { variable, target: node_text(function, text)?, args_node_range: arguments.range() });
                }
            }
            continue;
        }
        let mut variable = String::new();
        let mut target = String::new();
        let mut args_node_range: Option<Range> = None;

        for capture in match_.captures {
            if capture.index == var_idx {
                variable = node_text(capture.node, text)?;
            } else if capture.index == assignment_idx {
                let Some(right_child_node) = capture.node.child_by_field_name("right") else {
                    return Err("right child not found".to_string());
                };

                let Some(arguments_node) = right_child_node.child_by_field_name("arguments") else {
                    return Err("arguments child not found".to_string());
                };
                args_node_range = Some(arguments_node.range());
            } else if capture.index == fn_id_idx || capture.index == fn_attr_idx {
                target = node_text(capture.node, text)?;
            }
        }

        let args_node_range = args_node_range.ok_or("args_node_range not found".to_string())?;
        result.push(CallInfo {
            variable,
            target,
            args_node_range,
        });
    }

    if tuples {
        result.sort_by_key(|call| call.args_node_range.start_byte);
    }

    Ok(result)
}

/// Like `extract_calls`, but for assignments whose LHS is `self.<attr>`
/// (e.g. `self.input_proj = eqx.nn.Linear(d_inner, dt_rank)` in an
/// `__init__`). `CallInfo::variable` is the bare attribute name
/// (`input_proj`). Used to resolve `self.<attr>` references to a layer.
pub fn extract_self_attr_calls(node: Node, text: &str) -> Result<Vec<CallInfo>, String> {
    let mut result: Vec<CallInfo> = Vec::new();
    const QUERY_STRING: &str = r#"
        (assignment
          left: (attribute
            object: (identifier) @obj
            attribute: (identifier) @attr)
          right: (call
            function: [
              (identifier) @fn_id
              (attribute) @fn_attr
            ]
          )
        ) @assignment
    "#;

    static QUERY: LazyLock<Query> = LazyLock::new(|| {
        Query::new(&tree_sitter_python::LANGUAGE.into(), QUERY_STRING).expect("static query")
    });
    let query = &*QUERY;

    let obj_idx = query.capture_index_for_name("obj").ok_or("obj not found")?;
    let attr_idx = query.capture_index_for_name("attr").ok_or("attr not found")?;
    let fn_id_idx = query.capture_index_for_name("fn_id").ok_or("fn_id not found")?;
    let fn_attr_idx = query.capture_index_for_name("fn_attr").ok_or("fn_attr not found")?;
    let assignment_idx = query
        .capture_index_for_name("assignment")
        .ok_or("assignment not found")?;

    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(query, node, text.as_bytes());

    while let Some(match_) = matches.next() {
        let mut is_self = false;
        let mut variable = String::new();
        let mut target = String::new();
        let mut args_node_range: Option<Range> = None;

        for capture in match_.captures {
            if capture.index == obj_idx {
                is_self = node_text(capture.node, text)? == "self";
            } else if capture.index == attr_idx {
                variable = node_text(capture.node, text)?;
            } else if capture.index == assignment_idx {
                let right = capture
                    .node
                    .child_by_field_name("right")
                    .ok_or("right child not found")?;
                let arguments = right
                    .child_by_field_name("arguments")
                    .ok_or("arguments child not found")?;
                args_node_range = Some(arguments.range());
            } else if capture.index == fn_id_idx || capture.index == fn_attr_idx {
                target = node_text(capture.node, text)?;
            }
        }

        if !is_self {
            continue;
        }
        let args_node_range = args_node_range.ok_or("args_node_range not found")?;
        result.push(CallInfo {
            variable,
            target,
            args_node_range,
        });
    }

    Ok(result)
}

/// The statements of `kinds` under `root`, nested ones included, in source
/// order. An expression holds no statement, so the walk leaves it out; text
/// that does not parse can hold one anywhere.
fn statements<'t>(root: Node<'t>, kinds: &[&str]) -> Vec<Node<'t>> {
    let mut found = Vec::new();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        let kind = node.kind();
        if kinds.contains(&kind) {
            found.push(node);
        }
        if matches!(kind, "expression_statement" | "return_statement" | "parameters" | "identifier" | "comment") && !node.has_error() {
            continue;
        }
        let from = stack.len();
        stack.extend(node.named_children(&mut node.walk()));
        stack[from..].reverse();
    }
    found
}

/// Byte ranges of every `class_definition` in the tree. Shared with
/// `layers.rs`.
pub(crate) fn class_ranges(node: Node) -> Vec<(usize, usize)> {
    statements(node, &["class_definition"]).iter().map(|class| (class.start_byte(), class.end_byte())).collect()
}

/// Innermost class range containing `byte`; whole file if none. Shared with
/// `layers.rs`.
pub(crate) fn enclosing_class_range(classes: &[(usize, usize)], byte: usize) -> (usize, usize) {
    classes
        .iter()
        .filter(|(s, e)| *s <= byte && byte < *e)
        .min_by_key(|(s, e)| e - s)
        .copied()
        .unwrap_or((0, usize::MAX))
}

/// One class with its linearized method resolution order (itself first).
#[derive(Debug, PartialEq)]
struct ClassMro {
    range: (usize, usize),
    /// Every base in the MRO is defined in the file.
    closed: bool,
    /// Annotated names declared directly in the class body (`features: int`),
    /// in order: the fields of a dataclass-style module. Not `ClassVar`s.
    fields: Vec<String>,
    /// Names the class body binds with anything but a `def`.
    attrs: Vec<String>,
    /// Ranges of the class and its resolved bases in Python MRO order. It
    /// stops before the first base the file does not define, since that base
    /// could supply the attribute instead.
    mro: Vec<(usize, usize)>,
    /// `mro` that continues past the bases the file does not define.
    known_mro: Vec<(usize, usize)>,
    /// The classes of the file with this class in their `known_mro`.
    subclasses: Vec<usize>,
}

/// Same-file class hierarchy, built once per analysis, to resolve
/// `self.<attr>` through own class first, then bases in MRO order.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct ClassHierarchy {
    classes: Vec<ClassMro>,
    /// Range of each class whose name the file defines exactly once.
    named: HashMap<String, (usize, usize)>,
}

/// What `ClassHierarchy` reads from one `class_definition`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ClassSummary {
    pub(crate) name: Option<String>,
    pub(crate) range: (usize, usize),
    pub(crate) bases: Vec<BaseSummary>,
    pub(crate) fields: Vec<String>,
    pub(crate) attrs: Vec<String>,
}

/// One entry of the superclass list, by the kind of its node.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum BaseSummary {
    Identifier(String),
    Attribute(String),
    Other(String),
}

impl ClassSummary {
    /// Every `class_definition` under `root`, nested ones included, in
    /// source order.
    pub(crate) fn collect(root: Node, text: &str) -> Vec<Self> {
        statements(root, &["class_definition"]).into_iter().map(|class| Self::of(class, text)).collect()
    }

    fn of(class: Node, text: &str) -> Self {
        let mut bases = Vec::new();
        if let Some(args) = class.child_by_field_name("superclasses") {
            let mut cur = args.walk();
            for b in args.named_children(&mut cur) {
                let Ok(t) = b.utf8_text(text.as_bytes()) else {
                    continue;
                };
                match b.kind() {
                    "comment" | "keyword_argument" => {}
                    "identifier" => bases.push(BaseSummary::Identifier(t.to_string())),
                    "attribute" => bases.push(BaseSummary::Attribute(t.to_string())),
                    _ => bases.push(BaseSummary::Other(t.to_string())),
                }
            }
        }
        Self {
            name: class
                .child_by_field_name("name")
                .and_then(|x| x.utf8_text(text.as_bytes()).ok())
                .map(str::to_string),
            range: (class.start_byte(), class.end_byte()),
            bases,
            fields: class_body_fields(class, text),
            attrs: class_body_attrs(class, text),
        }
    }
}

impl ClassHierarchy {
    pub(crate) fn new(root: Node, text: &str) -> Self {
        Self::from_summaries(&ClassSummary::collect(root, text), &module_binds(root, text))
    }

    /// `module_binds` are the bindings of the module names. A binding with
    /// `hides_class` means that the name is not a class of the file.
    pub(crate) fn from_summaries(summaries: &[ClassSummary], module_binds: &[ModuleBind]) -> Self {
        let n = summaries.len();
        // `None` marks a name defined more than once: ambiguous, so opaque.
        let mut by_name: HashMap<&str, Option<usize>> = HashMap::new();
        for (i, c) in summaries.iter().enumerate() {
            if let Some(name) = c.name.as_deref() {
                by_name
                    .entry(name)
                    .and_modify(|v| *v = None)
                    .or_insert(Some(i));
            }
        }
        for bind in module_binds.iter().filter(|bind| bind.hides_class) {
            if let Some(class) = by_name.get_mut(bind.name.as_str()) {
                *class = None;
            }
        }
        // Ids `>= n` stand for bases the file does not define, one per name.
        let mut opaque: HashMap<&str, usize> = HashMap::new();
        let mut bases: Vec<Vec<usize>> = Vec::with_capacity(n);
        for c in summaries {
            let mut list = Vec::new();
            for b in &c.bases {
                match b {
                    BaseSummary::Identifier(t) => match by_name.get(t.as_str()) {
                        Some(Some(i)) => list.push(*i),
                        None if matches!(t.as_str(), "object" | "Module" | "ABC") => {}
                        _ => {
                            let next = n + opaque.len();
                            list.push(*opaque.entry(t).or_insert(next));
                        }
                    },
                    BaseSummary::Attribute(t) if t.ends_with(".Module") || t.ends_with(".ABC") => {}
                    BaseSummary::Attribute(t) | BaseSummary::Other(t) => {
                        let next = n + opaque.len();
                        list.push(*opaque.entry(t).or_insert(next));
                    }
                }
            }
            bases.push(list);
        }

        let mut memo: Vec<Option<Vec<usize>>> = vec![None; n];
        let mut visiting = vec![false; n];
        let mut classes: Vec<ClassMro> = (0..n)
            .map(|i| {
                let lin = linearize(i, n, &bases, &mut memo, &mut visiting);
                ClassMro {
                    range: summaries[i].range,
                    closed: lin.iter().all(|&j| j < n),
                    fields: summaries[i].fields.clone(),
                    attrs: summaries[i].attrs.clone(),
                    mro: lin
                        .iter()
                        .take_while(|&&j| j < n)
                        .map(|&j| summaries[j].range)
                        .collect(),
                    known_mro: lin
                        .iter()
                        .filter(|&&j| j < n)
                        .map(|&j| summaries[j].range)
                        .collect(),
                    subclasses: Vec::new(),
                }
            })
            .collect();
        let index: HashMap<(usize, usize), usize> =
            summaries.iter().enumerate().map(|(i, c)| (c.range, i)).collect();
        let edges: Vec<(usize, usize)> = classes
            .iter()
            .enumerate()
            .flat_map(|(sub, c)| c.known_mro[1..].iter().map(move |b| (b, sub)))
            .map(|(base, sub)| (index[base], sub))
            .collect();
        for (base, sub) in edges {
            classes[base].subclasses.push(sub);
        }
        let named = by_name
            .into_iter()
            .filter_map(|(name, i)| Some((name.to_string(), summaries[i?].range)))
            .collect();
        Self { classes, named }
    }

    /// The class the file defines under `name`, unless the name is defined twice.
    pub(crate) fn class_named(&self, name: &str) -> Option<(usize, usize)> {
        self.named.get(name).copied()
    }

    /// Ranges of the class and its resolved bases in MRO order, stopping
    /// before the first base the file does not define.
    pub(crate) fn mro(&self, class: (usize, usize)) -> &[(usize, usize)] {
        self.classes
            .iter()
            .find(|c| c.range == class)
            .map_or(&[], |c| &c.mro)
    }

    /// The range of each class of the file.
    pub(crate) fn ranges(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.classes.iter().map(|c| c.range)
    }

    /// Annotated fields declared in the body of `class` itself.
    pub(crate) fn fields(&self, class: (usize, usize)) -> &[String] {
        self.classes
            .iter()
            .find(|c| c.range == class)
            .map_or(&[], |c| &c.fields)
    }

    /// Whether `mro` lists every base: none is undefined or in a cycle.
    pub(crate) fn mro_is_closed(&self, class: (usize, usize)) -> bool {
        self.classes.iter().any(|c| c.range == class && c.closed)
    }

    /// Whether the body of `class` binds `name` with anything but a `def`.
    pub(crate) fn binds_attr(&self, class: (usize, usize), name: &str) -> bool {
        self.classes
            .iter()
            .any(|c| c.range == class && c.attrs.iter().any(|a| a == name))
    }

    /// What `self.<name>` means in a method of `class`, or `super().<name>`
    /// when `after_class`: the value `lookup` gives for the first class in MRO
    /// order for which it gives one. `lookup` gives `Some(None)` for a class
    /// that binds the name to something that is not a method.
    ///
    /// The receiver can be an instance of any subclass, so each subclass of
    /// the file must give the same answer, or there is none.
    pub(crate) fn resolve_method<T: Copy + PartialEq>(
        &self,
        class: (usize, usize),
        after_class: bool,
        lookup: impl Fn((usize, usize)) -> Option<Option<T>>,
    ) -> Option<T> {
        let first = |order: &[(usize, usize)]| {
            let start = if after_class {
                order.iter().position(|&c| c == class)? + 1
            } else {
                0
            };
            order[start..].iter().find_map(|&c| lookup(c))
        };
        let own = self.classes.iter().find(|c| c.range == class)?;
        let found = first(&own.mro)??;
        own.subclasses
            .iter()
            .all(|&s| first(&self.classes[s].known_mro) == Some(Some(found)))
            .then_some(found)
    }

    /// The value that `lookup` gives for `class`, then for each subclass of the
    /// file, as `resolve_method` finds it. `None` when one has no value.
    pub(crate) fn resolve_each<T>(
        &self,
        class: (usize, usize),
        lookup: impl Fn((usize, usize)) -> Option<Option<T>>,
    ) -> Option<Vec<T>> {
        let own = self.classes.iter().find(|c| c.range == class)?;
        std::iter::once(&own.mro)
            .chain(own.subclasses.iter().map(|&s| &self.classes[s].known_mro))
            .map(|order| order.iter().find_map(|&c| lookup(c))?)
            .collect()
    }

    /// The classes an instance whose methods include those of `class` can
    /// take an attribute from: `class`, its subclasses, and all their bases.
    pub(crate) fn family(&self, class: (usize, usize)) -> Vec<(usize, usize)> {
        let Some(own) = self.classes.iter().find(|c| c.range == class) else {
            return vec![class];
        };
        let mut family = own.mro.clone();
        for &sub in &own.subclasses {
            family.extend_from_slice(&self.classes[sub].known_mro);
        }
        family.sort_unstable();
        family.dedup();
        family
    }

    /// Test helper: classes with no bases.
    #[cfg(test)]
    pub(crate) fn standalone(ranges: &[(usize, usize)]) -> Self {
        Self {
            classes: ranges
                .iter()
                .map(|&r| ClassMro {
                    range: r,
                    closed: true,
                    fields: Vec::new(),
                    attrs: Vec::new(),
                    mro: vec![r],
                    known_mro: vec![r],
                    subclasses: Vec::new(),
                })
                .collect(),
            named: HashMap::new(),
        }
    }

    /// Whether a class of the file has `class` as a base.
    pub(crate) fn has_subclass(&self, class: (usize, usize)) -> bool {
        self.classes.iter().any(|c| c.range == class && !c.subclasses.is_empty())
    }

    /// Range of the innermost class with `byte`; the whole file if none.
    pub(crate) fn class_at(&self, byte: usize) -> (usize, usize) {
        self.classes
            .iter()
            .map(|c| c.range)
            .filter(|r| r.0 <= byte && byte < r.1)
            .min_by_key(|r| r.1 - r.0)
            .unwrap_or((0, usize::MAX))
    }

    /// First entry defined by the class enclosing `byte` or, failing that, by
    /// its bases in MRO order. Outside every class only whole-file entries
    /// match. Never picks an unrelated class.
    pub(crate) fn resolve<'a, T>(
        &self,
        entries: &'a [T],
        byte: usize,
        range: impl Fn(&T) -> (usize, usize),
    ) -> Option<&'a T> {
        let own = self
            .classes
            .iter()
            .filter(|c| c.range.0 <= byte && byte < c.range.1)
            .min_by_key(|c| c.range.1 - c.range.0);
        match own {
            Some(c) => c
                .mro
                .iter()
                .find_map(|r| entries.iter().find(|e| range(e) == *r)),
            None => entries.iter().find(|e| range(e) == (0, usize::MAX)),
        }
    }
}

fn class_body_fields(class: Node, text: &str) -> Vec<String> {
    let Some(body) = class.child_by_field_name("body") else {
        return Vec::new();
    };
    let mut fields = Vec::new();
    for i in 0..body.named_child_count() {
        let Some(stmt) = body.named_child(i as u32) else {
            continue;
        };
        let Some(assign) = stmt.named_child(0).filter(|a| {
            stmt.kind() == "expression_statement" && a.kind() == "assignment"
        }) else {
            continue;
        };
        let (Some(name), Some(ty)) = (
            assign.child_by_field_name("left").filter(|n| n.kind() == "identifier"),
            assign.child_by_field_name("type"),
        ) else {
            continue;
        };
        let (Ok(name), Ok(ty)) = (name.utf8_text(text.as_bytes()), ty.utf8_text(text.as_bytes()))
        else {
            continue;
        };
        if !ty.starts_with("ClassVar") && !ty.starts_with("typing.ClassVar") {
            fields.push(name.to_string());
        }
    }
    fields
}

/// Names a class body binds, not entering a `def` or a lambda: `def` names
/// are not here, a nested class is. A target like `a[i]` also gives `a`.
fn class_body_attrs(class: Node, text: &str) -> Vec<String> {
    let mut attrs = Vec::new();
    if let Some(body) = class.child_by_field_name("body") {
        scope_binds(body, false, |name, _, _| attrs.extend(name.utf8_text(text.as_bytes()).ok().map(str::to_string)));
    }
    attrs
}

/// A binding of a module name.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ModuleBind {
    pub(crate) name: String,
    /// Module code at or after this byte reads the new value.
    pub(crate) at: usize,
    /// The name is not a class of the file after this binding. `class` does
    /// not hide a class here: `ClassHierarchy` counts the definitions.
    pub(crate) hides_class: bool,
    /// The name is not an import after this binding.
    pub(crate) hides_import: bool,
    /// The binding has the form `name = callee(name)`.
    pub(crate) wrap: Option<SelfWrap>,
}

/// The call in `name = callee(name, keyword=value, ...)`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SelfWrap {
    pub(crate) callee: String,
    pub(crate) keywords: bool,
}

/// The call of `statement` when it wraps `name` in itself.
fn self_wrap(statement: Node, name: &str, text: &str) -> Option<SelfWrap> {
    let left = statement.child_by_field_name("left")?;
    if statement.kind() != "assignment" || left.kind() != "identifier" || &text[left.byte_range()] != name {
        return None;
    }
    let call = statement.child_by_field_name("right").filter(|right| right.kind() == "call")?;
    let callee = call.child_by_field_name("function")?;
    let args = call.child_by_field_name("arguments").filter(|args| args.kind() == "argument_list")?;
    let mut cursor = args.walk();
    let mut args = args.named_children(&mut cursor).filter(|arg| arg.kind() != "comment");
    args.next().filter(|first| first.kind() == "identifier" && &text[first.byte_range()] == name)?;
    let rest: Vec<Node> = args.collect();
    rest.iter().all(|arg| arg.kind() == "keyword_argument").then(|| SelfWrap {
        callee: text[callee.byte_range()].to_string(),
        keywords: !rest.is_empty(),
    })
}

/// Whether every binding of `name` in the scope under `body`, other than a
/// `def`, wraps it in a call that keeps the signature.
pub(crate) fn only_wrapped(body: Node, name: &str, text: &str, imports: &ImportScopes) -> bool {
    let mut only = true;
    scope_binds(body, false, |found, statement, _| {
        if &text[found.byte_range()] == name {
            only &= (statement.kind() == "assignment" && !is_target(found, statement, text))
                || self_wrap(statement, name, text)
                    .is_some_and(|wrap| keeps_signature(&wrap, imports.at(statement.start_byte())));
        }
    });
    only
}

/// What is around a statement. `Node::parent` is too slow for each binding of
/// a module, so the walk carries this down.
#[derive(Clone, Copy, Default)]
struct Around {
    /// The start of the outermost loop. The next iteration reads a value that
    /// the loop binds, above the binding too.
    looped: Option<usize>,
    handler: bool,
}

/// Whether `name` is a target of `statement`. `k.seed = 1` or `k[0] = 1` keeps
/// the import `k`, and `with k.f() as e` reads it.
fn is_target(name: Node, statement: Node, text: &str) -> bool {
    let target = match statement.kind() {
        "import_statement" | "import_from_statement" => return false,
        "assignment" | "augmented_assignment" | "for_statement" => statement.child_by_field_name("left"),
        "as_pattern" => statement.child_by_field_name("alias"),
        "named_expression" => statement.child_by_field_name("name"),
        "delete_statement" => statement.named_child(0),
        "with_item" => return false,
        _ => return true,
    };
    let mut targets = HashSet::new();
    if let Some(target) = target.and_then(|t| if t.kind() == "as_pattern_target" { t.named_child(0) } else { Some(t) }) {
        insert_target_names(target, text, &mut targets);
    }
    targets.contains(&text[name.byte_range()])
}

/// A file that writes `k = None` in an `except` clause keeps the import: if
/// the clause runs, every use of `k` as a module raises.
fn module_bind(name: Node, statement: Node, around: Around, text: &str) -> ModuleBind {
    let none = statement.child_by_field_name("right").is_some_and(|right| right.kind() == "none");
    ModuleBind {
        name: text[name.byte_range()].to_string(),
        at: around.looped.unwrap_or(statement.end_byte()),
        hides_class: statement.kind() != "class_definition",
        hides_import: is_target(name, statement, text) && !(around.handler && none),
        wrap: self_wrap(statement, &text[name.byte_range()], text),
    }
}

/// The bindings of module names under `node`: the module statements, and the
/// statements in a function or a class that a `global` statement sends there.
/// Such a binding counts from the `global` statement on.
pub(crate) fn module_binds(node: Node, text: &str) -> Vec<ModuleBind> {
    let mut binds = Vec::new();
    scope_binds(node, true, |name, statement, around| binds.push(module_bind(name, statement, around, text)));
    for global in global_statements(node, text) {
        let mut at = global.end_byte();
        let mut owner = None;
        let mut up = global.parent();
        while let Some(n) = up {
            match n.kind() {
                "function_definition" | "class_definition" => owner = owner.or(Some(n)),
                "for_statement" | "while_statement" => at = n.start_byte(),
                _ => {}
            }
            up = n.parent();
        }
        let Some(body) = owner.and_then(|owner| owner.child_by_field_name("body")) else {
            continue;
        };
        let mut names = HashSet::new();
        insert_identifiers(global, text, &mut names);
        scope_binds(body, true, |name, statement, around| {
            if names.contains(&text[name.byte_range()]) {
                let bind = module_bind(name, statement, around, text);
                binds.push(ModuleBind { at, hides_class: true, wrap: None, ..bind });
            }
        });
    }
    binds
}

/// Gives each identifier that a statement of the scope under `node` binds, with
/// the statement. The walk does not enter a `def`, a `class`, or a lambda.
/// `module` also gives `def` names, which are not attributes of a class.
fn scope_binds<'t>(node: Node<'t>, module: bool, mut found: impl FnMut(Node<'t>, Node<'t>, Around)) {
    fn identifiers<'t>(
        node: Node<'t>,
        statement: Node<'t>,
        around: Around,
        found: &mut impl FnMut(Node<'t>, Node<'t>, Around),
    ) {
        if node.kind() == "identifier" {
            found(node, statement, around);
        }
        let mut cursor = node.walk();
        for child in node.named_children(&mut cursor) {
            identifiers(child, statement, around, found);
        }
    }
    let mut stack = vec![(node, Around::default())];
    while let Some((n, mut around)) = stack.pop() {
        match n.kind() {
            "for_statement" | "while_statement" => {
                around.looped.get_or_insert(n.start_byte());
            }
            "except_clause" | "except_group_clause" => around.handler = true,
            _ => {}
        }
        match n.kind() {
            "lambda" => continue,
            "function_definition" | "class_definition" => {
                if let Some(name) = n.child_by_field_name("name").filter(|_| module || n.kind() == "class_definition") {
                    identifiers(name, n, around, &mut found);
                }
                continue;
            }
            "assignment" | "augmented_assignment" | "for_statement" => {
                if let Some(left) = n.child_by_field_name("left") {
                    identifiers(left, n, around, &mut found);
                }
            }
            "import_statement" | "import_from_statement" | "with_item" | "as_pattern"
            | "named_expression" | "delete_statement" | "case_pattern"
            | "type_alias_statement" => identifiers(n, n, around, &mut found),
            _ => {}
        }
        let mut cursor = n.walk();
        stack.extend(n.named_children(&mut cursor).map(|child| (child, around)));
    }
}

/// C3 linearization of class `i`. A failed merge or an inheritance cycle
/// ends the list with `usize::MAX`, which callers treat as an unknown base.
fn linearize(
    i: usize,
    n: usize,
    bases: &[Vec<usize>],
    memo: &mut [Option<Vec<usize>>],
    visiting: &mut [bool],
) -> Vec<usize> {
    if i >= n {
        return vec![i];
    }
    if let Some(done) = &memo[i] {
        return done.clone();
    }
    if visiting[i] {
        return vec![usize::MAX];
    }
    visiting[i] = true;
    let mut seqs: Vec<Vec<usize>> = bases[i]
        .iter()
        .map(|&b| linearize(b, n, bases, memo, visiting))
        .collect();
    seqs.push(bases[i].clone());
    let mut out = vec![i];
    loop {
        seqs.retain(|s| !s.is_empty());
        if seqs.is_empty() {
            break;
        }
        let pick = seqs
            .iter()
            .map(|s| s[0])
            .find(|h| !seqs.iter().any(|s| s[1..].contains(h)));
        let Some(h) = pick else {
            out.push(usize::MAX);
            break;
        };
        out.push(h);
        for s in &mut seqs {
            if s[0] == h {
                s.remove(0);
            }
        }
    }
    visiting[i] = false;
    memo[i] = Some(out.clone());
    out
}

/// Like `extract_self_attr_aliases`, but each binding keeps the byte range of
/// its enclosing `class_definition` (issue: the alias map was file-global,
/// so same-named `self.<attr>` aliases in different classes collided
/// last-wins), as `extract_self_attr_layers_by_class` in `layers.rs` does.
/// Lookup goes through `ClassHierarchy::resolve` (own class, then bases).
#[cfg(test)]
pub fn extract_self_attr_aliases_by_class(
    node: Node,
    text: &str,
) -> Result<HashMap<String, Vec<ScopedSelfAttrAlias>>, String> {
    Ok(self_attr_aliases_from_writes(
        &extract_self_attr_writes(node, text),
        text,
    ))
}

/// One write to a `self.<attr>` field, with the range of the class it sits in
/// (the whole file outside every class).
pub(crate) struct SelfAttrWrite<'t> {
    pub(crate) attr: String,
    pub(crate) class: (usize, usize),
    /// Right-hand side of a plain `self.<attr> = value`. `None` for a write
    /// whose value is not tracked: a tuple target, an augmented assignment, or
    /// a `for` or `with` target.
    pub(crate) value: Option<Node<'t>>,
}

/// Every `self.<attr>` write in the file, in source order.
pub(crate) fn extract_self_attr_writes<'t>(node: Node<'t>, text: &str) -> Vec<SelfAttrWrite<'t>> {
    const QUERY_STRING: &str = r#"
        (assignment
          left: (attribute object: (identifier) @obj attribute: (identifier) @attr)
          right: (_) @val)
        (augmented_assignment
          left: (attribute object: (identifier) @obj attribute: (identifier) @attr))
        (assignment
          left: [(pattern_list (attribute object: (identifier) @obj attribute: (identifier) @attr))
                 (tuple_pattern (attribute object: (identifier) @obj attribute: (identifier) @attr))
                 (list_pattern (attribute object: (identifier) @obj attribute: (identifier) @attr))])
        (for_statement
          left: [(attribute object: (identifier) @obj attribute: (identifier) @attr)
                 (pattern_list (attribute object: (identifier) @obj attribute: (identifier) @attr))
                 (tuple_pattern (attribute object: (identifier) @obj attribute: (identifier) @attr))
                 (list_pattern (attribute object: (identifier) @obj attribute: (identifier) @attr))])
        (as_pattern_target (attribute object: (identifier) @obj attribute: (identifier) @attr))
        (as_pattern_target (tuple (attribute object: (identifier) @obj attribute: (identifier) @attr)))
        (as_pattern_target (list (attribute object: (identifier) @obj attribute: (identifier) @attr)))
    "#;

    static QUERY: LazyLock<Query> = LazyLock::new(|| {
        Query::new(&tree_sitter_python::LANGUAGE.into(), QUERY_STRING).expect("static query")
    });
    let query = &*QUERY;
    let (Some(obj_idx), Some(attr_idx), Some(val_idx)) = (
        query.capture_index_for_name("obj"),
        query.capture_index_for_name("attr"),
        query.capture_index_for_name("val"),
    ) else {
        return Vec::new();
    };

    let mut writes = Vec::new();
    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(query, node, text.as_bytes());
    while let Some(m) = matches.next() {
        let mut is_self = false;
        let mut attr = None;
        let mut value = None;
        for capture in m.captures {
            if capture.index == obj_idx {
                is_self = capture.node.utf8_text(text.as_bytes()) == Ok("self");
            } else if capture.index == attr_idx {
                attr = Some(capture.node);
            } else if capture.index == val_idx {
                value = Some(capture.node);
            }
        }
        let Some(attr) = attr.filter(|_| is_self) else {
            continue;
        };
        let Ok(name) = attr.utf8_text(text.as_bytes()) else {
            continue;
        };
        let mut class = (0, usize::MAX);
        let mut up = attr.parent();
        while let Some(ancestor) = up {
            if ancestor.kind() == "class_definition" {
                class = (ancestor.start_byte(), ancestor.end_byte());
                break;
            }
            up = ancestor.parent();
        }
        writes.push(SelfAttrWrite {
            attr: name.to_string(),
            class,
            value,
        });
    }
    writes
}

/// The `self.<attr> = <ident>` writes among `writes`, keyed by attribute.
pub(crate) fn self_attr_aliases_from_writes(
    writes: &[SelfAttrWrite],
    text: &str,
) -> HashMap<String, Vec<ScopedSelfAttrAlias>> {
    let mut aliases: HashMap<String, Vec<ScopedSelfAttrAlias>> = HashMap::new();
    for write in writes {
        let Some(value) = write.value.filter(|v| v.kind() == "identifier") else {
            continue;
        };
        let Ok(value) = value.utf8_text(text.as_bytes()) else {
            continue;
        };
        aliases
            .entry(write.attr.clone())
            .or_default()
            .push(ScopedSelfAttrAlias {
                class_start: write.class.0,
                class_end: write.class.1,
                value: value.to_string(),
            });
    }
    aliases
}

/// A class field `dim: int` that no method writes is the name of a size:
/// `self.dim` is `dim`, like after `self.dim = dim` (flax and dataclass
/// modules have no `__init__`).
pub(crate) fn add_int_field_aliases(
    root: Node,
    text: &str,
    writes: &[SelfAttrWrite],
    aliases: &mut HashMap<String, Vec<ScopedSelfAttrAlias>>,
) {
    for class in statements(root, &["class_definition"]) {
        let range = (class.start_byte(), class.end_byte());
        let Some(body) = class.child_by_field_name("body") else {
            continue;
        };
        for statement in body.named_children(&mut body.walk()).filter(|statement| statement.kind() == "expression_statement") {
            for assignment in statement.named_children(&mut statement.walk()).filter(|child| child.kind() == "assignment") {
                let field = |name: &str| assignment.child_by_field_name(name);
                let Some((left, kind)) = field("left").filter(|left| left.kind() == "identifier").zip(field("type")) else {
                    continue;
                };
                let name = &text[left.byte_range()];
                if &text[kind.byte_range()] != "int" || writes.iter().any(|write| write.class == range && write.attr == name) {
                    continue;
                }
                aliases.entry(name.to_string()).or_default().push(ScopedSelfAttrAlias {
                    class_start: range.0,
                    class_end: range.1,
                    value: name.to_string(),
                });
            }
        }
    }
}

#[cfg(test)]
mod class_structure_tests {
    use super::*;
    use tree_sitter::Parser;

    fn parse(code: &str) -> tree_sitter::Tree {
        let mut parser = Parser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .unwrap();
        parser.parse(code, None).unwrap()
    }

    #[test]
    fn hierarchy_reports_fields_in_order_without_class_vars() {
        let code = "class A:\n    x: int\n    LIMIT: ClassVar[int] = 3\n    y: float = 1.0\n    z = 2\n    def m(self):\n        w: int = 1\n";
        let tree = parse(code);
        let h = ClassHierarchy::new(tree.root_node(), code);
        let class = h.class_named("A").unwrap();
        assert_eq!(h.fields(class), ["x".to_string(), "y".to_string()]);
    }

    #[test]
    fn hierarchy_names_only_classes_defined_once() {
        let code = "class A:\n    pass\nclass B(A):\n    pass\ndef f():\n    class A:\n        pass\n";
        let tree = parse(code);
        let h = ClassHierarchy::new(tree.root_node(), code);
        assert!(h.class_named("A").is_none());
        let b = h.class_named("B").unwrap();
        // The ambiguous base is opaque: the MRO stops before it.
        assert_eq!(h.mro(b).len(), 1);
        assert!(!h.mro_is_closed(b));
    }

    #[test]
    fn hierarchy_marks_an_undefined_base_as_open() {
        let code = "class B(Missing):\n    pass\nclass C(nn.Module):\n    pass\n";
        let tree = parse(code);
        let h = ClassHierarchy::new(tree.root_node(), code);
        assert!(!h.mro_is_closed(h.class_named("B").unwrap()));
        assert!(h.mro_is_closed(h.class_named("C").unwrap()));
    }

    #[test]
    fn self_attr_writes_cover_plain_tuple_and_augmented_targets() {
        let code = "class A:\n    def __init__(self, d):\n        self.a = Block(d)\n        self.b, self.c = 1, 2\n        self.n += 1\n        other.x = 1\n\nself.top = 1\n";
        let tree = parse(code);
        let writes = extract_self_attr_writes(tree.root_node(), code);
        let seen: Vec<(&str, bool, bool)> = writes
            .iter()
            .map(|w| (w.attr.as_str(), w.value.is_some(), w.class == (0, usize::MAX)))
            .collect();
        assert_eq!(
            seen,
            [
                ("a", true, false),
                ("b", false, false),
                ("c", false, false),
                ("n", false, false),
                ("top", true, true),
            ]
        );
    }
}

#[cfg(test)]
mod self_attr_alias_tests {
    use super::*;
    use tree_sitter::Parser;

    fn parse(code: &str) -> tree_sitter::Tree {
        let mut parser = Parser::new();
        let language = tree_sitter_python::LANGUAGE;
        parser.set_language(&language.into()).unwrap();
        parser.parse(code, None).unwrap()
    }

    #[test]
    fn test_by_class_keeps_each_class_own_range() {
        let code = "class A:\n    def __init__(self):\n        self.rank = dt_rank\n\nclass B:\n    def __init__(self):\n        self.rank = other_rank\n";
        let tree = parse(code);

        let by_class = extract_self_attr_aliases_by_class(tree.root_node(), code).unwrap();

        let entries = by_class.get("rank").expect("rank alias recorded");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].value, "dt_rank");
        assert_eq!(entries[1].value, "other_rank");
        // Each entry's class range is disjoint (class A's range ends where
        // class B's starts, or earlier).
        assert!(entries[0].class_end <= entries[1].class_start);
    }

    #[test]
    fn test_no_aliases_returns_empty_map() {
        let code = "class A:\n    def __init__(self):\n        self.linear = Linear(3, 5)\n";
        let tree = parse(code);

        let by_class = extract_self_attr_aliases_by_class(tree.root_node(), code).unwrap();

        assert!(by_class.is_empty());
    }
}

#[cfg(test)]
mod call_argument_tests {
    use super::*;
    use tree_sitter::Parser;

    fn parse_args(code: &str) -> (tree_sitter::Tree, String) {
        let wrapped = format!("x = f({code})");
        let mut parser = Parser::new();
        let language = tree_sitter_python::LANGUAGE;
        parser.set_language(&language.into()).unwrap();
        let tree = parser.parse(&wrapped, None).unwrap();
        (tree, wrapped)
    }

    fn args_node<'tree>(tree: &'tree tree_sitter::Tree, text: &str) -> Node<'tree> {
        let root = tree.root_node();
        let call = root
            .descendant_for_byte_range(text.find("f(").unwrap(), text.len())
            .unwrap();
        call.child_by_field_name("arguments").unwrap()
    }

    fn sig(owner: Option<&str>, params: &[&str]) -> PythonCallableSignature {
        PythonCallableSignature {
            owner: owner.map(|s| s.to_string()),
            name: "f".to_string(),
            params: params.iter().map(|p| p.to_string()).collect(),
        }
    }

    #[test]
    fn test_extracts_positional_arguments() {
        let (tree, text) = parse_args("x, y + 1");
        let args = extract_call_arguments(args_node(&tree, &text), &text).unwrap();

        assert_eq!(
            args,
            vec![
                CallArgument::Positional {
                    value: "x".to_string()
                },
                CallArgument::Positional {
                    value: "y + 1".to_string()
                }
            ]
        );
    }

    #[test]
    fn test_extracts_keyword_arguments() {
        let (tree, text) = parse_args("in_features=3, out_features=features");
        let args = extract_call_arguments(args_node(&tree, &text), &text).unwrap();

        assert_eq!(
            args,
            vec![
                CallArgument::Keyword {
                    name: "in_features".to_string(),
                    value: "3".to_string()
                },
                CallArgument::Keyword {
                    name: "out_features".to_string(),
                    value: "features".to_string()
                }
            ]
        );
    }

    #[test]
    fn test_binds_function_positional_and_keyword_arguments() {
        let signature = sig(None, &["x", "axis", "keepdims"]);
        let args = vec![
            CallArgument::Positional {
                value: "arr".to_string(),
            },
            CallArgument::Keyword {
                name: "keepdims".to_string(),
                value: "True".to_string(),
            },
        ];

        let bindings = bind_call_arguments(&signature, &args).unwrap();

        assert_eq!(bindings.get("x"), Some(&"arr".to_string()));
        assert_eq!(bindings.get("keepdims"), Some(&"True".to_string()));
        assert_eq!(bindings.get("axis"), None);
    }

    #[test]
    fn test_binds_class_constructor_skipping_self() {
        let signature = sig(Some("Linear"), &["self", "in_features", "out_features"]);
        let args = vec![
            CallArgument::Positional {
                value: "3".to_string(),
            },
            CallArgument::Keyword {
                name: "out_features".to_string(),
                value: "5".to_string(),
            },
        ];

        let bindings = bind_call_arguments(&signature, &args).unwrap();

        assert_eq!(bindings.get("in_features"), Some(&"3".to_string()));
        assert_eq!(bindings.get("out_features"), Some(&"5".to_string()));
        assert_eq!(bindings.get("self"), None);
    }

    #[test]
    fn test_keyword_overrides_positional_binding() {
        let signature = sig(None, &["x", "axis"]);
        let args = vec![
            CallArgument::Positional {
                value: "arr".to_string(),
            },
            CallArgument::Positional {
                value: "0".to_string(),
            },
            CallArgument::Keyword {
                name: "axis".to_string(),
                value: "1".to_string(),
            },
        ];

        let bindings = bind_call_arguments(&signature, &args).unwrap();

        assert_eq!(bindings.get("axis"), Some(&"1".to_string()));
    }

    #[test]
    fn test_extra_positional_arguments_are_ignored() {
        let signature = sig(None, &["x"]);
        let args = vec![
            CallArgument::Positional {
                value: "arr".to_string(),
            },
            CallArgument::Positional {
                value: "extra".to_string(),
            },
        ];

        let bindings = bind_call_arguments(&signature, &args).unwrap();

        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings.get("x"), Some(&"arr".to_string()));
    }
}

#[cfg(test)]
mod extract_callable_signature_tests {
    use super::*;
    use tree_sitter::Parser;

    fn parse(code: &str) -> tree_sitter::Tree {
        let mut parser = Parser::new();
        let language = tree_sitter_python::LANGUAGE;
        parser.set_language(&language.into()).unwrap();
        parser.parse(code, None).unwrap()
    }

    fn signature(owner: Option<&str>, name: &str, params: &[&str]) -> PythonCallableSignature {
        PythonCallableSignature {
            owner: owner.map(|s| s.to_string()),
            name: name.to_string(),
            params: params.iter().map(|p| p.to_string()).collect(),
        }
    }

    #[test]
    fn test_extracts_top_level_function_params() {
        let code = "def concatenate(arrays, axis=0): pass";
        let tree = parse(code);

        let found = extract_callable_signature(
            tree.root_node(),
            code,
            &PythonSymbol::Function {
                name: "concatenate".to_string(),
            },
        )
        .unwrap();

        assert_eq!(
            found,
            Some(signature(None, "concatenate", &["arrays", "axis"]))
        );
    }

    #[test]
    fn test_extracts_annotated_function_params() {
        let code = "def f(x: Array, y: int = 1) -> Array: pass";
        let tree = parse(code);

        let found = extract_callable_signature(
            tree.root_node(),
            code,
            &PythonSymbol::Function {
                name: "f".to_string(),
            },
        )
        .unwrap();

        assert_eq!(found, Some(signature(None, "f", &["x", "y"])));
    }

    #[test]
    fn test_extracts_varargs_and_kwargs() {
        let code = "def f(x, *args, **kwargs): pass";
        let tree = parse(code);

        let found = extract_callable_signature(
            tree.root_node(),
            code,
            &PythonSymbol::Function {
                name: "f".to_string(),
            },
        )
        .unwrap();

        assert_eq!(found, Some(signature(None, "f", &["x", "*args", "**kwargs"])));
    }

    #[test]
    fn test_extracts_parameter_kinds() {
        let cases = [
            ("def f(a, /, b, *, c, d: int = 1): pass", vec!["a", "/", "b", "*", "c", "d"]),
            ("def f(*args: int, k, **kw: str): pass", vec!["*args", "k", "**kw"]),
            ("@jax.jit\ndef f(x): pass", vec!["x"]),
        ];
        for (code, params) in cases {
            let tree = parse(code);
            let function = PythonSymbol::Function { name: "f".to_string() };
            let found = extract_callable_signature(tree.root_node(), code, &function).unwrap();
            assert_eq!(found, Some(signature(None, "f", &params)), "{code}");
        }
    }

    #[test]
    fn test_extracts_class_init_params() {
        let code =
            "class Linear:\n    def __init__(self, in_features, out_features, use_bias=True): pass";
        let tree = parse(code);

        let found = extract_callable_signature(
            tree.root_node(),
            code,
            &PythonSymbol::Class {
                name: "Linear".to_string(),
            },
        )
        .unwrap();

        assert_eq!(
            found,
            Some(signature(
                Some("Linear"),
                "__init__",
                &["self", "in_features", "out_features", "use_bias"]
            ))
        );
    }

    #[test]
    fn test_ignores_nested_init_inside_method() {
        let code = "class Linear:\n    def outer(self):\n        def __init__(x): pass";
        let tree = parse(code);

        let found = extract_callable_signature(
            tree.root_node(),
            code,
            &PythonSymbol::Class {
                name: "Linear".to_string(),
            },
        )
        .unwrap();

        assert_eq!(found, None);
    }

    #[test]
    fn test_extracts_keyword_only_params() {
        let code = "def f(x, *, axis=0, keepdims=False): pass";
        let tree = parse(code);

        let found = extract_callable_signature(
            tree.root_node(),
            code,
            &PythonSymbol::Function {
                name: "f".to_string(),
            },
        )
        .unwrap();

        assert_eq!(
            found,
            Some(signature(None, "f", &["x", "*", "axis", "keepdims"]))
        );
    }

    #[test]
    fn test_import_symbol_returns_none() {
        let code = "from ._linear import Linear";
        let tree = parse(code);

        let found = extract_callable_signature(
            tree.root_node(),
            code,
            &PythonSymbol::Import {
                name: "Linear".to_string(),
                path: ImportPath {
                    dots: 1,
                    module: vec!["_linear".to_string()],
                    name: "Linear".to_string(),
                },
            },
        )
        .unwrap();

        assert_eq!(found, None);
    }

    #[test]
    fn test_missing_function_returns_none() {
        let code = "def other(): pass";
        let tree = parse(code);

        let found = extract_callable_signature(
            tree.root_node(),
            code,
            &PythonSymbol::Function {
                name: "f".to_string(),
            },
        )
        .unwrap();

        assert_eq!(found, None);
    }
}

#[cfg(test)]
mod extract_jaxtyping_shapes_tests {
    use super::*;
    use tree_sitter::Parser;

    fn parse(code: &str) -> tree_sitter::Tree {
        let mut parser = Parser::new();
        let language = tree_sitter_python::LANGUAGE;
        parser.set_language(&language.into()).unwrap();
        parser.parse(code, None).unwrap()
    }

    fn shape(dims: &[&str]) -> Vec<String> {
        dims.iter().map(|dim| dim.to_string()).collect()
    }

    fn scope_by_name<'a>(scopes: &'a [FunctionShapeScope], name: &str) -> &'a FunctionShapeScope {
        scopes
            .iter()
            .find(|s| s.function_name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("no scope for function '{}'", name))
    }

    fn module_scope(scopes: &[FunctionShapeScope]) -> &FunctionShapeScope {
        assert!(
            scopes[0].function_name.is_none(),
            "scope[0] is not module scope"
        );
        &scopes[0]
    }

    #[test]
    fn test_extracts_single_jaxtyping_shape() {
        let code = "def f(x: Float[Array, \"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let f = scope_by_name(&scopes, "f");
        assert_eq!(f.shapes.get("x"), Some(&shape(&["batch", "features"])));
        assert!(module_scope(&scopes).shapes.is_empty());
    }

    #[test]
    fn test_dimension_sites_keep_exact_source_ranges() {
        for code in [
            r#"def f(x: Float[Array, r" batch, hidden*2 "]) -> NDArray[Shape["batch, output"], Float]: pass"#,
            "# π😀\r\nclass M:\r\n    def f(x: Float[Array, r''' batch,\r\n        hidden*2 ''']) -> NDArray[Shape['batch, output'], Float]: pass",
            "# offset\n\ndef f(x: Float[Array, u' δ, hidden*2 ']) -> NDArray[Shape['δ, output'], Float]: pass",
        ] {
            let tree = parse(code);
            let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();
            let sites = &scope_by_name(&scopes, "f").dimension_sites;

            assert_eq!(sites.len(), 4);
            assert_eq!(sites[0].binding.as_deref(), Some("x"));
            assert_eq!(sites[0].axis, 0);
            assert_eq!(sites[1].value, "hidden*2");
            assert_eq!(sites[2].binding, None);
            assert_eq!(sites[3].value, "output");
            for site in sites {
                assert_eq!(&code[site.range.start_byte..site.range.end_byte], site.value);
                for (byte, point) in [
                    (site.range.start_byte, site.range.start_point),
                    (site.range.end_byte, site.range.end_point),
                ] {
                    // Independent whole-source oracle for tree-sitter's byte columns.
                    let prefix = &code[..byte];
                    let row = prefix.bytes().filter(|&b| b == b'\n').count();
                    let column = prefix.rsplit('\n').next().unwrap().len();
                    assert_eq!(point, tree_sitter::Point::new(row, column), "{code}");
                }
            }
        }
    }

    #[test]
    fn test_dimension_sites_unicode_multiline_raw_triple_quote_ranges() {
        let code = "é = 1\ndef f(π: Float[Array, r\"\"\"batch\n  δim, out\"\"\"]): pass";
        let tree = parse(code);
        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();
        let sites = &scope_by_name(&scopes, "f").dimension_sites;

        assert_eq!(sites.len(), 3);
        for (site, (name, bytes, start, end)) in sites.iter().zip([
            (
                "batch",
                34..39,
                tree_sitter::Point::new(1, 27),
                tree_sitter::Point::new(1, 32),
            ),
            (
                "δim",
                42..46,
                tree_sitter::Point::new(2, 2),
                tree_sitter::Point::new(2, 6),
            ),
            (
                "out",
                48..51,
                tree_sitter::Point::new(2, 8),
                tree_sitter::Point::new(2, 11),
            ),
        ]) {
            assert_eq!(&code[site.range.start_byte..site.range.end_byte], name);
            assert_eq!(site.range.start_byte..site.range.end_byte, bytes);
            assert_eq!((site.range.start_point, site.range.end_point), (start, end));
        }
    }

    #[test]
    fn test_extracts_concrete_integer_dimension() {
        let code = "def f(x: Float[Array, \"batch 3\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "3"]))
        );
    }

    #[test]
    fn test_extracts_multiple_parameters() {
        let code = "def f(x: Float[Array, \"b d\"], y: Int[Array, \"b\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let f = scope_by_name(&scopes, "f");
        assert_eq!(f.shapes.get("x"), Some(&shape(&["b", "d"])));
        assert_eq!(f.shapes.get("y"), Some(&shape(&["b"])));
        assert_eq!(f.shapes.len(), 2);
    }

    #[test]
    fn test_extracts_typed_default_parameter() {
        let code = "def f(x: Float[Array, \"b d\"] = default): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["b", "d"]))
        );
    }

    #[test]
    fn test_skips_unannotated_parameter() {
        let code = "def f(x, y: Float[Array, \"b d\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let f = scope_by_name(&scopes, "f");
        assert!(!f.shapes.contains_key("x"));
        assert_eq!(f.shapes.get("y"), Some(&shape(&["b", "d"])));
    }

    #[test]
    fn test_scalar_typed_param_seeded_as_rank_zero() {
        // `x: int` (a plain scalar Python type, not a jaxtyping array) can
        // never be array-shaped — it's seeded as rank-0 ("scalar") so it
        // broadcasts correctly in binops (e.g. `arr + x`) instead of going
        // dark for lack of any shape info at all (lazy call-site parameter
        // seeding's `decay: float`-style params).
        let code = "def f(x: int): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&Vec::<String>::new())
        );
    }

    #[test]
    fn test_non_scalar_non_array_annotation_still_skipped() {
        // A plain type annotation that is neither a jaxtyping array nor one
        // of the recognized scalar types (`int`/`float`/`bool`/`complex`) —
        // e.g. a custom class or `str` — has no static shape info and is
        // left out of `shapes` entirely (not even a rank-0 guess).
        let code = "def f(x: str, y: MyClass): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let f = scope_by_name(&scopes, "f");
        assert!(!f.shapes.contains_key("x"));
        assert!(!f.shapes.contains_key("y"));
    }

    #[test]
    fn test_extracts_shapes_inside_nested_function() {
        let code = "def outer():\n    def inner(x: Float[Array, \"b d\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let outer = scope_by_name(&scopes, "outer");
        let inner = scope_by_name(&scopes, "inner");
        assert_eq!(inner.shapes.get("x"), Some(&shape(&["b", "d"])));
        assert!(!outer.shapes.contains_key("x"));
        assert!(outer.shapes.is_empty());
    }

    #[test]
    fn test_extracts_single_quoted_shape() {
        let code = "def f(x: Float[Array, 'batch features']): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_extracts_multiline_function_signature() {
        let code = "def f(\n    x: Float[Array, \"batch features\"],\n    y: Float[Array, \"batch\"],\n): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let f = scope_by_name(&scopes, "f");
        assert_eq!(f.shapes.get("x"), Some(&shape(&["batch", "features"])));
        assert_eq!(f.shapes.get("y"), Some(&shape(&["batch"])));
    }

    #[test]
    fn test_extracts_method_parameter_but_skips_self() {
        let code = "class M:\n    def __call__(self, x: Float[Array, \"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let call = scope_by_name(&scopes, "__call__");
        assert!(!call.shapes.contains_key("self"));
        assert_eq!(call.shapes.get("x"), Some(&shape(&["batch", "features"])));
    }

    #[test]
    fn test_return_annotation_is_captured() {
        let code = "def f(x) -> Float[Array, \"batch features\"]: pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").return_shape,
            Some(vec!["batch".into(), "features".into()])
        );
    }

    #[test]
    fn test_return_annotation_non_array_returns_none() {
        let code = "def f(x) -> int: pass";
        let tree = parse(code);
        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();
        assert_eq!(scope_by_name(&scopes, "f").return_shape, None);

        let code = "def f(x) -> str: pass";
        let tree = parse(code);
        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();
        assert_eq!(scope_by_name(&scopes, "f").return_shape, None);

        let code = "def f(x) -> Literal[\"x\"]: pass";
        let tree = parse(code);
        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();
        assert_eq!(scope_by_name(&scopes, "f").return_shape, None);
    }

    #[test]
    fn test_return_annotation_array_with_concrete_dims() {
        let code = "def f(x) -> Float[Array, \"3 4\"]: pass";
        let tree = parse(code);
        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();
        assert_eq!(
            scope_by_name(&scopes, "f").return_shape,
            Some(vec!["3".into(), "4".into()])
        );
    }

    #[test]
    fn test_return_annotation_missing() {
        let code = "def f(x): pass";
        let tree = parse(code);
        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();
        assert_eq!(scope_by_name(&scopes, "f").return_shape, None);
    }

    #[test]
    fn test_return_annotation_inside_nested_function() {
        let code = "\
def f(x) -> Float[Array, \"batch\"]:
    def g(y) -> Float[Array, \"features\"]:
        pass
";
        let tree = parse(code);
        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();
        assert_eq!(
            scope_by_name(&scopes, "f").return_shape,
            Some(vec!["batch".into()])
        );
        assert_eq!(
            scope_by_name(&scopes, "g").return_shape,
            Some(vec!["features".into()])
        );
    }

    #[test]
    fn test_module_scope_has_no_return_shape() {
        let code = "x = 1";
        let tree = parse(code);
        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();
        assert_eq!(module_scope(&scopes).return_shape, None);
    }

    #[test]
    fn test_non_array_string_annotation_is_skipped() {
        let code = "def f(x: Literal[\"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert!(scope_by_name(&scopes, "f").shapes.is_empty());
    }

    #[test]
    fn test_notarray_identifier_is_not_treated_as_array() {
        let code = "def f(x: Float[NotArray, \"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert!(scope_by_name(&scopes, "f").shapes.is_empty());
    }

    #[test]
    fn test_qualified_jax_array_is_accepted() {
        let code = "def f(x: Float[jax.Array, \"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_qualified_jaxtyping_array_is_accepted() {
        let code = "def f(x: Float[jaxtyping.Array, \"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_shaped_array_annotation_is_accepted() {
        let code = "def f(x: Shaped[Array, \"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_optional_wrapped_array_annotation_is_accepted() {
        let code = "def f(x: Optional[Float[Array, \"batch features\"]]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_raw_shape_string_is_accepted() {
        let code = "def f(x: Float[Array, r\"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_triple_quoted_shape_string_is_accepted() {
        let code = "def f(x: Float[Array, \"\"\"batch features\"\"\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_f_string_shape_is_skipped() {
        let code = "def f(x: Float[Array, f\"batch {features}\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert!(scope_by_name(&scopes, "f").shapes.is_empty());
    }

    #[test]
    fn test_annotated_varargs_are_no_array() {
        let code = "def f(*xs: Float[Array, \"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("xs"),
            None
        );
    }

    #[test]
    fn test_annotated_kwargs_are_no_array() {
        let code = "def f(**kwargs: Float[Array, \"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("kwargs"),
            None
        );
    }

    #[test]
    fn test_keyword_only_annotated_parameter_is_extracted() {
        let code = "def f(*, x: Float[Array, \"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_positional_only_annotated_parameter_is_extracted() {
        let code = "def f(x: Float[Array, \"batch features\"], /): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_deeply_nested_union_annotation_is_extracted() {
        let code = "def f(x: Union[None, Float[Array, \"batch features\"]]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_bytes_shape_string_is_skipped() {
        let code = "def f(x: Float[Array, b\"batch features\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert!(scope_by_name(&scopes, "f").shapes.is_empty());
    }

    #[test]
    fn test_comment_near_annotation_does_not_affect_shape() {
        let code = "def f(\n    x: Float[Array, \"batch features\"],  # important\n): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_empty_shape_string_is_a_scalar() {
        let code = "def f(x: Float[Array, \"\"], y: Float[Array, \" \"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(scope_by_name(&scopes, "f").shapes.get("x"), Some(&Vec::new()));
        assert_eq!(scope_by_name(&scopes, "f").shapes.get("y"), Some(&Vec::new()));
    }

    #[test]
    fn test_extra_spaces_in_shape_string_are_ignored() {
        let code = "def f(x: Float[Array, \"  batch   features  \"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "features"]))
        );
    }

    #[test]
    fn test_preserves_punctuation_inside_dimension_names() {
        let code = "def f(x: Float[Array, \"batch hidden*2\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert_eq!(
            scope_by_name(&scopes, "f").shapes.get("x"),
            Some(&shape(&["batch", "hidden*2"]))
        );
    }

    #[test]
    fn test_same_param_name_in_two_functions_kept_separate() {
        let code = "def f(x: Float[Array, \"a b\"]): pass\ndef g(x: Float[Array, \"c d\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let f = scope_by_name(&scopes, "f");
        let g = scope_by_name(&scopes, "g");
        assert_eq!(f.shapes.get("x"), Some(&shape(&["a", "b"])));
        assert_eq!(g.shapes.get("x"), Some(&shape(&["c", "d"])));
    }

    #[test]
    fn test_module_scope_is_present_and_empty_for_function_only_file() {
        let code = "def f(x: Float[Array, \"a b\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let module = module_scope(&scopes);
        assert!(module.shapes.is_empty());
        assert_eq!(module.start_byte, tree.root_node().start_byte());
        assert_eq!(module.end_byte, tree.root_node().end_byte());
    }

    #[test]
    fn test_function_scope_byte_range_covers_its_definition() {
        let code = "x = 1\ndef f(x: Float[Array, \"a b\"]): pass\ny = 2";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let f = scope_by_name(&scopes, "f");
        let def_start = code.find("def f").unwrap();
        let def_end = code.find("pass").unwrap() + "pass".len();
        assert!(f.start_byte <= def_start);
        assert!(f.end_byte >= def_end);
        assert!(f.start_byte >= module_scope(&scopes).start_byte);
        assert!(f.end_byte <= module_scope(&scopes).end_byte);
    }

    #[test]
    fn test_nested_function_scopes_are_distinct() {
        let code =
            "def outer(o: Float[Array, \"a b\"]):\n    def inner(i: Float[Array, \"c d\"]): pass";
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let outer = scope_by_name(&scopes, "outer");
        let inner = scope_by_name(&scopes, "inner");
        assert_eq!(outer.shapes.get("o"), Some(&shape(&["a", "b"])));
        assert!(!outer.shapes.contains_key("i"));
        assert_eq!(inner.shapes.get("i"), Some(&shape(&["c", "d"])));
        assert!(!inner.shapes.contains_key("o"));
        assert!(inner.start_byte >= outer.start_byte);
        assert!(inner.end_byte <= outer.end_byte);
    }

    // --- Annotated assignment tests ---

    #[test]
    fn test_annotated_assignment_node_structure() {
        // Verify tree-sitter structure: assignment with type field and left identifier
        let code = r#"x: Float[Array, "a b"] = None"#;
        let tree = parse(code);

        let root = tree.root_node();
        // module > expression_statement > assignment
        let expr_stmt = root.named_child(0).unwrap();
        assert_eq!(expr_stmt.kind(), "expression_statement");
        let assignment = expr_stmt.named_child(0).unwrap();
        assert_eq!(assignment.kind(), "assignment");
        // assignment has "left" and "type" fields
        let left = assignment.child_by_field_name("left").unwrap();
        assert_eq!(left.kind(), "identifier");
        assert_eq!(left.utf8_text(code.as_bytes()).unwrap(), "x");
        let type_node = assignment.child_by_field_name("type").unwrap();
        assert!(type_node.kind() == "type");
        // right field exists when there's a value
        let right = assignment.child_by_field_name("right").unwrap();
        assert_eq!(right.kind(), "none");
    }

    #[test]
    fn test_forward_decl_annotated_assignment_node_structure() {
        // x: Float[Array, "n"] without a value
        let code = r#"x: Float[Array, "n"]"#;
        let tree = parse(code);

        let root = tree.root_node();
        let expr_stmt = root.named_child(0).unwrap();
        let assignment = expr_stmt.named_child(0).unwrap();
        assert_eq!(assignment.kind(), "assignment");
        let left = assignment.child_by_field_name("left").unwrap();
        assert_eq!(left.kind(), "identifier");
        let type_node = assignment.child_by_field_name("type").unwrap();
        assert!(type_node.kind() == "type");
        // No right field for forward declaration
        assert!(assignment.child_by_field_name("right").is_none());
    }

    #[test]
    fn test_module_level_annotated_assignment() {
        let code = r#"x: Float[Array, "a b"] = None"#;
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let module = module_scope(&scopes);
        assert_eq!(module.shapes.get("x"), Some(&shape(&["a", "b"])));
    }

    #[test]
    fn test_multiple_module_level_annotated_assignments() {
        let code = r#"x: Float[Array, "a b"] = None
y: Int[Array, "c"] = 0"#;
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let module = module_scope(&scopes);
        assert_eq!(module.shapes.get("x"), Some(&shape(&["a", "b"])));
        assert_eq!(module.shapes.get("y"), Some(&shape(&["c"])));
        assert_eq!(module.shapes.len(), 2);
    }

    #[test]
    fn test_annotated_assignment_inside_function() {
        let code = r#"def f():
    x: Float[Array, "a b"] = None"#;
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let f = scope_by_name(&scopes, "f");
        assert_eq!(f.shapes.get("x"), Some(&shape(&["a", "b"])));
        assert!(module_scope(&scopes).shapes.is_empty());
    }

    #[test]
    fn test_annotated_assignment_non_array_type_ignored() {
        let code = r#"x: int = 5"#;
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        assert!(module_scope(&scopes).shapes.is_empty());
    }

    #[test]
    fn test_annotated_assignment_without_value() {
        let code = r#"x: Float[Array, "n"]"#;
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let module = module_scope(&scopes);
        assert_eq!(module.shapes.get("x"), Some(&shape(&["n"])));
    }

    #[test]
    fn test_annotated_assignment_in_nested_function_goes_to_inner_scope() {
        let code = r#"def outer():
    x: Float[Array, "a b"] = None
    def inner():
        y: Float[Array, "c d"] = None"#;
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let outer = scope_by_name(&scopes, "outer");
        let inner = scope_by_name(&scopes, "inner");
        assert_eq!(outer.shapes.get("x"), Some(&shape(&["a", "b"])));
        assert!(!outer.shapes.contains_key("y"));
        assert_eq!(inner.shapes.get("y"), Some(&shape(&["c", "d"])));
        assert!(!inner.shapes.contains_key("x"));
        assert!(module_scope(&scopes).shapes.is_empty());
    }

    #[test]
    fn test_module_level_assignment_coexists_with_function_params() {
        let code = r#"x: Float[Array, "a b"] = None
def f(y: Float[Array, "c d"]): pass"#;
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let module = module_scope(&scopes);
        let f = scope_by_name(&scopes, "f");
        assert_eq!(module.shapes.get("x"), Some(&shape(&["a", "b"])));
        assert_eq!(f.shapes.get("y"), Some(&shape(&["c", "d"])));
        assert!(!module.shapes.contains_key("y"));
        assert!(!f.shapes.contains_key("x"));
    }

    #[test]
    fn test_annotated_assignment_in_class_body_lands_in_module_scope() {
        // Documents current behavior: class bodies don't push a scope,
        // so annotated fields land in the enclosing (module) scope.
        // A future increment can add class scoping once self.x lookups
        // are wired.
        let code = r#"class M:
    w: Float[Array, "in out"]"#;
        let tree = parse(code);

        let scopes = extract_jaxtyping_shapes(tree.root_node(), code).unwrap();

        let module = module_scope(&scopes);
        assert_eq!(module.shapes.get("w"), Some(&shape(&["in", "out"])));
    }
}

#[cfg(test)]
mod find_top_level_symbol_tests {
    use super::*;
    use tree_sitter::Parser;

    fn parse(code: &str) -> tree_sitter::Tree {
        let mut parser = Parser::new();
        let language = tree_sitter_python::LANGUAGE;
        parser.set_language(&language.into()).unwrap();
        parser.parse(code, None).unwrap()
    }

    fn ip(dots: usize, module: &[&str], name: &str) -> ImportPath {
        ImportPath {
            dots,
            module: module.iter().map(|part| part.to_string()).collect(),
            name: name.to_string(),
        }
    }

    fn class(name: &str) -> PythonSymbol {
        PythonSymbol::Class {
            name: name.to_string(),
        }
    }

    fn function(name: &str) -> PythonSymbol {
        PythonSymbol::Function {
            name: name.to_string(),
        }
    }

    fn import(name: &str, path: ImportPath) -> PythonSymbol {
        PythonSymbol::Import {
            name: name.to_string(),
            path,
        }
    }

    #[test]
    fn test_finds_top_level_class() {
        let code = "class Linear: pass";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "Linear").unwrap();

        assert_eq!(found, Some(class("Linear")));
    }

    #[test]
    fn test_finds_top_level_function() {
        let code = "def linear(): pass";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "linear").unwrap();

        assert_eq!(found, Some(function("linear")));
    }

    #[test]
    fn test_finds_plain_import() {
        let code = "import foo";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "foo").unwrap();

        assert_eq!(found, Some(import("foo", ip(0, &[], "foo"))));
    }

    #[test]
    fn test_finds_plain_import_alias() {
        let code = "import foo as bar";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "bar").unwrap();

        assert_eq!(found, Some(import("bar", ip(0, &[], "foo"))));
    }

    #[test]
    fn test_finds_deep_import_alias() {
        let code = "import foo.bar as baz";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "baz").unwrap();

        assert_eq!(found, Some(import("baz", ip(0, &["foo"], "bar"))));
    }

    #[test]
    fn test_finds_from_import() {
        let code = "from jax import random";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "random").unwrap();

        assert_eq!(found, Some(import("random", ip(0, &["jax"], "random"))));
    }

    #[test]
    fn test_finds_from_import_alias() {
        let code = "from equinox.nn import Linear as Lin";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "Lin").unwrap();

        assert_eq!(
            found,
            Some(import("Lin", ip(0, &["equinox", "nn"], "Linear")))
        );
    }

    #[test]
    fn test_finds_relative_from_import() {
        let code = "from ._linear import Linear";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "Linear").unwrap();

        assert_eq!(found, Some(import("Linear", ip(1, &["_linear"], "Linear"))));
    }

    #[test]
    fn test_finds_relative_package_import() {
        let code = "from . import layers";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "layers").unwrap();

        assert_eq!(found, Some(import("layers", ip(1, &[], "layers"))));
    }

    #[test]
    fn test_skips_nested_class() {
        let code = "def outer():\n    class Linear: pass";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "Linear").unwrap();

        assert_eq!(found, None);
    }

    #[test]
    fn test_skips_nested_function() {
        let code = "def outer():\n    def inner(): pass";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "inner").unwrap();

        assert_eq!(found, None);
    }

    #[test]
    fn test_star_import_does_not_define_named_symbol() {
        let code = "from foo import *";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "Linear").unwrap();

        assert_eq!(found, None);
    }

    #[test]
    fn test_missing_symbol_returns_none() {
        let code = "class Other: pass";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "Linear").unwrap();

        assert_eq!(found, None);
    }

    #[test]
    fn test_definition_after_an_import_of_the_name_gives_no_symbol() {
        let code = "from foo import Linear\nclass Linear: pass";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "Linear").unwrap();

        assert_eq!(found, None);
    }

    #[test]
    fn test_finds_decorated_and_package_bindings() {
        let cases = [
            ("@jax.jit\ndef f(x): pass", "f", Some(function("f"))),
            ("@a\n@b(1)\nclass C: pass", "C", Some(class("C"))),
            ("@jax.jit\ndef f(x): pass\ndef f(x): pass", "f", None),
            ("import a.b\nimport a.c", "a", Some(import("a", ip(0, &[], "a")))),
            ("import a\nimport a.b", "a", Some(import("a", ip(0, &[], "a")))),
            ("import a.b\nfrom x import a", "a", None),
            ("import a.b\na = 1", "a", None),
        ];
        for (code, name, expected) in cases {
            let tree = parse(code);
            let found = find_top_level_symbol(tree.root_node(), code, name).unwrap();
            assert_eq!(found, expected, "{code}");
        }
    }

    #[test]
    fn test_import_after_a_definition_of_the_name_gives_no_symbol() {
        let code = "class Linear: pass\nfrom foo import Linear";
        let tree = parse(code);

        let found = find_top_level_symbol(tree.root_node(), code, "Linear").unwrap();

        assert_eq!(found, None);
    }
}

#[cfg(test)]
mod import_map_tests {
    use super::*;
    use tree_sitter::Parser;

    fn parse(code: &str) -> tree_sitter::Tree {
        let mut parser = Parser::new();
        let language = tree_sitter_python::LANGUAGE;
        parser.set_language(&language.into()).unwrap();
        parser.parse(code, None).unwrap()
    }

    fn ip(dots: usize, module: &[&str], name: &str) -> ImportPath {
        ImportPath {
            dots,
            module: module.iter().map(|s| s.to_string()).collect(),
            name: name.to_string(),
        }
    }

    #[test]
    fn test_plain_import() {
        let code = "import jax";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("jax"), Some(&ip(0, &[], "jax")));
    }

    #[test]
    fn test_plain_dotted_import() {
        let code = "import jax.numpy";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("jax"), Some(&ip(0, &[], "jax")));
    }

    #[test]
    fn test_plain_import_with_alias() {
        let code = "import jax.numpy as jnp";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("jnp"), Some(&ip(0, &["jax"], "numpy")));
        assert_eq!(map.get("jax"), None);
    }

    #[test]
    fn test_plain_import_deeper_with_alias() {
        let code = "import equinox.nn as nn";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("nn"), Some(&ip(0, &["equinox"], "nn")));
    }

    #[test]
    fn test_from_import_single() {
        let code = "from jax import random";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("random"), Some(&ip(0, &["jax"], "random")));
    }

    #[test]
    fn test_from_import_multiple() {
        let code = "from jaxtyping import Float, Array";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("Float"), Some(&ip(0, &["jaxtyping"], "Float")));
        assert_eq!(map.get("Array"), Some(&ip(0, &["jaxtyping"], "Array")));
    }

    #[test]
    fn test_from_import_with_alias() {
        let code = "from jaxtyping import Array as Arr";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("Arr"), Some(&ip(0, &["jaxtyping"], "Array")));
        assert_eq!(map.get("Array"), None);
    }

    #[test]
    fn test_from_import_multiple_mixed_aliases() {
        let code = "from mypackage import transform, MyLinear as ML, helper";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(
            map.get("transform"),
            Some(&ip(0, &["mypackage"], "transform"))
        );
        assert_eq!(map.get("ML"), Some(&ip(0, &["mypackage"], "MyLinear")));
        assert_eq!(map.get("helper"), Some(&ip(0, &["mypackage"], "helper")));
        assert_eq!(map.get("MyLinear"), None);
    }

    #[test]
    fn test_from_import_deeply_nested() {
        let code = "from google.cloud.storage.bucket import Bucket as GCSBucket";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(
            map.get("GCSBucket"),
            Some(&ip(0, &["google", "cloud", "storage", "bucket"], "Bucket"))
        );
    }

    #[test]
    fn test_relative_import_dot() {
        let code = "from . import utils";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("utils"), Some(&ip(1, &[], "utils")));
    }

    #[test]
    fn test_relative_import_dot_with_path() {
        let code = "from .layers import MyLinear";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("MyLinear"), Some(&ip(1, &["layers"], "MyLinear")));
    }

    #[test]
    fn test_relative_import_double_dot() {
        let code = "from ..utils import helper as h";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("h"), Some(&ip(2, &["utils"], "helper")));
    }

    #[test]
    fn test_relative_import_triple_dot() {
        let code = "from ...core.base import BaseModel";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(
            map.get("BaseModel"),
            Some(&ip(3, &["core", "base"], "BaseModel"))
        );
    }

    #[test]
    fn test_relative_import_dot_only_multiple() {
        let code = "from . import utils, helpers";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("utils"), Some(&ip(1, &[], "utils")));
        assert_eq!(map.get("helpers"), Some(&ip(1, &[], "helpers")));
    }

    #[test]
    fn test_comma_separated_plain_imports() {
        let code = "import sys, os";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("sys"), Some(&ip(0, &[], "sys")));
        assert_eq!(map.get("os"), Some(&ip(0, &[], "os")));
    }

    #[test]
    fn test_star_import_skipped() {
        let code = "from os.path import *";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert!(map.is_empty());
    }

    #[test]
    fn test_empty_file() {
        let code = "";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert!(map.is_empty());
    }

    #[test]
    fn test_no_imports() {
        let code = "x = 1\ny = 2";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert!(map.is_empty());
    }

    #[test]
    fn test_mixed_imports() {
        let code = r#"
import jax
import equinox as eqx
from jaxtyping import Float, Array
from mypackage.layers import MyLinear as ML
from . import utils
from ..core import Base
"#;
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("jax"), Some(&ip(0, &[], "jax")));
        assert_eq!(map.get("eqx"), Some(&ip(0, &[], "equinox")));
        assert_eq!(map.get("Float"), Some(&ip(0, &["jaxtyping"], "Float")));
        assert_eq!(map.get("Array"), Some(&ip(0, &["jaxtyping"], "Array")));
        assert_eq!(
            map.get("ML"),
            Some(&ip(0, &["mypackage", "layers"], "MyLinear"))
        );
        assert_eq!(map.get("utils"), Some(&ip(1, &[], "utils")));
        assert_eq!(map.get("Base"), Some(&ip(2, &["core"], "Base")));
        assert_eq!(map.len(), 7);
    }

    #[test]
    fn test_relative_import_with_alias() {
        let code = "from . import utils as u";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("u"), Some(&ip(1, &[], "utils")));
        assert_eq!(map.get("utils"), None);
    }

    #[test]
    fn test_relative_import_with_path_and_alias() {
        let code = "from .layers import MyLinear as ML";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("ML"), Some(&ip(1, &["layers"], "MyLinear")));
        assert_eq!(map.get("MyLinear"), None);
    }

    #[test]
    fn test_deeply_nested_plain_import() {
        let code = "import a.b.c.d";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("a"), Some(&ip(0, &[], "a")));
    }

    #[test]
    fn test_comma_separated_aliased_imports() {
        let code = "import jax.numpy as jnp, equinox as eqx";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("jnp"), Some(&ip(0, &["jax"], "numpy")));
        assert_eq!(map.get("eqx"), Some(&ip(0, &[], "equinox")));
    }

    #[test]
    fn test_parenthesized_from_import() {
        let code = "from jax import (\n    random,\n    numpy\n)";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("random"), Some(&ip(0, &["jax"], "random")));
        assert_eq!(map.get("numpy"), Some(&ip(0, &["jax"], "numpy")));
    }

    #[test]
    fn test_duplicate_import_last_wins() {
        let code = "import jax\nimport jax.numpy as jax";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("jax"), Some(&ip(0, &["jax"], "numpy")));
    }

    #[test]
    fn test_from_import_single_segment_module() {
        let code = "from os import path, getcwd, listdir";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("path"), Some(&ip(0, &["os"], "path")));
        assert_eq!(map.get("getcwd"), Some(&ip(0, &["os"], "getcwd")));
        assert_eq!(map.get("listdir"), Some(&ip(0, &["os"], "listdir")));
        assert_eq!(map.len(), 3);
    }

    #[test]
    fn test_backslash_continuation_import() {
        let code = "from jax \\\n    import random";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("random"), Some(&ip(0, &["jax"], "random")));
    }

    #[test]
    fn test_multiple_relative_aliased_imports() {
        let code = "from . import utils as u, helpers as h";
        let tree = parse(code);
        let map = build_import_map(tree.root_node(), code).unwrap();
        assert_eq!(map.get("u"), Some(&ip(1, &[], "utils")));
        assert_eq!(map.get("h"), Some(&ip(1, &[], "helpers")));
        assert_eq!(map.get("utils"), None);
        assert_eq!(map.get("helpers"), None);
    }
}

#[cfg(test)]
mod extract_calls_tests {
    use super::*;
    use tree_sitter::Parser;

    fn parse(code: &str) -> tree_sitter::Tree {
        let mut parser = Parser::new();
        let language = tree_sitter_python::LANGUAGE;
        parser.set_language(&language.into()).unwrap();
        parser.parse(code, None).unwrap()
    }

    fn args_text<'a>(text: &'a str, range: &tree_sitter::Range) -> &'a str {
        &text[range.start_byte..range.end_byte]
    }

    #[test]
    fn test_simple_identifier_call() {
        let code = "x = foo()";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].variable, "x");
        assert_eq!(calls[0].target, "foo");
        assert_eq!(args_text(code, &calls[0].args_node_range), "()");
    }

    #[test]
    fn test_identifier_call_with_args() {
        let code = "y = transform(x)";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].variable, "y");
        assert_eq!(calls[0].target, "transform");
        assert_eq!(args_text(code, &calls[0].args_node_range), "(x)");
    }

    #[test]
    fn test_attribute_call() {
        let code = "x = jnp.zeros((32, 64))";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].variable, "x");
        assert_eq!(calls[0].target, "jnp.zeros");
        assert_eq!(args_text(code, &calls[0].args_node_range), "((32, 64))");
    }

    #[test]
    fn test_deep_attribute_call() {
        let code = "layer = eqx.nn.Linear(128, 64)";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].variable, "layer");
        assert_eq!(calls[0].target, "eqx.nn.Linear");
        assert_eq!(args_text(code, &calls[0].args_node_range), "(128, 64)");
    }

    #[test]
    fn test_multiple_calls() {
        let code = "x = foo()\ny = bar(1, 2)\nz = jnp.zeros((3,))";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].variable, "x");
        assert_eq!(calls[0].target, "foo");
        assert_eq!(calls[1].variable, "y");
        assert_eq!(calls[1].target, "bar");
        assert_eq!(calls[2].variable, "z");
        assert_eq!(calls[2].target, "jnp.zeros");
    }

    #[test]
    fn test_skips_assignment_without_call() {
        let code = "x = 5\ny = foo()";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].variable, "y");
    }

    #[test]
    fn test_skips_bare_call_without_assignment() {
        let code = "foo()\nx = bar()";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].variable, "x");
    }

    #[test]
    fn test_skips_binary_op_assignment() {
        let code = "x = a + b\ny = foo()";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].variable, "y");
    }

    #[test]
    fn test_nested_call_captures_outer_only() {
        let code = "x = foo(bar())";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].variable, "x");
        assert_eq!(calls[0].target, "foo");
    }

    #[test]
    fn test_call_with_kwargs() {
        let code = "layer = eqx.nn.Linear(128, 64, key=key)";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].target, "eqx.nn.Linear");
        assert_eq!(
            args_text(code, &calls[0].args_node_range),
            "(128, 64, key=key)"
        );
    }

    #[test]
    fn test_empty_file() {
        let code = "";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 0);
    }

    #[test]
    fn test_no_calls() {
        let code = "x = 5\ny = 'hello'\nz = [1, 2, 3]";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 0);
    }

    #[test]
    fn test_inside_function() {
        let code = r#"
def forward(x):
    y = jnp.matmul(x, w)
    z = transform(y)
"#;
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].target, "jnp.matmul");
        assert_eq!(calls[1].target, "transform");
    }

    #[test]
    fn test_mixed_module_and_function_level() {
        let code = r#"
x = jnp.zeros((32,))
def forward(a):
    b = transform(a)
y = relu(x)
"#;
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].target, "jnp.zeros");
        assert_eq!(calls[1].target, "transform");
        assert_eq!(calls[2].target, "relu");
    }

    #[test]
    fn test_skips_tuple_unpack_assignment() {
        let code = "a, b = foo()\nx = bar()";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].variable, "x");
    }

    #[test]
    fn test_skips_attribute_assignment() {
        let code = "self.x = foo()\ny = bar()";
        let tree = parse(code);
        let calls = extract_calls(tree.root_node(), code).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].variable, "y");
    }
}
