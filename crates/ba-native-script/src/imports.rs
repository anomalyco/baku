//! Static builtin imports for the confined VM. The user's source is placed in
//! an async function that closes over `__builtin`; only builtin `"bpy"` and
//! `"mathutils"` imports are lowered to lexical bindings, using parser spans
//! so comments and strings are never rewritten.

use crate::fallback;
use anyhow::Result;
use oxc_parser::Kind;
use oxc_span::{SourceType, Span};

const MAX_SOURCE: usize = 4 << 20;
const MAX_OUTPUT: usize = 8 << 20;
const MAX_BINDINGS: usize = 8192;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Builtin {
    Bpy,
    Mathutils,
}

impl Builtin {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "bpy" => Some(Self::Bpy),
            "mathutils" => Some(Self::Mathutils),
            _ => None,
        }
    }

    fn global(self) -> &'static str {
        match self {
            Self::Bpy => "__builtin.bpy",
            Self::Mathutils => "__builtin.mathutils",
        }
    }

    fn allows(self, name: &str) -> bool {
        match self {
            Self::Bpy => matches!(name, "context" | "data" | "ops"),
            Self::Mathutils => {
                matches!(name, "Vector" | "Matrix" | "Euler" | "Quaternion" | "Color")
            }
        }
    }
}

struct Binding {
    stmt_start: u32,
    stmt_end: u32,
    local_start: u32,
    local_end: u32,
    module: Builtin,
    text: String,
}

struct Statement {
    start: u32,
    end: u32,
    module: Builtin,
    last_local_end: u32,
    text: String,
}

fn simple_ident(name: &str) -> bool {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_' || first == b'$')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
}

fn valid_span(source: &str, span: Span) -> bool {
    let Ok(end) = usize::try_from(span.end) else {
        return false;
    };
    span.start < span.end && end <= source.len()
}

fn slice(source: &str, span: Span) -> Option<&str> {
    let start = usize::try_from(span.start).ok()?;
    let end = usize::try_from(span.end).ok()?;
    source.get(start..end)
}

/// Reject a top-level `export` keyword. Export declarations with bindings are
/// also visible in the module record; this catches empty `export {}` too, while
/// comments, strings and property accesses are tokenized separately.
fn has_export_keyword(tokens: &[oxc_parser::Token]) -> bool {
    let mut depth = 0u32;
    let mut previous = None;
    for token in tokens {
        let kind = token.kind();
        match kind {
            Kind::LCurly => depth = depth.saturating_add(1),
            Kind::RCurly => depth = depth.saturating_sub(1),
            Kind::Export
                if depth == 0 && !matches!(previous, Some(Kind::Dot | Kind::QuestionDot)) =>
            {
                return true;
            }
            _ => {}
        }
        previous = Some(kind);
    }
    false
}

/// Recover the imported name of a named specifier. The module record exposes
/// the local binding span and whether the import is default or namespace, but
/// the imported-name enum cannot be named without an `oxc_ast` dependency. A
/// named specifier is either the imported identifier itself or `imported as
/// local`; tokens skip comments and strings, so looking before the local
/// binding recovers the imported identifier exactly.
fn named_import<'a>(
    source: &'a str,
    tokens: &[oxc_parser::Token],
    local_start: u32,
    local_end: u32,
) -> Option<&'a str> {
    let index = tokens
        .binary_search_by_key(&local_start, |token| token.start())
        .ok()?;
    let local = *tokens.get(index)?;
    if local.start() != local_start || local.end() != local_end || local.escaped() {
        return None;
    }
    if let Some(previous) = index.checked_sub(1).and_then(|i| tokens.get(i))
        && previous.kind() == Kind::As
        && !previous.escaped()
    {
        let imported = *tokens.get(index.checked_sub(2)?)?;
        if !matches!(imported.kind(), Kind::Ident | Kind::Default) || imported.escaped() {
            return None;
        }
        let start = usize::try_from(imported.start()).ok()?;
        let end = usize::try_from(imported.end()).ok()?;
        let name = source.get(start..end)?;
        return simple_ident(name).then_some(name);
    }
    let start = usize::try_from(local_start).ok()?;
    let end = usize::try_from(local_end).ok()?;
    let name = source.get(start..end)?;
    simple_ident(name).then_some(name)
}

pub(crate) fn lower(source: &str) -> Result<String> {
    if source.len() > MAX_SOURCE {
        return Err(fallback("script exceeds 4 MiB"));
    }
    let arena = oxc_allocator::Allocator::default();
    let parsed = oxc_parser::Parser::new(&arena, source, SourceType::mjs())
        .with_options(oxc_parser::ParseOptions {
            allow_return_outside_function: true,
            ..Default::default()
        })
        .with_config(oxc_parser::config::TokensParserConfig)
        .parse();
    if !parsed.diagnostics.is_empty() {
        anyhow::bail!("ParseError: {}", parsed.diagnostics[0]);
    }
    let record = &parsed.module_record;
    if !record.dynamic_imports.is_empty() {
        return Err(fallback("dynamic import requires the daemon loader"));
    }
    if !record.import_metas.is_empty() {
        return Err(fallback("import.meta requires the daemon loader"));
    }
    if !record.local_export_entries.is_empty()
        || !record.indirect_export_entries.is_empty()
        || !record.star_export_entries.is_empty()
    {
        return Err(fallback("module exports require the daemon loader"));
    }
    let tokens = parsed.tokens.as_slice();
    if has_export_keyword(tokens) {
        return Err(fallback("module exports require the daemon loader"));
    }

    let mut requests: Vec<(u32, u32, u32, Builtin)> = Vec::new();
    for (name, entries) in &record.requested_modules {
        let module = Builtin::parse(name.as_str()).ok_or_else(|| {
            fallback(format!(
                "module import '{}' requires the daemon loader",
                name.as_str()
            ))
        })?;
        for request in entries {
            if !request.is_import || request.is_type {
                return Err(fallback("module exports require the daemon loader"));
            }
            let statement = request.statement_span;
            if !valid_span(source, statement)
                || !valid_span(source, request.span)
                || request.span.start < statement.start
                || request.span.end > statement.end
            {
                return Err(fallback("malformed import"));
            }
            requests.push((statement.start, statement.end, request.span.end, module));
        }
    }
    requests.sort_unstable_by_key(|request| (request.0, request.1));
    for pair in requests.windows(2) {
        if pair[0].0 == pair[1].0 && pair[0].1 == pair[1].1 {
            return Err(fallback("unsupported import form"));
        }
        if pair[1].0 < pair[0].1 {
            return Err(fallback("malformed import"));
        }
    }
    if record.has_module_syntax && requests.is_empty() {
        return Err(fallback("unsupported module syntax"));
    }
    if record.import_entries.len() > MAX_BINDINGS {
        return Err(fallback("too many imports"));
    }

    let mut bindings = Vec::new();
    for entry in &record.import_entries {
        let statement = entry.statement_span;
        let local = entry.local_name.span;
        let request = entry.module_request.span;
        if !valid_span(source, statement)
            || !valid_span(source, local)
            || !valid_span(source, request)
            || local.start < statement.start
            || local.end > statement.end
            || request.start < statement.start
            || request.end > statement.end
        {
            return Err(fallback("malformed import"));
        }
        let module = Builtin::parse(entry.module_request.name.as_str()).ok_or_else(|| {
            fallback(format!(
                "module import '{}' requires the daemon loader",
                entry.module_request.name.as_str()
            ))
        })?;
        if entry.is_type {
            return Err(fallback("unsupported import type"));
        }
        let local_name = slice(source, local).ok_or_else(|| fallback("malformed import"))?;
        if !simple_ident(local_name) || local_name == "__builtin" {
            return Err(fallback("unsupported import binding"));
        }
        let text = if entry.import_name.is_default() || entry.import_name.is_namespace_object() {
            format!("const {local_name} = {};", module.global())
        } else {
            let imported = named_import(source, tokens, local.start, local.end)
                .ok_or_else(|| fallback("unsupported import specifier"))?;
            if imported == "default" {
                format!("const {local_name} = {};", module.global())
            } else if !module.allows(imported) {
                return Err(fallback(format!("unsupported named import '{imported}'")));
            } else {
                format!("const {local_name} = {}.{imported};", module.global())
            }
        };
        bindings.push(Binding {
            stmt_start: statement.start,
            stmt_end: statement.end,
            local_start: local.start,
            local_end: local.end,
            module,
            text,
        });
    }
    bindings.sort_by_key(|binding| (binding.stmt_start, binding.stmt_end, binding.local_start));

    let mut statements: Vec<Statement> = Vec::new();
    for binding in bindings {
        if let Some(last) = statements.last_mut()
            && last.start == binding.stmt_start
            && last.end == binding.stmt_end
        {
            if last.module != binding.module || binding.local_start < last.last_local_end {
                return Err(fallback("malformed import"));
            }
            last.last_local_end = binding.local_end;
            last.text.push(' ');
            last.text.push_str(&binding.text);
        } else {
            statements.push(Statement {
                start: binding.stmt_start,
                end: binding.stmt_end,
                module: binding.module,
                last_local_end: binding.local_end,
                text: binding.text,
            });
        }
    }
    if statements.len() != requests.len() {
        return Err(fallback("unsupported import form"));
    }
    for (statement, request) in statements.iter().zip(&requests) {
        if statement.start != request.0
            || statement.end != request.1
            || statement.module != request.3
        {
            return Err(fallback("unsupported import form"));
        }
        let start = tokens.partition_point(|token| token.start() < request.2);
        for token in &tokens[start..] {
            if token.start() >= statement.end {
                break;
            }
            if matches!(token.kind(), Kind::With | Kind::Assert) {
                return Err(fallback("import attributes require the daemon loader"));
            }
        }
    }

    let mut out = String::with_capacity(source.len());
    let mut cursor = 0usize;
    for statement in &statements {
        let start = usize::try_from(statement.start).map_err(|_| fallback("malformed import"))?;
        let end = usize::try_from(statement.end).map_err(|_| fallback("malformed import"))?;
        if start < cursor || end > source.len() {
            return Err(fallback("malformed import"));
        }
        out.push_str(
            source
                .get(cursor..start)
                .ok_or_else(|| fallback("malformed import"))?,
        );
        out.push_str(&statement.text);
        if out.len() > MAX_OUTPUT {
            return Err(fallback("rewritten script exceeds 8 MiB"));
        }
        cursor = end;
    }
    out.push_str(
        source
            .get(cursor..)
            .ok_or_else(|| fallback("malformed import"))?,
    );
    if out.len() > MAX_OUTPUT {
        return Err(fallback("rewritten script exceeds 8 MiB"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::lower;

    fn ok(source: &str) -> String {
        lower(source).expect("expected source to lower")
    }

    fn rejected(source: &str) {
        let error = lower(source).expect_err("expected fallback");
        assert!(
            error.downcast_ref::<crate::FallbackRequired>().is_some(),
            "expected FallbackRequired, got {error}"
        );
    }

    #[test]
    fn lowers_default_namespace_and_named_aliases() {
        let source = "import bpy from 'bpy';\n\
import * as mu from \"mathutils\";\n\
import { Vector as Vec, Matrix } from 'mathutils';\n\
import { context as C, data, ops } from 'bpy';\n\
import { Quaternion as Q, Euler, Color } from 'mathutils';\n\
return [bpy, mu, Vec, Matrix, C, data, ops, Q, Euler, Color];";
        let expected = "const bpy = __builtin.bpy;\n\
const mu = __builtin.mathutils;\n\
const Vec = __builtin.mathutils.Vector; const Matrix = __builtin.mathutils.Matrix;\n\
const C = __builtin.bpy.context; const data = __builtin.bpy.data; const ops = __builtin.bpy.ops;\n\
const Q = __builtin.mathutils.Quaternion; const Euler = __builtin.mathutils.Euler; const Color = __builtin.mathutils.Color;\n\
return [bpy, mu, Vec, Matrix, C, data, ops, Q, Euler, Color];";
        assert_eq!(ok(source), expected);
    }

    #[test]
    fn lowers_combined_default_and_named_import_without_semicolon() {
        assert_eq!(
            ok("import bl, { context as C } from \"bpy\"\nreturn [bl, C];"),
            "const bl = __builtin.bpy; const C = __builtin.bpy.context;\nreturn [bl, C];"
        );
        assert_eq!(
            ok("import mathutils from \"mathutils\";\nreturn mathutils;"),
            "const mathutils = __builtin.mathutils;\nreturn mathutils;"
        );
        assert_eq!(
            ok("import { default as b } from 'bpy'; return b;"),
            "const b = __builtin.bpy; return b;"
        );
    }

    #[test]
    fn comments_and_strings_are_untouched() {
        let source = "// import bpy from 'bpy';\n\
const fake = \"import { Vector } from 'mathutils'; import('bpy');\";\n\
/* export default 1; import.meta.url; */\n\
import { Vector as Vec } from 'mathutils';\n\
return [fake, Vec];";
        let expected = "// import bpy from 'bpy';\n\
const fake = \"import { Vector } from 'mathutils'; import('bpy');\";\n\
/* export default 1; import.meta.url; */\n\
const Vec = __builtin.mathutils.Vector;\n\
return [fake, Vec];";
        assert_eq!(ok(source), expected);
    }

    #[test]
    fn keeps_plain_scripts_and_top_level_return() {
        assert_eq!(ok("return 1 + 2;"), "return 1 + 2;");
        assert_eq!(
            ok("const o = { export: 1 }; return o.export;"),
            "const o = { export: 1 }; return o.export;"
        );
        assert_eq!(ok(""), "");
    }

    #[test]
    fn rejects_dynamic_import_even_when_caught() {
        rejected("const x = await import('bpy');");
        rejected("try { await import('mathutils'); } catch {}");
        rejected("const load = () => import('./x.js');");
    }

    #[test]
    fn rejects_other_modules_exports_and_import_meta() {
        rejected("import x from './helper.js';");
        rejected("import { Vector } from 'bpy_extras.object_utils';");
        rejected("export const x = 1;");
        rejected("export default 1;");
        rejected("export {};");
        rejected("import bpy from 'bpy'; export {};");
        rejected("export { context } from 'bpy';");
        rejected("const u = import.meta.url;");
    }

    #[test]
    fn rejects_unsupported_import_forms() {
        rejected("import 'bpy';");
        rejected("import {} from 'bpy';");
        rejected("import { path } from 'bpy';");

        rejected("import { Nonexistent as X } from 'mathutils';");
        rejected("import { Vector as __builtin } from 'mathutils';");
        rejected("import bpy from 'bpy' with { type: 'json' };");
        rejected("import { \"Vector\" as V } from 'mathutils';");
    }

    #[test]
    fn rejects_oversized_sources() {
        let source = " ".repeat((4 << 20) + 1);
        rejected(&source);
    }
}
