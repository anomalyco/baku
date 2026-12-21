//! Drivers stored as real Blender SDNA records.
//!
//! A driver is an `FCurve` in an ID's `AnimData.drivers` list. Each curve
//! points to a `ChannelDriver` (expression and variables), and each variable
//! owns eight embedded `DriverTarget` records. Expressions are validated
//! against Blender's ExprPyLike simple-expression subset before they are
//! stored, so a driver created here can always be evaluated without Python.

use super::edit::{Edit, Key};
use super::{
    BA_ERR_BLENDER, BA_ERR_DRIVER_UNSAFE, Handle, NativeEngine, RNA_CALL, RNA_TYPE, RNA_VALUE,
    Result, ShimError,
};
use ba_blend::{Dna, Header, Value};
use serde_json::{Value as JsonValue, json};
use std::collections::HashSet;

type VariableParent = (u64, Key, Vec<String>, String);
const MAX_EXPRESSION_BYTES: usize = 255;
const MAX_PARSE_DEPTH: usize = 128;
const MAX_NODES: usize = 1024;
const MAX_DRIVER_PATH_BYTES: usize = 4096;
const MAX_DRIVER_VARIABLE_NAME_BYTES: usize = 63;
const DRIVER_TARGETS: usize = 8;
const DRIVER_TYPE_SCRIPTED: i64 = 1;
const DRIVER_VAR_SINGLE_PROP: i64 = 0;
const FCURVE_MUTED: i32 = 1 << 4;
const FCURVE_DISABLED: i32 = 1 << 10;

fn join_rna_path(prefix: &str, path: &str) -> String {
    if path.starts_with('[') {
        format!("{prefix}{path}")
    } else {
        format!("{prefix}.{path}")
    }
}

fn validate_data_path(path: &str) -> Result<()> {
    if path.is_empty() || path.contains('\0') || path.len() > MAX_DRIVER_PATH_BYTES {
        return Err(ShimError::value("invalid driver data path"));
    }
    Ok(())
}

fn rna_field_name(field: &str) -> &str {
    match field {
        "nodetree" => "node_tree",
        _ => field,
    }
}

/// Validate an expression against the simple-expression grammar in
/// `ba-anim`: numbers, `frame`, the driver's variables, arithmetic,
/// comparisons, boolean operators, ternaries and the whitelisted math
/// functions. Python syntax (`len([1, 2])`, calls, imports, lambdas, ...)
/// is refused.
pub fn driver_expression_is_simple(expression: &str, variables: &[String]) -> bool {
    validate_simple_expression(expression, variables).is_ok()
}

fn validate_simple_expression(
    expression: &str,
    variables: &[String],
) -> std::result::Result<(), &'static str> {
    if expression.is_empty() {
        return Ok(());
    }
    if expression.len() > MAX_EXPRESSION_BYTES {
        return Err("expression exceeds length limit");
    }
    let mut parser = ExpressionValidator::new(expression, variables)?;
    parser.parse_expr()?;
    if !matches!(&parser.token, Token::Eof) {
        return Err("unexpected trailing tokens");
    }
    Ok(())
}

type PResult<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Eof,
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Comma,
    LParen,
    RParen,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Not,
    If,
    Else,
}

struct Lexer<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    fn new(expression: &'a str) -> Self {
        Self {
            bytes: expression.as_bytes(),
            pos: 0,
        }
    }

    fn next(&mut self) -> PResult<Token> {
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r'
            )
        {
            self.pos += 1;
        }
        if self.pos >= self.bytes.len() {
            return Ok(Token::Eof);
        }
        let byte = self.bytes[self.pos];
        if byte.is_ascii_digit()
            || (byte == b'.'
                && self
                    .bytes
                    .get(self.pos + 1)
                    .is_some_and(|next| next.is_ascii_digit()))
        {
            let start = self.pos;
            let mut is_float = false;
            while self.bytes.get(self.pos).is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
            if self.bytes.get(self.pos) == Some(&b'.') {
                is_float = true;
                self.pos += 1;
                while self.bytes.get(self.pos).is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
                is_float = true;
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !self.bytes.get(self.pos).is_some_and(|b| b.is_ascii_digit()) {
                    return Err("invalid number exponent");
                }
                while self.bytes.get(self.pos).is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            let text =
                std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "invalid number")?;
            if !is_float && text.starts_with('0') && text.bytes().any(|b| b != b'0') {
                return Err("octal literals are not supported");
            }
            let value = text.parse::<f64>().unwrap_or(f64::INFINITY);
            return Ok(Token::Number(value));
        }
        if self.pos + 1 < self.bytes.len()
            && self.bytes[self.pos + 1] == b'='
            && matches!(byte, b'!' | b'=' | b'<' | b'>')
        {
            let next = self.bytes[self.pos + 1];
            self.pos += 2;
            return Ok(match (byte, next) {
                (b'!', b'=') => Token::Ne,
                (b'=', b'=') => Token::Eq,
                (b'<', b'=') => Token::Le,
                (b'>', b'=') => Token::Ge,
                _ => return Err("invalid operator"),
            });
        }
        match byte {
            b'+' => {
                self.pos += 1;
                Ok(Token::Plus)
            }
            b'-' => {
                self.pos += 1;
                Ok(Token::Minus)
            }
            b'*' => {
                self.pos += 1;
                Ok(Token::Star)
            }
            b'/' => {
                self.pos += 1;
                Ok(Token::Slash)
            }
            b'(' => {
                self.pos += 1;
                Ok(Token::LParen)
            }
            b')' => {
                self.pos += 1;
                Ok(Token::RParen)
            }
            b',' => {
                self.pos += 1;
                Ok(Token::Comma)
            }
            b'<' => {
                self.pos += 1;
                Ok(Token::Lt)
            }
            b'>' => {
                self.pos += 1;
                Ok(Token::Gt)
            }
            _ if byte.is_ascii_alphabetic() || byte == b'_' => {
                let start = self.pos;
                while self
                    .bytes
                    .get(self.pos)
                    .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
                {
                    self.pos += 1;
                }
                let text = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid identifier")?;
                Ok(match text {
                    "and" => Token::And,
                    "or" => Token::Or,
                    "not" => Token::Not,
                    "if" => Token::If,
                    "else" => Token::Else,
                    _ => Token::Ident(text.to_owned()),
                })
            }
            _ => Err("invalid character"),
        }
    }
}

struct ExpressionValidator<'a> {
    variables: &'a [String],
    lexer: Lexer<'a>,
    token: Token,
    nodes: usize,
    depth: usize,
}

impl<'a> ExpressionValidator<'a> {
    fn new(expression: &'a str, variables: &'a [String]) -> PResult<Self> {
        let mut lexer = Lexer::new(expression);
        let token = lexer.next()?;
        Ok(Self {
            variables,
            lexer,
            token,
            nodes: 0,
            depth: 0,
        })
    }

    fn advance(&mut self) -> PResult<()> {
        self.token = self.lexer.next()?;
        Ok(())
    }

    fn enter(&mut self) -> PResult<()> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err("expression nesting is too deep");
        }
        self.depth += 1;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn node(&mut self) -> PResult<()> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            Err("expression has too many nodes")
        } else {
            Ok(())
        }
    }

    fn parse_expr(&mut self) -> PResult<()> {
        self.enter()?;
        let result = self.parse_expr_inner();
        self.leave();
        result
    }

    fn parse_expr_inner(&mut self) -> PResult<()> {
        self.parse_or()?;
        if matches!(&self.token, Token::If) {
            self.advance()?;
            self.parse_or()?;
            if !matches!(&self.token, Token::Else) {
                return Err("expected else");
            }
            self.advance()?;
            self.parse_expr()?;
            self.node()?;
        }
        Ok(())
    }

    fn parse_or(&mut self) -> PResult<()> {
        self.enter()?;
        let result = self.parse_or_inner();
        self.leave();
        result
    }

    fn parse_or_inner(&mut self) -> PResult<()> {
        self.parse_and()?;
        if matches!(&self.token, Token::Or) {
            self.advance()?;
            self.parse_or()?;
            self.node()?;
        }
        Ok(())
    }

    fn parse_and(&mut self) -> PResult<()> {
        self.enter()?;
        let result = self.parse_and_inner();
        self.leave();
        result
    }

    fn parse_and_inner(&mut self) -> PResult<()> {
        self.parse_not()?;
        if matches!(&self.token, Token::And) {
            self.advance()?;
            self.parse_and()?;
            self.node()?;
        }
        Ok(())
    }

    fn parse_not(&mut self) -> PResult<()> {
        self.enter()?;
        let result = self.parse_not_inner();
        self.leave();
        result
    }

    fn parse_not_inner(&mut self) -> PResult<()> {
        if matches!(&self.token, Token::Not) {
            self.advance()?;
            self.parse_not()?;
            return self.node();
        }
        self.parse_cmp()
    }

    fn cmp_op(&self) -> bool {
        matches!(
            &self.token,
            Token::Eq | Token::Ne | Token::Lt | Token::Le | Token::Gt | Token::Ge
        )
    }

    fn parse_cmp(&mut self) -> PResult<()> {
        self.parse_add()?;
        if !self.cmp_op() {
            return Ok(());
        }
        self.advance()?;
        self.parse_add()?;
        while self.cmp_op() {
            self.advance()?;
            self.parse_add()?;
        }
        self.node()
    }

    fn parse_add(&mut self) -> PResult<()> {
        self.parse_mul()?;
        loop {
            if matches!(&self.token, Token::Plus | Token::Minus) {
                self.advance()?;
                self.parse_mul()?;
                self.node()?;
            } else {
                return Ok(());
            }
        }
    }

    fn parse_mul(&mut self) -> PResult<()> {
        self.parse_unary()?;
        loop {
            if matches!(&self.token, Token::Star | Token::Slash) {
                self.advance()?;
                self.parse_unary()?;
                self.node()?;
            } else {
                return Ok(());
            }
        }
    }

    fn parse_unary(&mut self) -> PResult<()> {
        self.enter()?;
        let result = self.parse_unary_inner();
        self.leave();
        result
    }

    fn parse_unary_inner(&mut self) -> PResult<()> {
        match self.token.clone() {
            Token::Plus => {
                self.advance()?;
                self.parse_unary()
            }
            Token::Minus => {
                self.advance()?;
                self.parse_unary()?;
                self.node()
            }
            Token::LParen => {
                self.advance()?;
                self.parse_expr()?;
                if !matches!(&self.token, Token::RParen) {
                    return Err("expected closing parenthesis");
                }
                self.advance()?;
                Ok(())
            }
            Token::Number(_) => {
                self.advance()?;
                self.node()
            }
            Token::Ident(name) => {
                let name = name.clone();
                self.advance()?;
                if matches!(&self.token, Token::LParen) {
                    self.parse_call_args(&name)
                } else {
                    if !matches!(name.as_str(), "frame" | "pi" | "True" | "False")
                        && !self.variables.contains(&name)
                    {
                        return Err("unknown driver variable");
                    }
                    self.node()
                }
            }
            _ => Err("expected expression"),
        }
    }

    fn parse_call_args(&mut self, name: &str) -> PResult<()> {
        if !matches!(&self.token, Token::LParen) {
            return Err("expected function arguments");
        }
        self.advance()?;
        let mut count = 0usize;
        if matches!(&self.token, Token::RParen) {
            self.advance()?;
        } else {
            loop {
                if self.nodes >= MAX_NODES {
                    return Err("expression has too many nodes");
                }
                self.parse_expr()?;
                count += 1;
                if count > MAX_NODES {
                    return Err("too many function arguments");
                }
                match &self.token {
                    Token::Comma => self.advance()?,
                    Token::RParen => {
                        self.advance()?;
                        break;
                    }
                    _ => return Err("invalid function argument list"),
                }
            }
        }
        if !valid_function(name, count) {
            return Err("unknown function or wrong argument count");
        }
        self.node()
    }
}

fn valid_function(name: &str, count: usize) -> bool {
    if (name == "min" || name == "max") && count > 0 {
        return true;
    }
    matches!(
        (name, count),
        ("radians", 1)
            | ("degrees", 1)
            | ("abs", 1)
            | ("fabs", 1)
            | ("floor", 1)
            | ("ceil", 1)
            | ("trunc", 1)
            | ("int", 1)
            | ("round", 1)
            | ("sin", 1)
            | ("cos", 1)
            | ("tan", 1)
            | ("asin", 1)
            | ("acos", 1)
            | ("atan", 1)
            | ("atan2", 2)
            | ("exp", 1)
            | ("log", 1)
            | ("log", 2)
            | ("sqrt", 1)
            | ("pow", 2)
            | ("fmod", 2)
            | ("lerp", 3)
            | ("clamp", 1)
            | ("clamp", 3)
            | ("smoothstep", 3)
    )
}

fn simple_custom_property_path(path: &str) -> Option<String> {
    let inner = path.strip_prefix("[\"")?.strip_suffix("\"]")?;
    if inner.contains('\0') {
        return None;
    }
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            out.push(chars.next()?);
        } else if ch == '"' {
            return None;
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

fn driver_curve_path(curve: Value<'_>) -> String {
    if let Some(bytes) = curve.data("rna_path") {
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        return String::from_utf8_lossy(&bytes[..end]).into_owned();
    }
    curve.string("rna_path").to_owned()
}

fn pointer_bytes(header: Header, address: u64) -> Result<Vec<u8>> {
    match header.pointer_size {
        4 => {
            let value = u32::try_from(address)
                .map_err(|_| ShimError::range("pointer address does not fit 32 bits"))?;
            Ok(match header.endian {
                ba_blend::Endian::Little => value.to_le_bytes().to_vec(),
                ba_blend::Endian::Big => value.to_be_bytes().to_vec(),
            })
        }
        8 => Ok(match header.endian {
            ba_blend::Endian::Little => address.to_le_bytes().to_vec(),
            ba_blend::Endian::Big => address.to_be_bytes().to_vec(),
        }),
        _ => Err(ShimError::invalid("invalid pointer width")),
    }
}

fn target_field_span(dna: &Dna, field: &str) -> Result<(usize, usize, usize)> {
    let sdna = dna
        .find("DriverTarget")
        .ok_or_else(|| ShimError::unsupported("missing DriverTarget SDNA"))?;
    let target_size = dna
        .structure(sdna)
        .ok_or_else(|| ShimError::unsupported("missing DriverTarget SDNA"))?
        .size;
    let meta = dna
        .field(sdna, field)
        .ok_or_else(|| ShimError::unsupported(format!("missing DriverTarget.{field}")))?;
    Ok((target_size, meta.offset, meta.size))
}

fn write_target_bytes(
    e: &mut Edit<'_>,
    variable: Key,
    target_index: usize,
    field: &str,
    bytes: &[u8],
) -> Result<()> {
    if target_index >= DRIVER_TARGETS {
        return Err(ShimError::range("driver target index out of range"));
    }
    let (target_size, field_offset, field_size) = target_field_span(e.file.dna(), field)?;
    if bytes.len() != field_size {
        return Err(ShimError::invalid("driver target field width mismatch"));
    }
    let base = e.field(variable, "targets")?;
    let start = target_index
        .checked_mul(target_size)
        .and_then(|offset| offset.checked_add(field_offset))
        .ok_or_else(|| ShimError::range("driver target offset overflow"))?;
    let end = start
        .checked_add(bytes.len())
        .ok_or_else(|| ShimError::range("driver target offset overflow"))?;
    let dst = base
        .get_mut(start..end)
        .ok_or_else(|| ShimError::range("driver target outside storage"))?;
    dst.copy_from_slice(bytes);
    Ok(())
}

fn ensure_anim_data(e: &mut Edit<'_>, id_old: u64) -> Result<Key> {
    let id_key = Key::id(id_old);
    let value = e.value(id_key)?;
    if value.field("adt").is_none() {
        return Err(ShimError::unsupported(format!(
            "{} has no animation data",
            value.ty()
        )));
    }
    let adt_old = value.ptr("adt");
    if adt_old != 0 {
        let key = Key::data(id_old, adt_old);
        if e.value(key)?.ty() != "AnimData" {
            return Err(ShimError::invalid("invalid animation data"));
        }
        return Ok(key);
    }
    let adt = e.add(id_old, "AnimData", 1)?;
    e.ptr(id_key, "adt", adt.old)?;
    Ok(adt)
}

fn existing_anim_data(e: &mut Edit<'_>, id_old: u64) -> Result<Option<Key>> {
    let id_key = Key::id(id_old);
    let value = e.value(id_key)?;
    if value.field("adt").is_none() {
        return Ok(None);
    }
    let adt_old = value.ptr("adt");
    if adt_old == 0 {
        return Ok(None);
    }
    let key = Key::data(id_old, adt_old);
    if e.value(key)?.ty() != "AnimData" {
        return Err(ShimError::invalid("invalid animation data"));
    }
    Ok(Some(key))
}

fn delete_keys(e: &mut Edit<'_>, keys: &[Key]) {
    let mut seen = HashSet::new();
    for &key in keys {
        if seen.insert((key.owner, key.old)) {
            let _ = e.delete(key);
        }
    }
}

fn collect_variable_children(id_old: u64, channel: Value<'_>) -> Vec<Key> {
    let mut keys = Vec::new();
    for variable in channel.list("variables") {
        let var_key = Key::data(id_old, variable.old());
        keys.push(var_key);
        if let Some(targets) = variable.field("targets") {
            for target in 0..DRIVER_TARGETS {
                let Some(target) = targets.at(target) else {
                    break;
                };
                let path = target.ptr("rna_path");
                if path != 0 {
                    keys.push(Key::data(id_old, path));
                }
            }
        }
    }
    keys
}

impl NativeEngine {
    /// Resolve the owning ID for a driver operation and the RNA path prefix
    /// from that ID to `h` (empty when `h` is the ID itself).
    fn driver_owner(&self, h: Handle) -> Result<(u64, Handle, String)> {
        let value = self.value(h)?;
        let id_old = h.owner();
        if h.old() == id_old {
            return Ok((id_old, h, String::new()));
        }
        let id_handle = self.handle(Key::id(id_old))?;
        let owner = self
            .document()
            .get(id_old)
            .ok_or_else(|| ShimError::removed("missing owning ID"))?;
        let dna = owner.file().dna();
        let sdna = dna
            .find(owner.ty())
            .ok_or_else(|| ShimError::unsupported("missing owner SDNA"))?;
        let target_ty = value.ty();
        if let Some(structure) = dna.structure(sdna) {
            for field in &structure.fields {
                if !field.pointer {
                    continue;
                }
                let name = dna.field_name(field);
                if name.starts_with('_') || matches!(name, "id" | "adt" | "next" | "prev") {
                    continue;
                }
                if dna.type_name(field.ty) == target_ty
                    && owner.ptr(name) == h.old()
                    && !rna_field_name(name).is_empty()
                {
                    return Ok((id_old, id_handle, rna_field_name(name).to_owned()));
                }
            }
        }
        // Embedded node trees can be reached as Material.node_tree.
        if target_ty == "bNodeTree" && owner.ty() == "Material" && owner.ptr("nodetree") == h.old()
        {
            return Ok((id_old, id_handle, "node_tree".to_owned()));
        }
        Err(ShimError::unsupported(format!(
            "{} has no path from its owning ID",
            target_ty
        )))
    }

    fn driver_full_path(&self, h: Handle, path: &str) -> Result<(u64, Handle, String)> {
        validate_data_path(path)?;
        let (id_old, id_handle, prefix) = self.driver_owner(h)?;
        let full = if prefix.is_empty() {
            path.to_owned()
        } else {
            join_rna_path(&prefix, path)
        };
        Ok((id_old, id_handle, full))
    }

    fn driver_channel_key(&self, h: Handle) -> Result<Key> {
        let value = self.value(h)?;
        let key = match value.ty() {
            "ChannelDriver" => Key::data(h.owner(), h.old()),
            "FCurve" => {
                let driver_old = value.ptr("driver");
                if driver_old == 0 {
                    return Err(ShimError::missing("F-Curve has no driver"));
                }
                Key::data(h.owner(), driver_old)
            }
            _ => {
                return Err(ShimError::invalid(
                    "expected a driver F-Curve or ChannelDriver",
                ));
            }
        };
        let channel = key.value(self.document())?;
        if channel.ty() != "ChannelDriver" {
            return Err(ShimError::missing("invalid ChannelDriver"));
        }
        Ok(key)
    }

    fn variable_names(channel: Value<'_>) -> Vec<String> {
        channel
            .list("variables")
            .map(|variable| variable.string("name").to_owned())
            .collect()
    }

    fn validate_stored_expression(expression: &str, names: &[String]) -> Result<()> {
        validate_simple_expression(expression, names).map_err(|message| {
            ShimError::new(
                BA_ERR_DRIVER_UNSAFE,
                RNA_VALUE,
                format!("driver expression is not a simple expression: {message}"),
            )
        })
    }

    /// Add the driver F-Curve(s) for `path` (relative to `h`) and `index`.
    /// index -1 creates one curve per component for an array property, or the
    /// single curve for a scalar property. The returned handles name the new
    /// FCurve records in array-index order.
    pub fn driver_add(&mut self, h: Handle, path: &str, index: i32) -> Result<Vec<Handle>> {
        validate_data_path(path)?;
        self.writable(h)?;
        let (id_old, id_handle, full_path) = self.driver_full_path(h, path)?;
        let shape = match self.get_json(h, path) {
            Ok(shape) => shape,
            Err(error) => {
                if let Some(key) = simple_custom_property_path(path)
                    && h.old() == h.owner()
                {
                    self.idprop_get(h, &key)?
                } else {
                    return Err(error);
                }
            }
        };
        let array_len = match &shape {
            JsonValue::Array(values) => {
                if values.is_empty() {
                    return Err(ShimError::new(
                        BA_ERR_BLENDER,
                        RNA_TYPE,
                        format!("driver_add(): property {path:?} has no elements"),
                    ));
                }
                Some(values.len())
            }
            JsonValue::Bool(_) | JsonValue::Number(_) => None,
            _ => {
                return Err(ShimError::new(
                    BA_ERR_BLENDER,
                    RNA_TYPE,
                    format!("driver_add(): property {path:?} is not animatable"),
                ));
            }
        };
        let indices: Vec<i32> = match array_len {
            Some(len) => {
                if index == -1 {
                    (0..len).map(|i| i as i32).collect()
                } else if index < 0 || index as usize >= len {
                    return Err(ShimError::new(
                        BA_ERR_BLENDER,
                        RNA_TYPE,
                        format!(
                            "driver_add(): index out of range for {path:?} (array length {len})"
                        ),
                    ));
                } else {
                    vec![index]
                }
            }
            None => {
                if index == -1 || index == 0 {
                    vec![0]
                } else {
                    return Err(ShimError::new(
                        BA_ERR_BLENDER,
                        RNA_TYPE,
                        format!(
                            "driver_add(): index {index} was given while property {path:?} is not an array"
                        ),
                    ));
                }
            }
        };
        debug_assert_eq!(id_handle.old(), id_old);
        let path_owned = full_path.clone();
        let created: Vec<u64> = self.edit(move |e| {
            let existing: Vec<(String, i32)> = e
                .value(Key::id(id_old))?
                .follow("adt")
                .into_iter()
                .flat_map(|adt| adt.list("drivers"))
                .map(|curve| (driver_curve_path(curve), curve.int("array_index") as i32))
                .collect();
            let adt_key = ensure_anim_data(e, id_old)?;
            for &want in &indices {
                if existing.iter().any(|(existing_path, existing_index)| {
                    existing_path == &path_owned && *existing_index == want
                }) {
                    return Err(ShimError::new(
                        BA_ERR_BLENDER,
                        RNA_CALL,
                        format!(
                            "driver_add(): driver already exists for '{path_owned}' at index {want}"
                        ),
                    ));
                }
            }
            let mut curves = Vec::with_capacity(indices.len());
            for &array_index in &indices {
                let mut raw = path_owned.as_bytes().to_vec();
                raw.push(0);
                let path_key = e.raw(id_old, &raw)?;
                let channel = e.add(id_old, "ChannelDriver", 1)?;
                e.int(channel, "type", DRIVER_TYPE_SCRIPTED)?;
                e.floats(channel, "influence", &[1.0])?;
                e.int(channel, "flag", 0)?;
                let curve = e.add(id_old, "FCurve", 1)?;
                e.ptr(curve, "driver", channel.old)?;
                e.ptr(curve, "rna_path", path_key.old)?;
                e.int(curve, "array_index", i64::from(array_index))?;
                e.int(curve, "flag", 0)?;
                e.int(curve, "extend", 0)?;
                e.push(adt_key, "drivers", curve)?;
                curves.push(curve.old);
            }
            Ok(curves)
        })?;
        created
            .into_iter()
            .map(|old| self.handle(Key::data(id_old, old)))
            .collect()
    }

    /// Remove matching driver F-Curve(s) from `h`'s AnimData. A non-negative
    /// index removes that channel; -1 removes every channel for `path`.
    /// Returns whether at least one driver was removed.
    pub fn driver_remove(&mut self, h: Handle, path: &str, index: i32) -> Result<bool> {
        if index < -1 {
            return Err(ShimError::new(
                BA_ERR_BLENDER,
                RNA_TYPE,
                format!("driver_remove(): invalid index {index}"),
            ));
        }
        self.writable(h)?;
        let (id_old, _id_handle, full_path) = self.driver_full_path(h, path)?;
        self.edit(move |e| {
            let Some(adt_key) = existing_anim_data(e, id_old)? else {
                return Ok(false);
            };
            let mut matches = Vec::new();
            for curve in e.value(adt_key)?.list("drivers") {
                let curve_path = driver_curve_path(curve);
                let curve_index = curve.int("array_index") as i32;
                if curve_path != full_path || (index >= 0 && curve_index != index) {
                    continue;
                }
                let curve_old = curve.old();
                let path_old = curve.ptr("rna_path");
                let driver_old = curve.ptr("driver");
                let mut keys = vec![Key::data(id_old, curve_old)];
                if path_old != 0 {
                    keys.push(Key::data(id_old, path_old));
                }
                if driver_old != 0 {
                    let channel_key = Key::data(id_old, driver_old);
                    keys.push(channel_key);
                    if let Ok(channel) = e.value(channel_key)
                        && channel.ty() == "ChannelDriver"
                    {
                        keys.extend(collect_variable_children(id_old, channel));
                    }
                }
                matches.push((curve_old, keys));
            }
            if matches.is_empty() {
                return Ok(false);
            }
            for (curve_old, _) in &matches {
                e.unlink(adt_key, "drivers", Key::data(id_old, *curve_old))?;
            }
            let mut keys = Vec::new();
            for (_, child_keys) in matches {
                keys.extend(child_keys);
            }
            delete_keys(e, &keys);
            Ok(true)
        })
    }

    /// Set a simple driver expression. `curve` may name the F-Curve or its
    /// ChannelDriver. Expressions outside Blender's no-Python subset are
    /// rejected with `BA_ERR_DRIVER_UNSAFE`.
    pub fn driver_set_expression(&mut self, curve: Handle, expression: &str) -> Result<()> {
        self.writable(curve)?;
        let channel_key = self.driver_channel_key(curve)?;
        let names = Self::variable_names(channel_key.value(self.document())?);
        Self::validate_stored_expression(expression, &names)?;
        self.edit(move |e| e.string(channel_key, "expression", expression))
    }

    /// Convenience alias for setting an expression by F-Curve handle.
    pub fn set_driver_expression(&mut self, curve: Handle, expression: &str) -> Result<()> {
        self.driver_set_expression(curve, expression)
    }

    /// Add a variable to a driver and return its DriverVar handle.
    pub fn driver_variable_add(&mut self, driver: Handle, name: &str) -> Result<Handle> {
        validate_variable_name(name)?;
        self.writable(driver)?;
        let channel_key = self.driver_channel_key(driver)?;
        let id_old = channel_key.owner;
        let name_owned = name.to_owned();
        let variable_old = self.edit(move |e| {
            let variable = e.add(id_old, "DriverVar", 1)?;
            e.string(variable, "name", &name_owned)?;
            e.int(variable, "num_targets", 1)?;
            e.int(variable, "type", DRIVER_VAR_SINGLE_PROP)?;
            e.int(variable, "flag", 0)?;
            e.push(channel_key, "variables", variable)?;
            Ok(variable.old)
        })?;
        self.handle(Key::data(id_old, variable_old))
    }

    /// Add a variable using the default name `var`.
    pub fn driver_variable_new(&mut self, driver: Handle) -> Result<Handle> {
        self.driver_variable_add(driver, "var")
    }

    /// Rename a DriverVar, refusing names longer than the SDNA buffer.
    pub fn driver_set_variable_name(&mut self, variable: Handle, name: &str) -> Result<()> {
        validate_variable_name(name)?;
        self.writable(variable)?;
        let var_key = self.driver_variable_key(variable)?;
        self.edit(move |e| e.string(var_key, "name", name))
    }

    /// Set a DriverVar's type from its numeric enum value.
    pub fn driver_set_variable_type(&mut self, variable: Handle, kind: i32) -> Result<()> {
        if !(0..=4).contains(&kind) {
            return Err(ShimError::range("invalid driver variable type"));
        }
        self.writable(variable)?;
        let var_key = self.driver_variable_key(variable)?;
        self.edit(move |e| e.int(var_key, "type", i64::from(kind)))
    }

    /// Set a DriverVar's type from its bpy identifier.
    pub fn driver_set_variable_type_name(&mut self, variable: Handle, kind: &str) -> Result<()> {
        let value = match kind {
            "SINGLE_PROP" | "single_prop" => 0,
            "TRANSFORMS" | "transforms" => 1,
            "ROTATION_DIFF" | "ROTATION" | "rotation_diff" | "rotation" => 2,
            "LOC_DIFF" | "loc_diff" => 3,
            "CONTEXT_PROP" | "context_prop" => 4,
            _ => {
                return Err(ShimError::value(format!(
                    "unknown driver variable type {kind:?}"
                )));
            }
        };
        self.driver_set_variable_type(variable, value)
    }

    /// Remove a DriverVar from its containing ChannelDriver and free its
    /// target path strings.
    pub fn driver_variable_remove(&mut self, variable: Handle) -> Result<bool> {
        self.writable(variable)?;
        let var_key = self.driver_variable_key(variable)?;
        let Some((_, channel_key, _names, _expression)) = self.variable_parent(variable)? else {
            return Ok(false);
        };
        let id_old = var_key.owner;
        let children = {
            let var = self.value(variable)?;
            let mut keys = Vec::new();
            if let Some(targets) = var.field("targets") {
                for target in 0..DRIVER_TARGETS {
                    let Some(target) = targets.at(target) else {
                        break;
                    };
                    let path = target.ptr("rna_path");
                    if path != 0 {
                        keys.push(Key::data(id_old, path));
                    }
                }
            }
            keys
        };
        self.edit(move |e| {
            e.unlink(channel_key, "variables", var_key)?;
            let mut keys = children;
            keys.push(var_key);
            delete_keys(e, &keys);
            Ok(true)
        })
    }

    /// Set both the target ID and data path of `variable.targets[index]`.
    /// A None id clears the target; an empty path clears the path string.
    pub fn driver_set_target(
        &mut self,
        variable: Handle,
        target_index: usize,
        id: Option<Handle>,
        data_path: &str,
    ) -> Result<()> {
        self.write_target_changes(variable, target_index, Some(id), Some(data_path))
    }

    /// Set or clear only the target ID of `variable.targets[index]`.
    pub fn driver_set_target_id(
        &mut self,
        variable: Handle,
        target_index: usize,
        id: Option<Handle>,
    ) -> Result<()> {
        self.write_target_changes(variable, target_index, Some(id), None)
    }

    /// Set or clear only the target RNA data path of `variable.targets[index]`.
    pub fn driver_set_target_path(
        &mut self,
        variable: Handle,
        target_index: usize,
        data_path: &str,
    ) -> Result<()> {
        self.write_target_changes(variable, target_index, None, Some(data_path))
    }

    fn write_target_changes(
        &mut self,
        variable: Handle,
        target_index: usize,
        id: Option<Option<Handle>>,
        data_path: Option<&str>,
    ) -> Result<()> {
        if target_index >= DRIVER_TARGETS {
            return Err(ShimError::range("driver target index out of range"));
        }
        self.writable(variable)?;
        let var_key = self.driver_variable_key(variable)?;
        if let Some(id) = id
            && let Some(id_handle) = id
        {
            let value = self.value(id_handle)?;
            if id_handle.old() != id_handle.owner() {
                return Err(ShimError::invalid(format!(
                    "driver target must be a datablock, not {}",
                    value.ty()
                )));
            }
        }
        if let Some(path) = data_path
            && (path.contains('\0') || path.len() > MAX_DRIVER_PATH_BYTES)
        {
            return Err(ShimError::value("invalid driver target data path"));
        }
        let owner_old = variable.owner();
        self.edit(move |e| {
            let header = e.file.header();
            if let Some(id) = id {
                let address = id.map_or(0, Handle::old);
                let bytes = pointer_bytes(header, address)?;
                write_target_bytes(e, var_key, target_index, "id", &bytes)?;
            }
            if let Some(path) = data_path {
                let old_path = {
                    let var = e.value(var_key)?;
                    var.field("targets")
                        .and_then(|targets| targets.at(target_index))
                        .map_or(0, |target| target.ptr("rna_path"))
                };
                let new_path = if path.is_empty() {
                    0
                } else {
                    let mut raw = path.as_bytes().to_vec();
                    raw.push(0);
                    e.raw(owner_old, &raw)?.old
                };
                let bytes = pointer_bytes(header, new_path)?;
                write_target_bytes(e, var_key, target_index, "rna_path", &bytes)?;
                if old_path != 0 && old_path != new_path {
                    let _ = e.delete(Key::data(owner_old, old_path));
                }
            }
            let current = e.value(var_key)?.int("num_targets").max(0) as usize;
            if target_index >= current {
                let wanted = (target_index + 1).min(DRIVER_TARGETS) as i64;
                e.int(var_key, "num_targets", wanted)?;
            }
            Ok(())
        })
    }

    fn driver_variable_key(&self, variable: Handle) -> Result<Key> {
        let value = self.value(variable)?;
        if value.ty() != "DriverVar" {
            return Err(ShimError::invalid("expected a driver variable"));
        }
        Ok(Key::data(variable.owner(), variable.old()))
    }

    fn variable_parent(&self, variable: Handle) -> Result<Option<VariableParent>> {
        let var_old = variable.old();
        let owner_old = variable.owner();
        let owner = self
            .document()
            .get(owner_old)
            .ok_or_else(|| ShimError::removed("missing owning ID"))?;
        let adt_old = owner.ptr("adt");
        if adt_old == 0 {
            return Ok(None);
        }
        let Some(adt) = owner.follow("adt").filter(|adt| adt.ty() == "AnimData") else {
            return Ok(None);
        };
        for curve in adt.list("drivers") {
            let Some(channel) = curve.follow("driver").filter(|d| d.ty() == "ChannelDriver") else {
                continue;
            };
            let mut found = false;
            let mut names = Vec::new();
            for var in channel.list("variables") {
                if var.old() == var_old {
                    found = true;
                }
                names.push(var.string("name").to_owned());
            }
            if found {
                return Ok(Some((
                    owner_old,
                    Key::data(owner_old, channel.old()),
                    names,
                    channel.string("expression").to_owned(),
                )));
            }
        }
        Ok(None)
    }

    fn active_action_name(&self, id_old: u64, data_path: &str, index: i32) -> Option<String> {
        let file = self.document();
        let id = file.get(id_old)?;
        let data = ba_blend::rig::anim_data(id)?;
        let action_old = data.action;
        if action_old == 0 {
            return None;
        }
        let action = file.actions().find(|action| action.old == action_old)?;
        if !action_animates(&action, data.slot_handle, data_path, index) {
            return None;
        }
        Some(action.name)
    }

    fn id_label(&self, id_old: u64) -> String {
        let Some(id) = self.document().get(id_old) else {
            return "an ID".to_owned();
        };
        let kind = match id.ty() {
            "Object" => "Object",
            "Mesh" => "Mesh",
            "Material" => "Material",
            "Lamp" => "Light",
            "bNodeTree" => "Node Tree",
            "Scene" => "Scene",
            "World" => "World",
            "Camera" => "Camera",
            "Image" => "Image",
            "bArmature" => "Armature",
            "Collection" => "Collection",
            "Action" => "Action",
            "Key" => "Key",
            "Text" => "Text",
            other => other,
        };
        format!("{kind} '{}'", id.id_name())
    }

    /// Remember a write to a property that an active action F-Curve still
    /// animates. Non-animated writes are ignored. The report's entries are
    /// emitted by `animated_writes`.
    pub fn note_animated_write(&mut self, h: Handle, data_path: &str, index: i32) {
        let id_old = h.owner();
        let full_path = match self.driver_owner(h) {
            Ok((_, _, prefix)) if !prefix.is_empty() => join_rna_path(&prefix, data_path),
            _ => data_path.to_owned(),
        };
        if self.active_action_name(id_old, &full_path, index).is_none() {
            return;
        }
        let guard = &mut self.doc.pending_writes;
        if guard.iter().any(|entry| {
            entry.owner_id == id_old && entry.index == index && entry.data_path == full_path
        }) {
            return;
        }
        guard.push(PendingAnimWrite {
            owner_id: id_old,
            index,
            data_path: full_path,
        });
    }

    /// Report pending writes over F-Curve-animated properties in the format
    /// consumed by script.run's warnings: objects with id, data_path, index
    /// and action. Entries whose action or target ID disappeared are skipped.
    pub fn animated_writes(&self) -> Vec<JsonValue> {
        let mut out = Vec::new();
        for entry in &self.doc.pending_writes {
            let Some(action) =
                self.active_action_name(entry.owner_id, &entry.data_path, entry.index)
            else {
                continue;
            };
            out.push(json!({
                "id": self.id_label(entry.owner_id),
                "data_path": entry.data_path,
                "index": entry.index,
                "action": action,
            }));
        }
        out
    }

    /// Take the pending animated-write report and clear it for this document.
    pub fn take_animated_writes(&mut self) -> Vec<JsonValue> {
        let report = self.animated_writes();
        self.clear_animated_writes();
        report
    }

    /// Clear pending animated-write entries (for example on a frame change
    /// or at the end of a script run).
    pub fn clear_animated_writes(&mut self) {
        self.doc.pending_writes.clear();
    }
}

fn validate_variable_name(name: &str) -> Result<()> {
    if name.is_empty() || name.contains('\0') || name.len() > MAX_DRIVER_VARIABLE_NAME_BYTES {
        return Err(ShimError::value(format!(
            "driver variable name must be 1..={MAX_DRIVER_VARIABLE_NAME_BYTES} bytes"
        )));
    }
    Ok(())
}

fn curve_matches(curve: &ba_blend::rig::FCurve, data_path: &str, index: i32) -> bool {
    if curve.flag & (FCURVE_MUTED | FCURVE_DISABLED) != 0 {
        return false;
    }
    if curve.rna_path != data_path || curve.keyframes.is_empty() {
        return false;
    }
    index < 0 || curve.array_index == index
}

fn action_animates(
    action: &ba_blend::rig::Action,
    slot_handle: i32,
    data_path: &str,
    index: i32,
) -> bool {
    if action.layers.is_empty() {
        return action
            .fcurves
            .iter()
            .any(|curve| curve_matches(curve, data_path, index));
    }
    for layer in &action.layers {
        if layer.influence <= 0.0 {
            continue;
        }
        for strip in &layer.strips {
            if strip.strip_type != 0 {
                continue;
            }
            for bag in &strip.channelbags {
                if slot_handle != 0 && bag.slot_handle != slot_handle {
                    continue;
                }
                if bag
                    .fcurves
                    .iter()
                    .any(|curve| curve_matches(curve, data_path, index))
                {
                    return true;
                }
            }
        }
    }
    false
}

#[derive(Clone, Debug)]
pub(super) struct PendingAnimWrite {
    owner_id: u64,
    data_path: String,
    index: i32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::{BA_ERR_DRIVER_UNSAFE, Kind, RNA_DRIVEN};
    use serde_json::json;

    fn factory_engine() -> NativeEngine {
        let bytes = super::super::ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()
        .unwrap();
        NativeEngine::from_bytes(&bytes).unwrap()
    }

    fn variable_string(target: Value<'_>, field: &str) -> String {
        let bytes = target.data(field).unwrap_or_default();
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).into_owned()
    }

    #[test]
    fn expression_validation_matches_simple_subset() {
        let names = vec!["k".to_owned()];
        for expression in [
            "0",
            "frame * 2 + 1",
            "k",
            "clamp(k, 0, 1)",
            "sin(pi / 2) if frame > 3 else max(1, 2, 3)",
            "sqrt(abs(-4)) / 2",
            "1 < frame < 10",
        ] {
            assert!(
                driver_expression_is_simple(expression, &names),
                "{expression:?} should be a simple expression"
            );
        }
        for expression in [
            "__import__('os').getcwd()",
            "len([1, 2, 3])",
            "eval('1')",
            "k ** 2",
            "k.foo",
            "__import__",
            "1 +",
            "1 if 2",
            "sqrt(1, 2)",
        ] {
            assert!(
                !driver_expression_is_simple(expression, &names),
                "{expression:?} should be refused"
            );
        }
        assert!(driver_expression_is_simple("", &names));
        let long = format!("1{}", "+1".repeat(130));
        assert!(!driver_expression_is_simple(&long, &names));
    }

    #[test]
    fn driver_add_set_and_remove_roundtrip_sdna() {
        let mut engine = factory_engine();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let camera = engine.find(Kind::Object, "Camera").unwrap();
        engine.idprop_set(camera, "k", json!(2.0)).unwrap();

        let curves = engine.driver_add(cube, "location", 0).unwrap();
        assert_eq!(curves.len(), 1);
        let curve = curves[0];
        assert_eq!(engine.kind(curve).unwrap(), Kind::FCurve);
        let channel = engine.ptr(curve, "driver").unwrap().expect("driver ptr");
        assert_eq!(engine.value(channel).unwrap().ty(), "ChannelDriver");
        let variable = engine.driver_variable_add(channel, "k").unwrap();
        engine.driver_set_expression(curve, "k * 2 + 1").unwrap();
        engine
            .driver_set_target(variable, 0, Some(camera), "[\"k\"]")
            .unwrap();

        let bytes = engine.exact_save().to_vec();
        let reopened = NativeEngine::from_bytes(&bytes).unwrap();
        let cube_old = reopened.find(Kind::Object, "Cube").unwrap().old();
        let camera_old = reopened.find(Kind::Object, "Camera").unwrap().old();
        let object = reopened.document().get(cube_old).unwrap();
        let adt = object.follow("adt").unwrap();
        let stored: Vec<_> = adt.list("drivers").collect();
        assert_eq!(stored.len(), 1);
        let stored_curve = stored[0];
        assert_eq!(stored_curve.ty(), "FCurve");
        assert_eq!(driver_curve_path(stored_curve), "location");
        assert_eq!(stored_curve.int("array_index"), 0);
        assert_eq!(stored_curve.int("totvert"), 0);
        let stored_driver = stored_curve.follow("driver").unwrap();
        assert_eq!(stored_driver.ty(), "ChannelDriver");
        assert_eq!(stored_driver.int("type"), 1);
        assert_eq!(stored_driver.float("influence"), 1.0);
        assert_eq!(stored_driver.string("expression"), "k * 2 + 1");
        let variables: Vec<_> = stored_driver.list("variables").collect();
        assert_eq!(variables.len(), 1);
        assert_eq!(variables[0].string("name"), "k");
        assert_eq!(variables[0].int("num_targets"), 1);
        let target = variables[0].field("targets").unwrap().at(0).unwrap();
        assert_eq!(target.ptr("id"), camera_old);
        assert_eq!(variable_string(target, "rna_path"), "[\"k\"]");
        // The stored driver parses with ba-anim's native evaluator.
        ba_anim::driver::Drivers::read(object).unwrap();
        let mut reopened = reopened;
        let cube = reopened.find(Kind::Object, "Cube").unwrap();
        assert!(reopened.driver_remove(cube, "location", 0).unwrap());
        assert!(!reopened.driver_remove(cube, "location", 0).unwrap());
        let object = reopened.document().get(cube_old).unwrap();
        let adt = object.follow("adt").unwrap();
        assert_eq!(adt.list("drivers").count(), 0);
        assert_eq!(adt.ptr("drivers.first"), 0);
        assert_eq!(adt.ptr("drivers.last"), 0);
    }

    #[test]
    fn array_driver_add_and_remove_all_channels() {
        let mut engine = factory_engine();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let curves = engine.driver_add(cube, "scale", -1).unwrap();
        assert_eq!(curves.len(), 3);
        for (index, curve) in curves.iter().enumerate() {
            assert_eq!(
                engine.value(*curve).unwrap().int("array_index"),
                index as i64
            );
            engine.driver_set_expression(*curve, "2").unwrap();
        }
        assert!(engine.driver_remove(cube, "scale", -1).unwrap());
        assert_eq!(engine.driver_add(cube, "scale", 2).unwrap().len(), 1);
        assert!(!engine.driver_remove(cube, "scale", 0).unwrap());
        assert!(engine.driver_remove(cube, "scale", 2).unwrap());
        assert!(engine.driver_add(cube, "location", 3).is_err());
        assert!(engine.driver_add(cube, "location", -2).is_err());
    }

    #[test]
    fn unsafe_expression_is_refused_without_mutating_document() {
        let mut engine = factory_engine();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let curve = engine.driver_add(cube, "location", 0).unwrap()[0];
        engine.driver_set_expression(curve, "frame * 2").unwrap();
        let before = engine.exact_save().to_vec();
        for expression in [
            "__import__('os').getcwd()",
            "len([1, 2, 3])",
            "eval('frame')",
            "unknown_variable + 1",
            "1 / 0 +",
        ] {
            let error = engine.driver_set_expression(curve, expression).unwrap_err();
            assert_eq!(error.code, BA_ERR_DRIVER_UNSAFE, "{expression}: {error:?}");
            assert_eq!(
                error.protocol_code(),
                ba_protocol::ErrorCode::DriverUnsafe,
                "{expression}"
            );
        }
        assert_eq!(engine.exact_save(), before.as_slice());
        assert_eq!(
            engine
                .value(curve)
                .unwrap()
                .follow("driver")
                .unwrap()
                .string("expression"),
            "frame * 2"
        );
    }

    #[test]
    fn driven_property_write_is_rejected() {
        let mut engine = factory_engine();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        engine.idprop_set(cube, "gain", json!(1.0)).unwrap();
        let curve = engine.driver_add(cube, "[\"gain\"]", 0).unwrap()[0];
        engine.driver_set_expression(curve, "2").unwrap();
        let error = engine.check_driven(cube, "[\"gain\"]").unwrap_err();
        assert_eq!(error.kind, RNA_DRIVEN);
        let error = engine.idprop_set(cube, "gain", json!(5.0)).unwrap_err();
        assert_eq!(error.kind, RNA_DRIVEN);
        // Removing the driver releases the property again.
        assert!(engine.driver_remove(cube, "[\"gain\"]", 0).unwrap());
        engine.idprop_set(cube, "gain", json!(5.0)).unwrap();
        assert_eq!(engine.idprop_get(cube, "gain").unwrap(), json!(5.0));
    }

    #[test]
    fn driver_targets_and_variables_roundtrip() {
        let mut engine = factory_engine();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let camera = engine.find(Kind::Object, "Camera").unwrap();
        let curve = engine.driver_add(cube, "rotation_euler", -1).unwrap()[0];
        let channel = engine.ptr(curve, "driver").unwrap().unwrap();
        let variable = engine.driver_variable_add(channel, "t").unwrap();
        engine
            .driver_set_variable_type_name(variable, "TRANSFORMS")
            .unwrap();
        engine
            .driver_set_target(variable, 0, Some(camera), "rotation_euler")
            .unwrap();
        engine
            .driver_set_target_path(variable, 0, "rotation_euler")
            .unwrap();
        engine.driver_set_expression(curve, "t").unwrap();
        let bad = engine.driver_set_expression(curve, "len([t])").unwrap_err();
        assert_eq!(bad.code, BA_ERR_DRIVER_UNSAFE);
        engine.driver_set_variable_name(variable, "u").unwrap();
        engine.driver_set_expression(curve, "u * 2").unwrap();
        let bytes = engine.exact_save().to_vec();
        let reopened = NativeEngine::from_bytes(&bytes).unwrap();
        let camera_old = reopened.find(Kind::Object, "Camera").unwrap().old();
        let cube_old = reopened.find(Kind::Object, "Cube").unwrap().old();
        let object = reopened.document().get(cube_old).unwrap();
        let driver = object
            .follow("adt")
            .unwrap()
            .list("drivers")
            .next()
            .unwrap();
        let channel = driver.follow("driver").unwrap();
        let variable = channel.list("variables").next().unwrap();
        assert_eq!(variable.string("name"), "u");
        assert_eq!(channel.string("expression"), "u * 2");
        assert_eq!(variable.int("type"), 1);
        let target = variable.field("targets").unwrap().at(0).unwrap();
        assert_eq!(target.ptr("id"), camera_old);
        assert_eq!(variable_string(target, "rna_path"), "rotation_euler");
    }

    #[test]
    fn animated_write_report_tracks_active_action_curve() {
        let mut engine = factory_engine();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        engine
            .keyframe_insert(cube, "location", 0, Some(1.0))
            .unwrap();
        engine.note_animated_write(cube, "location", 0);
        let report = engine.animated_writes();
        assert_eq!(report.len(), 1);
        assert_eq!(report[0]["id"], json!("Object 'Cube'"));
        assert_eq!(report[0]["data_path"], json!("location"));
        assert_eq!(report[0]["index"], json!(0));
        assert!(
            report[0]["action"]
                .as_str()
                .is_some_and(|name| !name.is_empty()),
            "{report:?}"
        );
        assert_eq!(engine.take_animated_writes().len(), 1);
        assert!(engine.animated_writes().is_empty());
    }
}
