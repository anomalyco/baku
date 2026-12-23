//! Minimal zero-dependency XML DOM parser for SVG documents.

#[derive(Debug)]
pub struct Node {
    pub name: String,
    attrs: Vec<(String, String)>,
    pub children: Vec<usize>,
}

impl Node {
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

pub struct Dom {
    pub nodes: Vec<Node>,
    pub root: usize,
}

pub const MAX_DEPTH: usize = 256;
pub const MAX_ELEMENTS: usize = 250_000;

fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp + 1..];
        let Some(semi) = rest.find(';') else {
            out.push('&');
            break;
        };
        let ent = &rest[..semi];
        rest = &rest[semi + 1..];
        match ent {
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "amp" => out.push('&'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                if let Some(ch) = u32::from_str_radix(&ent[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
                {
                    out.push(ch);
                }
            }
            _ if ent.starts_with('#') => {
                if let Some(ch) = ent[1..].parse::<u32>().ok().and_then(char::from_u32) {
                    out.push(ch);
                }
            }
            _ => {
                out.push('&');
                out.push_str(ent);
                out.push(';');
            }
        }
    }
    out.push_str(rest);
    out
}

pub fn parse_document(text: &str) -> Result<Dom, String> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;
    let mut nodes: Vec<Node> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut root: Option<usize> = None;

    while pos < len {
        let Some(lt_rel) = text[pos..].find('<') else {
            break;
        };
        pos += lt_rel + 1;
        if pos >= len {
            return Err("XML parse error: unexpected EOF after '<'".into());
        }
        // Comments <!-- ... -->
        if text[pos..].starts_with("!--") {
            let end = text[pos + 3..]
                .find("-->")
                .ok_or("XML parse error: unterminated comment")?;
            pos += 3 + end + 3;
            continue;
        }
        // CDATA <![CDATA[ ... ]]>
        if text[pos..].starts_with("![CDATA[") {
            let end = text[pos + 8..]
                .find("]]>")
                .ok_or("XML parse error: unterminated CDATA")?;
            pos += 8 + end + 3;
            continue;
        }
        // Processing instructions <? ... ?>
        if bytes[pos] == b'?' {
            let end = text[pos + 1..]
                .find("?>")
                .ok_or("XML parse error: unterminated processing instruction")?;
            pos += 1 + end + 2;
            continue;
        }
        // DOCTYPE / declarations <! ... >
        if bytes[pos] == b'!' {
            let mut depth = 1usize;
            pos += 1;
            while pos < len && depth > 0 {
                match bytes[pos] {
                    b'<' => depth += 1,
                    b'>' => depth -= 1,
                    _ => {}
                }
                pos += 1;
            }
            continue;
        }
        // Closing tag </name>
        if bytes[pos] == b'/' {
            pos += 1;
            let end = text[pos..]
                .find('>')
                .ok_or("XML parse error: unterminated closing tag")?;
            let close_name = text[pos..pos + end].trim().to_ascii_lowercase();
            pos += end + 1;
            let open_idx = stack
                .pop()
                .ok_or_else(|| format!("XML parse error: unexpected closing tag </{close_name}>"))?;
            if nodes[open_idx].name != close_name {
                return Err(format!(
                    "XML parse error: mismatched tag </{close_name}> for <{}>",
                    nodes[open_idx].name
                ));
            }
            continue;
        }

        // Opening or self-closing tag
        if stack.len() >= MAX_DEPTH {
            return Err(format!("XML nesting exceeds {MAX_DEPTH}"));
        }
        if nodes.len() >= MAX_ELEMENTS {
            return Err(format!("XML element count exceeds {MAX_ELEMENTS}"));
        }
        let name_start = pos;
        while pos < len
            && !bytes[pos].is_ascii_whitespace()
            && bytes[pos] != b'>'
            && bytes[pos] != b'/'
        {
            pos += 1;
        }
        let name = text[name_start..pos].to_ascii_lowercase();
        if name.is_empty() {
            return Err("XML parse error: empty element name".into());
        }
        let mut attrs = Vec::new();
        let mut self_closing = false;
        loop {
            while pos < len && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos >= len {
                return Err(format!("XML parse error: unterminated tag <{name}>"));
            }
            if bytes[pos] == b'>' {
                pos += 1;
                break;
            }
            if bytes[pos] == b'/' {
                pos += 1;
                if pos >= len || bytes[pos] != b'>' {
                    return Err(format!("XML parse error: expected '/>' in <{name}>"));
                }
                pos += 1;
                self_closing = true;
                break;
            }
            let attr_start = pos;
            while pos < len
                && !bytes[pos].is_ascii_whitespace()
                && bytes[pos] != b'='
                && bytes[pos] != b'>'
                && bytes[pos] != b'/'
            {
                pos += 1;
            }
            let key = text[attr_start..pos].to_owned();
            while pos < len && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos >= len || bytes[pos] != b'=' {
                return Err(format!("XML parse error: expected '=' after attribute '{key}'"));
            }
            pos += 1;
            while pos < len && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos >= len || (bytes[pos] != b'"' && bytes[pos] != b'\'') {
                return Err(format!(
                    "XML parse error: expected quote for attribute '{key}'"
                ));
            }
            let quote = bytes[pos];
            pos += 1;
            let val_start = pos;
            while pos < len && bytes[pos] != quote {
                pos += 1;
            }
            if pos >= len {
                return Err(format!(
                    "XML parse error: unterminated attribute value for '{key}'"
                ));
            }
            let value = unescape(&text[val_start..pos]);
            pos += 1;
            attrs.push((key, value));
        }

        let idx = nodes.len();
        nodes.push(Node {
            name,
            attrs,
            children: Vec::new(),
        });
        if let Some(&parent) = stack.last() {
            nodes[parent].children.push(idx);
        } else if root.is_none() {
            root = Some(idx);
        }
        if !self_closing {
            stack.push(idx);
        }
    }
    if !stack.is_empty() {
        return Err(format!(
            "XML parse error: unclosed element <{}>",
            nodes[*stack.last().unwrap()].name
        ));
    }
    let root = root.ok_or("XML document has no root element")?;
    Ok(Dom { nodes, root })
}