//! The SVG document tree: a small XML DOM on quick-xml, with the attribute lookups the
//! stock importer's minidom nodes offer (getAttribute by literal name, tagName lowercased).
//!
//! Namespace prefixes are kept as written (stock parses namespace-unaware, so `xlink:href` is
//! an attribute named exactly that, and `svg:path` is an element whose name loses its prefix
//! only when a geometry class is chosen).

use quick_xml::Reader;
use quick_xml::events::Event;

/// One element: its lowercased qualified tag name, its attributes as written, and its child
/// elements (text, comments and processing instructions are not part of the SVG geometry).
#[derive(Debug)]
pub struct Node {
    pub name: String,
    attrs: Vec<(String, String)>,
    pub children: Vec<usize>,
}

impl Node {
    /// `node.getAttribute(name)`: the attribute's value, or the empty string when absent.
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

/// A parsed document: every element in document order, the root's index.
pub struct Dom {
    pub nodes: Vec<Node>,
    pub root: usize,
}

/// Parses an SVG file's bytes as XML. Malformed XML is an error, as expat's is for stock,
/// including expat's namespace check: a prefix on an element or attribute must be declared.
pub fn parse_document(text: &str) -> Result<Dom, String> {
    let mut reader = Reader::from_str(text);
    let mut nodes: Vec<Node> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    // Declared prefixes in scope, innermost last.
    let mut scopes: Vec<Vec<String>> = Vec::new();
    let mut root: Option<usize> = None;
    loop {
        match reader.read_event() {
            Err(error) => {
                return Err(format!(
                    "XML parse error at byte {}: {error}",
                    reader.buffer_position()
                ));
            }
            Ok(Event::Eof) => break,
            Ok(Event::Start(start)) => {
                let declared = check_prefixes(&scopes, &start)?;
                let index = push_node(&mut nodes, &start)?;
                if let Some(parent) = stack.last() {
                    nodes[*parent].children.push(index);
                } else if root.replace(index).is_some() {
                    return Err("XML document has more than one root element".into());
                }
                stack.push(index);
                scopes.push(declared);
            }
            Ok(Event::Empty(start)) => {
                check_prefixes(&scopes, &start)?;
                let index = push_node(&mut nodes, &start)?;
                if let Some(parent) = stack.last() {
                    nodes[*parent].children.push(index);
                } else if root.replace(index).is_some() {
                    return Err("XML document has more than one root element".into());
                }
            }
            Ok(Event::End(_)) => {
                stack.pop();
                scopes.pop();
            }
            Ok(Event::Text(text)) => {
                // expat refuses text outside the root element.
                if stack.is_empty() && !text.trim().is_empty() {
                    return Err("XML text outside the root element".into());
                }
            }
            Ok(_) => {}
        }
    }
    let root = root.ok_or_else(|| "XML document has no root element".to_owned())?;
    Ok(Dom { nodes, root })
}

fn prefix_of(name: &str) -> Option<&str> {
    name.split_once(':').map(|(prefix, _)| prefix)
}

/// expat's namespace well-formedness: every prefix an element or attribute uses is declared,
/// except the predefined xml and the xmlns declaration prefix itself.
fn check_prefixes(
    scopes: &[Vec<String>],
    start: &quick_xml::events::BytesStart<'_>,
) -> Result<Vec<String>, String> {
    let mut declared: Vec<String> = Vec::new();
    fn check(scopes: &[Vec<String>], declared: &[String], prefix: &str) -> Result<(), String> {
        if prefix == "xml" || prefix == "xmlns" || declared.iter().any(|p| p == prefix) {
            return Ok(());
        }
        if scopes.iter().any(|scope| scope.iter().any(|p| p == prefix)) {
            return Ok(());
        }
        Err(format!("unbound prefix: {prefix}"))
    }
    // Declarations apply to the whole start tag, wherever they are written in it.
    for attribute in start.attributes() {
        let attribute = attribute.map_err(|e| format!("XML attribute error: {e}"))?;
        let key = attribute.key.as_ref();
        if let Some(declared_prefix) = key.strip_prefix("xmlns:") {
            if declared_prefix.is_empty() {
                return Err("empty namespace declaration prefix".into());
            }
            declared.push(declared_prefix.to_owned());
        }
    }
    let name = start.name();
    let name = name.as_ref();
    if let Some(prefix) = prefix_of(name) {
        check(scopes, &declared, prefix)?;
    }
    for attribute in start.attributes() {
        let attribute = attribute.map_err(|e| format!("XML attribute error: {e}"))?;
        let key = attribute.key.as_ref();
        if let Some(prefix) = prefix_of(key)
            && prefix != "xmlns"
        {
            check(scopes, &declared, prefix)?;
        }
    }
    Ok(declared)
}

fn push_node(
    nodes: &mut Vec<Node>,
    start: &quick_xml::events::BytesStart<'_>,
) -> Result<usize, String> {
    let name = start.name().as_ref().to_ascii_lowercase();
    let mut attrs = Vec::new();
    for attribute in start.attributes() {
        let attribute = attribute.map_err(|e| format!("XML attribute error: {e}"))?;
        let key = attribute.key.as_ref().to_owned();
        let value = attribute
            .normalized_value(quick_xml::XmlVersion::Implicit1_0)
            .map_err(|e| format!("XML attribute value error: {e}"))?
            .into_owned();
        attrs.push((key, value));
    }
    let index = nodes.len();
    nodes.push(Node {
        name,
        attrs,
        children: Vec::new(),
    });
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_elements_attributes_and_children() {
        let dom = parse_document(
            r##"<?xml version="1.0"?>
            <!-- a comment -->
            <svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="4cm" viewBox="0,0,10,10">
              <g id="a &amp; b"><path d="M 0 0 L 1 1" fill="none"/><text>hi</text></g>
              <use xlink:href="#a"/>
            </svg>"##,
        )
        .unwrap();
        assert_eq!(dom.nodes[dom.root].name, "svg");
        assert_eq!(dom.nodes[dom.root].attr("width"), Some("4cm"));
        assert_eq!(dom.nodes[dom.root].attr("viewBox"), Some("0,0,10,10"));
        assert_eq!(dom.nodes[dom.root].children.len(), 2);
        let group = dom.nodes[dom.root].children[0];
        assert_eq!(dom.nodes[group].name, "g");
        assert_eq!(dom.nodes[group].attr("id"), Some("a & b"));
        assert_eq!(dom.nodes[group].children.len(), 2);
        assert_eq!(dom.nodes[dom.nodes[group].children[1]].name, "text");
        let use_node = dom.nodes[dom.root].children[1];
        assert_eq!(dom.nodes[use_node].name, "use");
        assert_eq!(dom.nodes[use_node].attr("xlink:href"), Some("#a"));
    }

    #[test]
    fn rejects_malformed_xml() {
        assert!(parse_document("").is_err());
        assert!(parse_document("<svg><g></svg>").is_err());
        assert!(parse_document("not xml at all").is_err());
        assert!(parse_document("<svg/><svg/>").is_err());
        assert!(parse_document("<svg><use xlink:href='#a'/></svg>").is_err());
        assert!(parse_document("<svg xmlns:xlink='u'><use xlink:href='#a'/></svg>").is_ok());
    }

    #[test]
    fn keeps_prefixed_names() {
        let dom =
            parse_document(r#"<svg:svg xmlns:svg="http://www.w3.org/2000/svg"><svg:g/></svg:svg>"#)
                .unwrap();
        assert_eq!(dom.nodes[dom.root].name, "svg:svg");
        assert_eq!(dom.nodes[dom.nodes[dom.root].children[0]].name, "svg:g");
        assert_eq!(
            dom.nodes[dom.root].attr("xmlns:svg"),
            Some("http://www.w3.org/2000/svg")
        );
    }
}
