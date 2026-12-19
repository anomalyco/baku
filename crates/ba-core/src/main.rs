//! Opt-in standalone static coordinator. A supervisor supplies names and
//! receives private bootstrap credentials on its inherited stdout pipe.
//! Closing supervisor stdin drains the listener.
use ba_core::CoreBroker;
use ba_scene_graph::Scene;
use std::io::{self, IsTerminal, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let names: Vec<_> = std::env::args().skip(1).collect();
    if names.is_empty() || io::stdout().is_terminal() {
        return Err("usage: ba-core SESSION ... (private supervisor pipes required)".into());
    }
    let empty = Scene::default().build()?;
    let broker = CoreBroker::start(names.iter().map(|name| (name.clone(), empty.clone())))?;
    let credentials: Vec<_> = names
        .iter()
        .map(|name| {
            (
                broker.client(name, true),
                broker.client(name, false),
                broker.renderer(name),
            )
        })
        .collect();
    serde_json::to_writer(io::stdout().lock(), &credentials)?;
    println!();
    io::stdout().flush()?;
    io::copy(&mut io::stdin().lock(), &mut io::sink())?;
    Ok(())
}
