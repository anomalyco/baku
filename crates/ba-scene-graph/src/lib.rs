//! BSG1 evaluated scene snapshots. No authoring state, native pointers or OS
//! handles in the portable descriptor. See `lease` for the local transport.
#![deny(unsafe_op_in_unsafe_fn)]
pub mod lease;
#[cfg_attr(windows, path = "region_windows.rs")]
#[cfg_attr(unix, path = "region_unix.rs")]
mod region;
pub mod shader;
mod slab;
mod store;
mod types;
mod validate;
mod view;
pub use view::MeshView;
pub mod wire;

pub use shader::MaterialGraph;
pub use slab::*;
pub use store::*;
pub use types::*;
pub use validate::Validated;
pub type H = [u8; 32];
pub type Id = [u8; 16];
pub const NULL: H = [0; 32];

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("BSG1: {0}")]
    Invalid(&'static str),
    #[error("BSG1 size or resource limit")]
    Size,
    #[error("BSG1 digest mismatch")]
    Digest,
    #[error("BSG1 missing or mistyped slab")]
    Reference,
    #[error("BSG1 cyclic or too deep")]
    Depth,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

fn require(test: bool, why: &'static str) -> Result<(), Error> {
    if test {
        Ok(())
    } else {
        Err(Error::Invalid(why))
    }
}

const PARALLEL_BYTES: usize = 1 << 20;

// A bounded queue for independent, multi-MiB streams. Small scenes never
// create threads. The caller drains the queue even if a thread cannot start.
fn parallel<T: Send>(items: &mut [T], large: usize, f: impl Fn(&mut T) + Sync) {
    if large < 2 {
        items.iter_mut().for_each(f);
        return;
    }
    let workers = large
        .min(8)
        .min(std::thread::available_parallelism().map_or(1, usize::from));
    let queue = std::sync::Mutex::new(items.iter_mut());
    let work = || loop {
        let Some(item) = queue.lock().unwrap().next() else {
            break;
        };
        f(item);
    };
    std::thread::scope(|scope| {
        for _ in 1..workers {
            if std::thread::Builder::new()
                .spawn_scoped(scope, work)
                .is_err()
            {
                break;
            }
        }
        work();
    });
}

#[cfg(all(test, feature = "standalone-pbt"))]
extern crate self as ba_scene_graph;
#[cfg(all(test, feature = "standalone-pbt"))]
#[path = "../../../tear/tests/pbt_perf_mog.rs"]
mod pbt_perf_mog;
