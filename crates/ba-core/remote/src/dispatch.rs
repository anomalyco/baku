//! Dispatch only after the signature, peer, session and operation checks.
use crate::Grant;
use anyhow::Result;
use ba_core::Session;
use ba_ui_rpc::live::{Call, Event, Reply, Request};
use iroh::endpoint::SendStream;
use std::{sync::Arc, time::Duration};

async fn write(stream: &mut SendStream, id: u32, event: Event) -> Result<()> {
    let bytes = Reply { id, event }.encode()?;
    stream.write_all(&bytes).await?;
    Ok(())
}

pub(crate) async fn error(stream: &mut SendStream, id: u32, message: &str) -> Result<()> {
    write(stream, id, Event::Error(message.into())).await
}

pub(crate) async fn serve(
    session: Arc<Session>,
    grant: &Grant,
    request: Request,
    send: &mut SendStream,
) -> Result<()> {
    let id = request.id;
    let reply = match request.call {
        Call::ListSessions => Event::Sessions(vec![session.info(&request.session)]),
        Call::Commit(value) => {
            let actor = grant.actor.clone();
            let role = grant.role;
            tokio::task::spawn_blocking(move || session.live_commit(Some(&actor), role, value))
                .await?
        }
        Call::Subscribe => {
            let mut sub = session.store().subscribe("remote");
            write(
                send,
                id,
                Event::Ready {
                    revision: sub.cursor(),
                },
            )
            .await?;
            loop {
                let Ok(delta) = tokio::time::timeout(Duration::from_secs(5), sub.recv()).await
                else {
                    write(send, id, Event::Heartbeat).await?;
                    continue;
                };
                for event in session.events(&delta) {
                    write(send, id, event).await?;
                }
            }
        }
        Call::Viewport => {
            let mut seq = 0;
            let mut last = tokio::time::Instant::now();
            let viewport = session.viewport();
            let mut tick = tokio::time::interval(Duration::from_millis(8));
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tick.tick().await;
                if last.elapsed() >= Duration::from_secs(5) {
                    write(send, id, Event::Heartbeat).await?;
                    last = tokio::time::Instant::now();
                }
                if viewport.sequence() <= seq {
                    continue;
                }
                let source = viewport.clone();
                if let Some((next, frame)) =
                    tokio::task::spawn_blocking(move || source.latest(seq)).await?
                {
                    seq = next;
                    if matches!(&*frame, Event::ViewportFrame{revision,..} if *revision==session.head().revision())
                    {
                        write(send, id, (*frame).clone()).await?;
                        last = tokio::time::Instant::now();
                    }
                }
            }
        }
        Call::Slabs { revision } => {
            let Some(scene) = session.pin(revision) else {
                return error(send, id, "unknown revision").await;
            };
            Event::Descriptor(scene.descriptor())
        }
        Call::Fetch { revision, hash } => {
            let Some(scene) = session.pin(revision) else {
                return error(send, id, "unknown revision").await;
            };
            let Some(bytes) = scene.bytes(hash) else {
                return error(send, id, "unknown slab").await;
            };
            if bytes.len() > 128 << 20 {
                return error(send, id, "oversized slab").await;
            }
            send.write_all(&Reply::slab_prefix(id, bytes.len())?)
                .await?;
            send.write_all(bytes).await?;
            return Ok(());
        }
    };
    write(send, id, reply).await
}
