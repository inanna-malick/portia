//! Each room waits for one acknowledgement at a time. Only the dispatcher writes
//! a frontier envelope, and it keeps the ordinary stdio lock through the reply.

use super::{MAX_WORKER_LINE_BYTES, SharedStdioWorkerHandle, PhysicalQwenWorker};
use crate::error::{Result, RuntimeError, WorkerFatalError};
use crate::stdio_client::protocol::{
    FrontierBatchWidths, FrontierSlotReply, FrontierSlotRequest, WorkerErrorKind, WorkerRequest,
    WorkerResponse,
};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

const LIVE_WINDOW: Duration = Duration::from_micros(500);
const HTTP_LIVE_WINDOW: Duration = Duration::from_millis(15);
const CAPTURE_REPLY_BUDGET: usize = MAX_WORKER_LINE_BYTES - 64 * 1024;

/// One physical worker's frontier scheduler and measured widths.
#[derive(Clone)]
pub struct FrontierStdioWorker {
    worker: Arc<BatchWorker>,
    live: mpsc::Sender<Command>,
}

struct BatchWorker {
    inner: PhysicalQwenWorker,
    limit: usize,
    hidden_size: usize,
    widths: Mutex<FrontierBatchWidths>,
}

impl FrontierStdioWorker {
    /// Start coalescing only if the measured worker advertises the frontier ABI.
    /// The worker-recommended cap is used unless the caller requests a cap.
    /// The initial job count does not constrain independent calibration cohorts.
    pub fn new(
        inner: impl Into<PhysicalQwenWorker>,
        active_jobs: usize,
        requested_max_batch_size: Option<usize>,
    ) -> Result<Option<Self>> {
        if active_jobs == 0 || requested_max_batch_size == Some(0) {
            return Err(RuntimeError::invalid_transition(
                "frontier batching requires positive jobs and batch size",
            ));
        }
        let inner = inner.into();
        let (recommended, hidden_size) = {
            let Some(recommended) = inner.frontier_max_batch_size() else {
                return Ok(None);
            };
            let hello = inner.provenance().measured_hello
                .expect("capability requires measured hello");
            (recommended, hello.hidden_size)
        };
        let worker = Arc::new(BatchWorker {
            inner,
            limit: requested_max_batch_size.unwrap_or(recommended),
            hidden_size,
            widths: Mutex::default(),
        });
        let (live, rx) = mpsc::channel();
        let dispatch = Arc::clone(&worker);
        let window = if dispatch.inner.is_http() {
            HTTP_LIVE_WINDOW
        } else {
            LIVE_WINDOW
        };
        std::thread::Builder::new()
            .name("portia-frontier-live".into())
            .spawn(move || run_live(dispatch.limit, window, &rx, |pending| dispatch.dispatch(pending)))?;
        Ok(Some(Self { worker, live }))
    }

    /// A live handle uses a bounded gather window, with immediate all-ready flush.
    /// Job identifiers must be unique across concurrent live and cohort handles.
    pub fn qwen_job(&self, job: usize) -> SharedStdioWorkerHandle {
        let _ = self.live.send(Command::Started(job));
        self.handle(job, &self.live)
    }

    /// Deterministic calibration rounds wait for one eligible request or completion
    /// from each participant. Run all returned handles concurrently and drop each
    /// handle when its independent task returns, including on failure. Do not
    /// overlap cohorts or live handles with the same job IDs.
    pub fn qwen_cohort(&self, jobs: &[usize]) -> Result<Vec<SharedStdioWorkerHandle>> {
        let active: BTreeSet<_> = jobs.iter().copied().collect();
        if active.len() != jobs.len() {
            return Err(RuntimeError::invalid_transition(
                "duplicate job in deterministic frontier cohort",
            ));
        }
        let (tx, rx) = mpsc::channel();
        let dispatch = Arc::clone(&self.worker);
        std::thread::Builder::new()
            .name("portia-frontier-cohort".into())
            .spawn(move || run_cohort(&dispatch, &rx, active))?;
        Ok(jobs.iter().map(|&job| self.handle(job, &tx)).collect())
    }

    fn handle(&self, job: usize, tx: &mpsc::Sender<Command>) -> SharedStdioWorkerHandle {
        let mut handle = SharedStdioWorkerHandle::qwen_job(self.worker.inner.clone(), job);
        handle.frontier = Some(FrontierPermit {
            job,
            limit: self.worker.limit,
            tx: tx.clone(),
        });
        handle
    }

    #[must_use]
    pub fn effective_max_batch_size(&self) -> usize {
        self.worker.limit
    }

    #[must_use]
    pub fn actual_max_batch_size(&self) -> usize {
        let widths = self.actual_max_batch_size_by_operation();
        widths.prefill.max(widths.raw).max(widths.constrained)
    }

    #[must_use]
    pub fn actual_max_batch_size_by_operation(&self) -> FrontierBatchWidths {
        *self
            .worker
            .widths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

pub(super) struct FrontierPermit {
    job: usize,
    pub(super) limit: usize,
    tx: mpsc::Sender<Command>,
}

impl FrontierPermit {
    pub(super) fn submit(&self, kv_slot: String, request: WorkerRequest) -> Result<WorkerResponse> {
        let (reply, rx) = mpsc::channel();
        self.tx
            .send(Command::Request(Box::new(Submission {
                job: self.job,
                submitted: Instant::now(),
                lane: FrontierSlotRequest { kv_slot, request },
                reply,
            })))
            .map_err(|_| dispatcher_disconnected())?;
        rx.recv().map_err(|_| dispatcher_disconnected())?
    }
}

impl Drop for FrontierPermit {
    fn drop(&mut self) {
        let _ = self.tx.send(Command::Finished(self.job));
    }
}

fn dispatcher_disconnected() -> RuntimeError {
    WorkerFatalError::WorkerPoisoned {
        message: "frontier worker dispatcher disconnected".into(),
    }
    .into()
}

enum Command {
    Started(usize),
    Finished(usize),
    Request(Box<Submission>),
}

struct Submission {
    job: usize,
    submitted: Instant,
    lane: FrontierSlotRequest,
    reply: mpsc::Sender<Result<WorkerResponse>>,
}

fn receive(command: Command, active: &mut BTreeSet<usize>, pending: &mut Vec<Submission>) {
    match command {
        Command::Started(job) => {
            active.insert(job);
        }
        Command::Finished(job) => {
            active.remove(&job);
        }
        Command::Request(request) => pending.push(*request),
    }
}

fn run_live(
    limit: usize,
    window: Duration,
    rx: &mpsc::Receiver<Command>,
    mut dispatch: impl FnMut(Vec<Submission>),
) {
    let mut active = BTreeSet::new();
    while let Ok(first) = rx.recv() {
        let mut pending = Vec::new();
        receive(first, &mut active, &mut pending);
        let Some(first) = pending.first() else {
            continue;
        };
        let deadline = first.submitted + window;
        while pending.len() < limit {
            // Take work already queued even when the previous forward used up the
            // entire window. Do not sleep once every registered job has arrived.
            let next = rx.try_recv().ok().or_else(|| {
                (pending.len() < active.len())
                    .then(|| deadline.checked_duration_since(Instant::now()))
                    .flatten()
                    .and_then(|remaining| rx.recv_timeout(remaining).ok())
            });
            let Some(next) = next else { break };
            receive(next, &mut active, &mut pending);
        }
        dispatch(pending);
    }
}

fn run_cohort(worker: &BatchWorker, rx: &mpsc::Receiver<Command>, mut active: BTreeSet<usize>) {
    while !active.is_empty() {
        let mut pending = Vec::with_capacity(active.len());
        while pending.len() < active.len() {
            let Ok(next) = rx.recv() else { return };
            receive(next, &mut active, &mut pending);
        }
        pending.sort_unstable_by_key(|lane| lane.job);
        worker.dispatch(pending);
    }
}

#[derive(Clone, Copy)]
enum Operation {
    Prefill,
    Sample,
    Consume,
    Raw,
}

impl Operation {
    fn from_request(request: &WorkerRequest) -> Self {
        match request {
            WorkerRequest::Prefill { .. } => Self::Prefill,
            WorkerRequest::SampleToken { .. } => Self::Sample,
            WorkerRequest::ConsumeToken { .. } => Self::Consume,
            WorkerRequest::GenerateRawTokens { .. } => Self::Raw,
            _ => unreachable!("control operations do not enter the frontier scheduler"),
        }
    }

    fn accepts(self, reply: &WorkerResponse) -> bool {
        matches!(
            (self, reply),
            (_, WorkerResponse::Error { .. })
                | (
                    Self::Prefill | Self::Consume,
                    WorkerResponse::Prefilled { .. }
                )
                | (Self::Sample, WorkerResponse::SampledToken { .. })
                | (Self::Consume, WorkerResponse::ConsumedToken { .. })
                | (Self::Raw, WorkerResponse::GeneratedRawTokens { .. })
        )
    }
}

impl BatchWorker {
    fn dispatch(&self, pending: Vec<Submission>) {
        let mut chunk = Vec::new();
        let mut slots = BTreeSet::new();
        let mut capture_bytes = 0usize;
        for lane in pending {
            let lane_bytes = capture_reply_bytes(&lane.lane.request, self.hidden_size);
            if !chunk.is_empty()
                && (chunk.len() == self.limit
                    || slots.contains(&lane.lane.kv_slot)
                    || capture_bytes.saturating_add(lane_bytes) > CAPTURE_REPLY_BUDGET)
            {
                self.dispatch_chunk(std::mem::take(&mut chunk));
                slots.clear();
                capture_bytes = 0;
            }
            slots.insert(lane.lane.kv_slot.clone());
            chunk.push(lane);
            capture_bytes = capture_bytes.saturating_add(lane_bytes);
        }
        if !chunk.is_empty() {
            self.dispatch_chunk(chunk);
        }
    }

    fn dispatch_chunk(&self, chunk: Vec<Submission>) {
        let (requests, pending): (Vec<_>, Vec<_>) = chunk
            .into_iter()
            .map(|Submission { lane, reply, .. }| {
                let operation = Operation::from_request(&lane.request);
                let named_reply = (lane.kv_slot.clone(), operation, reply);
                (lane, named_reply)
            })
            .unzip();
        let mut worker = self.inner.connection();
        let result = worker
            .query(None, &WorkerRequest::FrontierSlotBatch { requests })
            .and_then(|response| {
                self.validate_reply(
                    response,
                    pending.iter().map(|(slot, op, _)| (slot.as_str(), *op)),
                )
                .map_err(RuntimeError::from)
            });
        match result {
            Ok(outcomes) => {
                for ((_, _, reply), outcome) in pending.into_iter().zip(outcomes) {
                    let _ = reply.send(settle(outcome.response));
                }
            }
            Err(RuntimeError::StaleMountEpoch { message }) => {
                // The daemon rejected the entire envelope before admitting any lane.
                for (_, _, reply) in pending {
                    let _ = reply.send(Err(RuntimeError::StaleMountEpoch { message: message.clone() }));
                }
            }
            Err(err) => {
                // An envelope-level fault leaves commitment unknown. In
                // particular, never feed UnknownOp into the raw-thinking retry.
                worker.mark_unhealthy_poisoned(matches!(
                    err,
                    RuntimeError::WorkerFatal(WorkerFatalError::Timeout(_) | WorkerFatalError::HttpTransport(_))
                ));
                let fatal = match err {
                    RuntimeError::WorkerFatal(err @ WorkerFatalError::WorkerPoisoned { .. }) => err,
                    other => WorkerFatalError::WorkerPoisoned {
                        message: format!("frontier batch not acknowledged: {other}"),
                    },
                };
                for (_, _, reply) in pending {
                    let _ = reply.send(Err(fatal.clone().into()));
                }
            }
        }
    }

    fn validate_reply<'a>(
        &self,
        response: WorkerResponse,
        expected: impl ExactSizeIterator<Item = (&'a str, Operation)>,
    ) -> std::result::Result<Vec<FrontierSlotReply>, WorkerFatalError> {
        let WorkerResponse::FrontierSlotBatch {
            outcomes,
            actual_max_batch_size,
            actual_max_batch_size_by_operation: observed,
        } = response
        else {
            return Err(WorkerFatalError::ProtocolMismatch(
                "expected frontier_slot_batch worker response".into(),
            ));
        };
        if outcomes.len() != expected.len()
            || actual_max_batch_size > expected.len()
            || actual_max_batch_size != observed.prefill.max(observed.raw).max(observed.constrained)
        {
            return Err(WorkerFatalError::ProtocolMismatch(
                "invalid frontier outcome count or physical width".into(),
            ));
        }
        for (outcome, (slot, operation)) in outcomes.iter().zip(expected) {
            if let Some(message) = outcome.response.poisoned_reason() {
                return Err(WorkerFatalError::WorkerPoisoned {
                    message: message.to_owned(),
                });
            }
            if outcome.kv_slot != slot || !operation.accepts(&outcome.response) {
                return Err(WorkerFatalError::ProtocolMismatch(format!(
                    "frontier outcome does not acknowledge the requested operation on {slot}"
                )));
            }
        }
        let mut widths = self
            .widths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        widths.prefill = widths.prefill.max(observed.prefill);
        widths.raw = widths.raw.max(observed.raw);
        widths.constrained = widths.constrained.max(observed.constrained);
        Ok(outcomes)
    }
}

fn capture_reply_bytes(request: &WorkerRequest, hidden_size: usize) -> usize {
    let (layers, sites, residual) = match request {
        WorkerRequest::Prefill {
            capture_layers,
            capture_sites,
            capture_residual,
            ..
        }
        | WorkerRequest::ConsumeToken {
            capture_layers,
            capture_sites,
            capture_residual,
            ..
        } => (capture_layers.len(), capture_sites.len(), *capture_residual),
        _ => return 0,
    };
    // Each f32 is sent as a JSON number with a delimiter. Keep aggregate
    // capture replies inside the same framing budget as scalar replies.
    let vectors = layers
        .saturating_add(sites)
        .saturating_mul(1 + usize::from(residual));
    vectors.saturating_mul(hidden_size.saturating_mul(26).saturating_add(128))
}

fn settle(response: WorkerResponse) -> Result<WorkerResponse> {
    match response {
        WorkerResponse::Error {
            message,
            error_kind: Some(WorkerErrorKind::SlotPoisoned),
        } => Err(RuntimeError::SlotPoisoned { message }),
        WorkerResponse::Error {
            message,
            error_kind: Some(WorkerErrorKind::StaleMountEpoch),
        } => Err(RuntimeError::StaleMountEpoch { message }),
        WorkerResponse::Error { message, .. } => {
            Err(WorkerFatalError::RemoteWorkerError { message }.into())
        }
        reply => Ok(reply),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_ready_live_snapshot_requests_dispatch_before_the_deadline() {
        let (tx, rx) = mpsc::channel();
        let (dispatched, observed) = mpsc::channel();
        let (reply, _) = mpsc::channel();
        // Keep the gather deadline out of reach. The only valid dispatch trigger
        // while the command channel remains open is the eight-job ready barrier.
        let submitted = Instant::now() + Duration::from_secs(60);
        for job in 0..8 {
            tx.send(Command::Started(job)).unwrap();
        }
        for job in 0..8 {
            let active = format!("nursery.{job}.default");
            tx.send(Command::Request(Box::new(Submission {
                job,
                submitted,
                lane: FrontierSlotRequest {
                    kv_slot: active.clone(),
                    request: WorkerRequest::GenerateRawTokens {
                        request: portia_core::relay::GenerateRawTokensRequest {
                            slot_id: Some(active),
                            prefix_slot_id: Some(format!("nursery.{job}.pre_turn")),
                            append_token_ids: vec![71],
                            ..Default::default()
                        },
                    },
                },
                reply: reply.clone(),
            })))
            .unwrap();
        }
        let runner = std::thread::spawn(move || {
            run_live(16, LIVE_WINDOW, &rx, |pending| {
                dispatched.send(pending).unwrap();
            });
        });
        let batch = observed.recv_timeout(Duration::from_secs(5));
        drop(tx);
        runner.join().unwrap();
        let batch = batch.unwrap();
        assert_eq!(batch.len(), 8);
        for (job, item) in batch.into_iter().enumerate() {
            assert_eq!(item.job, job);
            assert_eq!(item.lane.kv_slot, format!("nursery.{job}.default"));
            let WorkerRequest::GenerateRawTokens { request } = item.lane.request else {
                panic!("expected raw generation");
            };
            assert_eq!(request.slot_id.as_deref(), Some(item.lane.kv_slot.as_str()));
            assert_eq!(
                request.prefix_slot_id,
                Some(format!("nursery.{job}.pre_turn"))
            );
            assert_eq!(request.append_token_ids, [71]);
        }
    }
}
