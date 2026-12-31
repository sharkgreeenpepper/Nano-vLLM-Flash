use std::collections::HashMap;
use std::convert::Infallible;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::Result;
use axum::extract::{Path, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use crossbeam_channel::{unbounded, Receiver, Sender, TryRecvError};
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

use nanovllm_core::{
    Clock, LLMEngine, ModelRunner, MonotonicClock, PromptInput, SamplingParams, TextAccumulator,
};

const STREAM_CHANNEL_CAPACITY: usize = 1024;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum PromptField {
    Text(String),
    Tokens(Vec<u32>),
}

impl From<PromptField> for PromptInput {
    fn from(value: PromptField) -> Self {
        match value {
            PromptField::Text(s) => PromptInput::Text(s),
            PromptField::Tokens(t) => PromptInput::Tokens(t),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct GenerateRequest {
    pub prompt: PromptField,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub ignore_eos: bool,
}

fn default_max_tokens() -> usize {
    64
}

#[derive(Debug, Clone)]
pub struct ServiceError {
    pub status: StatusCode,
    pub detail: String,
}

impl ServiceError {
    pub fn new(status: StatusCode, detail: impl Into<String>) -> Self {
        Self {
            status,
            detail: detail.into(),
        }
    }
}

impl IntoResponse for ServiceError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(serde_json::json!({ "detail": self.detail })),
        )
            .into_response()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerTimings {
    pub scheduler_s: f64,
    pub model_runner_s: f64,
    pub postprocess_s: f64,
    pub text_s: f64,
    pub event_s: f64,
}

impl Default for WorkerTimings {
    fn default() -> Self {
        Self {
            scheduler_s: 0.0,
            model_runner_s: 0.0,
            postprocess_s: 0.0,
            text_s: 0.0,
            event_s: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub active: usize,
    pub waiting: usize,
    pub running: usize,
    pub kv_used: usize,
    pub kv_free: usize,
    pub kv_total: usize,
    pub steps: u64,
    pub generated_tokens: u64,
    pub timings: WorkerTimings,
    pub timing_scope: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenStreamEvent {
    pub request_id: String,
    pub token_id: u32,
    pub text: String,
    pub index: usize,
    pub produced_at: f64,
    pub emitted_at: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RequestTiming {
    pub queued_at: f64,
    pub admitted_at: Option<f64>,
    pub first_token: Option<f64>,
    pub finished_at: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoneEvent {
    pub request_id: String,
    pub token_ids: Vec<u32>,
    pub text: String,
    pub text_delta: String,
    pub finish_reason: String,
    pub timing: RequestTiming,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub enum StreamItem {
    Token(TokenStreamEvent),
    Done(DoneEvent),
}

enum WorkerCommand {
    Submit {
        body: GenerateRequest,
        request_id: String,
        generation_tag: u64,
        queued_at: f64,
        events_tx: mpsc::Sender<StreamItem>,
        reply: oneshot::Sender<Result<(), ServiceError>>,
    },
    Cancel {
        request_id: String,
        expected_tag: Option<u64>,
        reply: Option<oneshot::Sender<bool>>,
    },
    Health {
        reply: oneshot::Sender<HealthResponse>,
    },
    Shutdown {
        reply: oneshot::Sender<()>,
    },
}

struct ActiveRequest {
    request_id: String,
    generation_tag: u64,
    seq_id: u64,
    streaming: bool,
    events_tx: mpsc::Sender<StreamItem>,
    decoder: TextAccumulator,
    queued_at: f64,
    admitted_at: Option<f64>,
    first_token: Option<f64>,
}

struct WorkerControl {
    accepting: bool,
    failure: Option<String>,
    next_tag: u64,
    thread: Option<JoinHandle<()>>,
}

/// Single-worker online inference runtime: HTTP tasks never touch the engine or GPU.
pub struct InferenceWorker {
    tx: Sender<WorkerCommand>,
    control: Mutex<WorkerControl>,
    clock: Arc<MonotonicClock>,
}

impl InferenceWorker {
    pub async fn start<R, F>(engine_factory: F, max_pending: usize) -> Result<Arc<Self>>
    where
        R: ModelRunner + 'static,
        F: FnOnce() -> Result<LLMEngine<R>> + Send + 'static,
    {
        if max_pending < 1 {
            anyhow::bail!("max_pending must be positive");
        }
        let (tx, rx) = unbounded::<WorkerCommand>();
        let (ready_tx, ready_rx) = oneshot::channel::<Result<(), String>>();
        let clock = Arc::new(MonotonicClock::new());
        let worker = Arc::new(Self {
            tx,
            control: Mutex::new(WorkerControl {
                accepting: false,
                failure: None,
                next_tag: 1,
                thread: None,
            }),
            clock,
        });

        let worker_ref = Arc::clone(&worker);
        let handle = thread::Builder::new()
            .name("nanosched-inference".to_string())
            .spawn(move || {
                run_worker_thread(worker_ref, engine_factory, rx, ready_tx, max_pending);
            })?;
        worker.lock_control().thread = Some(handle);

        match ready_rx.await {
            Ok(Ok(())) => Ok(worker),
            Ok(Err(msg)) => anyhow::bail!("Inference worker failed to start: {msg}"),
            Err(_) => anyhow::bail!("Inference worker exited before becoming ready"),
        }
    }

    fn lock_control(&self) -> MutexGuard<'_, WorkerControl> {
        self.control
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn now(&self) -> f64 {
        self.clock.now()
    }

    pub fn failure_message(&self) -> Option<String> {
        self.lock_control().failure.clone()
    }

    fn send_cmd(&self, cmd: WorkerCommand) -> Result<(), ServiceError> {
        let guard = self.lock_control();
        if !guard.accepting {
            return Err(ServiceError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                guard
                    .failure
                    .clone()
                    .unwrap_or_else(|| "Inference worker is not running".to_string()),
            ));
        }
        self.tx.send(cmd).map_err(|_| {
            ServiceError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "Inference worker channel closed",
            )
        })
    }

    pub async fn submit(
        self: &Arc<Self>,
        body: GenerateRequest,
        request_id: String,
    ) -> Result<(u64, mpsc::Receiver<StreamItem>), ServiceError> {
        if let Some(ref rid) = body.request_id {
            if rid.is_empty() || rid.len() > 128 {
                return Err(ServiceError::new(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "request_id length must be 1..=128",
                ));
            }
        }
        if body.max_tokens < 1 {
            return Err(ServiceError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "max_tokens must be >= 1",
            ));
        }
        let queued_at = self.now();
        let (events_tx, events_rx) = mpsc::channel(STREAM_CHANNEL_CAPACITY);
        let (reply_tx, reply_rx) = oneshot::channel();
        let tag = {
            let mut g = self.lock_control();
            if !g.accepting {
                return Err(ServiceError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    g.failure
                        .clone()
                        .unwrap_or_else(|| "Inference worker is not running".to_string()),
                ));
            }
            let t = g.next_tag;
            g.next_tag += 1;
            self.tx
                .send(WorkerCommand::Submit {
                    body,
                    request_id: request_id.clone(),
                    generation_tag: t,
                    queued_at,
                    events_tx,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    ServiceError::new(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "Inference worker channel closed",
                    )
                })?;
            t
        };
        // Guard cancels the queued request if this future is dropped while awaiting reply_rx.
        let mut pending_guard = CancelOnDrop {
            worker: Arc::clone(self),
            request_id,
            tag,
            armed: true,
        };
        let reply_res = reply_rx.await.map_err(|_| {
            ServiceError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                self.failure_message()
                    .unwrap_or_else(|| "Inference worker stopped".to_string()),
            )
        })?;
        pending_guard.armed = false;
        reply_res?;
        Ok((tag, events_rx))
    }

    pub fn cancel_nowait(&self, request_id: String, expected_tag: Option<u64>) {
        let guard = self.lock_control();
        if guard.accepting {
            let _ = self.tx.send(WorkerCommand::Cancel {
                request_id,
                expected_tag,
                reply: None,
            });
        }
    }

    pub async fn cancel(&self, request_id: String) -> Result<bool, ServiceError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_cmd(WorkerCommand::Cancel {
            request_id,
            expected_tag: None,
            reply: Some(reply_tx),
        })?;
        reply_rx.await.map_err(|_| {
            ServiceError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                self.failure_message()
                    .unwrap_or_else(|| "Inference worker stopped".to_string()),
            )
        })
    }

    pub async fn health(&self) -> Result<HealthResponse, ServiceError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_cmd(WorkerCommand::Health { reply: reply_tx })?;
        reply_rx.await.map_err(|_| {
            ServiceError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                self.failure_message()
                    .unwrap_or_else(|| "Inference worker stopped".to_string()),
            )
        })
    }

    pub async fn stop(&self) {
        let accepting = self.lock_control().accepting;
        if accepting {
            let (reply_tx, reply_rx) = oneshot::channel();
            if self.send_cmd(WorkerCommand::Shutdown { reply: reply_tx }).is_ok() {
                let _ = reply_rx.await;
            }
        }
        let handle = self.lock_control().thread.take();
        if let Some(h) = handle {
            let _ = tokio::task::spawn_blocking(move || h.join()).await;
        }
    }
}

fn format_panic_payload(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("Inference worker panicked: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("Inference worker panicked: {s}")
    } else {
        "Inference worker panicked".to_string()
    }
}

fn run_worker_thread<R, F>(
    worker: Arc<InferenceWorker>,
    engine_factory: F,
    rx: Receiver<WorkerCommand>,
    ready_tx: oneshot::Sender<Result<(), String>>,
    max_pending: usize,
) where
    R: ModelRunner + 'static,
    F: FnOnce() -> Result<LLMEngine<R>>,
{
    let worker_cleanup = Arc::clone(&worker);
    let outcome = catch_unwind(AssertUnwindSafe(move || {
        run_worker_loop(worker, engine_factory, rx, ready_tx, max_pending);
    }));
    if let Err(payload) = outcome {
        let msg = format_panic_payload(payload);
        tracing::error!("{msg}");
        let mut g = worker_cleanup.lock_control();
        g.accepting = false;
        g.failure = Some(msg);
    }
}

fn run_worker_loop<R, F>(
    worker: Arc<InferenceWorker>,
    engine_factory: F,
    rx: Receiver<WorkerCommand>,
    ready_tx: oneshot::Sender<Result<(), String>>,
    max_pending: usize,
) where
    R: ModelRunner + 'static,
    F: FnOnce() -> Result<LLMEngine<R>>,
{
    let mut engine = match catch_unwind(AssertUnwindSafe(engine_factory)) {
        Ok(Ok(mut e)) => {
            // Align engine & scheduler monotonic clock with the worker's origin so
            // queued_at / admitted_at / produced_at / emitted_at share one monotonic timebase.
            let shared_clock: Arc<dyn Clock> = Arc::clone(&worker.clock) as Arc<dyn Clock>;
            e.set_clock(shared_clock);
            e
        }
        Ok(Err(err)) => {
            let msg = format!("{err:#}");
            worker.lock_control().failure = Some(msg.clone());
            let _ = ready_tx.send(Err(msg));
            return;
        }
        Err(payload) => {
            let msg = format_panic_payload(payload);
            tracing::error!("{msg}");
            worker.lock_control().failure = Some(msg.clone());
            let _ = ready_tx.send(Err(msg));
            return;
        }
    };

    {
        worker.lock_control().accepting = true;
    }
    let _ = ready_tx.send(Ok(()));

    let mut requests: HashMap<String, ActiveRequest> = HashMap::new();
    let mut by_seq: HashMap<u64, String> = HashMap::new();
    let mut timings = WorkerTimings::default();
    let mut steps: u64 = 0;
    let mut generated_tokens: u64 = 0;
    let mut stopping = false;
    let mut fatal_error: Option<String> = None;

    let finish_request = |req: &mut ActiveRequest,
                          engine: &LLMEngine<R>,
                          timings: &mut WorkerTimings,
                          reason: &str,
                          error: Option<String>,
                          now: f64| {
        let t0 = Instant::now();
        let tail = if error.is_none() {
            req.decoder
                .flush(engine.tokenizer.as_ref(), true)
                .unwrap_or_default()
        } else {
            String::new()
        };
        timings.text_s += t0.elapsed().as_secs_f64();
        let done = DoneEvent {
            request_id: req.request_id.clone(),
            token_ids: req.decoder.token_ids.clone(),
            text: req.decoder.text.clone(),
            text_delta: tail,
            finish_reason: reason.to_string(),
            timing: RequestTiming {
                queued_at: req.queued_at,
                admitted_at: req.admitted_at,
                first_token: req.first_token,
                finished_at: now,
            },
            error,
        };
        let t1 = Instant::now();
        let _ = req.events_tx.try_send(StreamItem::Done(done));
        timings.event_s += t1.elapsed().as_secs_f64();
    };

    while !stopping {
        // Bound command draining per iteration so sustained submissions still let GPU steps run.
        for i in 0..128 {
            let cmd = if i == 0 && requests.is_empty() {
                match rx.recv() {
                    Ok(c) => c,
                    Err(_) => {
                        stopping = true;
                        break;
                    }
                }
            } else {
                match rx.try_recv() {
                    Ok(c) => c,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        stopping = true;
                        break;
                    }
                }
            };

            match cmd {
                WorkerCommand::Submit {
                    body,
                    request_id,
                    generation_tag,
                    queued_at,
                    events_tx,
                    reply,
                } => {
                    // Skip admission if client already disconnected while queued.
                    if reply.is_closed() {
                        continue;
                    }
                    let streaming = body.stream;
                    let mut inserted_seq: Option<u64> = None;
                    let res = (|| -> Result<(), ServiceError> {
                        if requests.contains_key(&request_id) {
                            return Err(ServiceError::new(
                                StatusCode::CONFLICT,
                                "request_id is already active",
                            ));
                        }
                        if requests.len() >= max_pending {
                            return Err(ServiceError::new(
                                StatusCode::TOO_MANY_REQUESTS,
                                "Inference queue is full",
                            ));
                        }
                        let params =
                            SamplingParams::new(body.temperature, body.max_tokens, body.ignore_eos)
                                .map_err(|e| {
                                    ServiceError::new(StatusCode::BAD_REQUEST, e.to_string())
                                })?;
                        let seq_id = engine
                            .add_request(body.prompt.into(), params)
                            .map_err(|e| {
                                ServiceError::new(StatusCode::BAD_REQUEST, e.to_string())
                            })?;
                        inserted_seq = Some(seq_id);
                        by_seq.insert(seq_id, request_id.clone());
                        requests.insert(
                            request_id.clone(),
                            ActiveRequest {
                                request_id: request_id.clone(),
                                generation_tag,
                                seq_id,
                                streaming,
                                events_tx,
                                decoder: TextAccumulator::new(),
                                queued_at,
                                admitted_at: None,
                                first_token: None,
                            },
                        );
                        Ok(())
                    })();
                    if reply.send(res).is_err() {
                        // Caller dropped reply_rx right as we admitted: roll back immediately.
                        if let Some(seq_id) = inserted_seq {
                            requests.remove(&request_id);
                            by_seq.remove(&seq_id);
                            engine.cancel_request(seq_id);
                        }
                    }
                }
                WorkerCommand::Cancel {
                    request_id,
                    expected_tag,
                    reply,
                } => {
                    let cancelled = if let Some(req) = requests.get(&request_id) {
                        if expected_tag.is_some_and(|t| t != req.generation_tag) {
                            false
                        } else {
                            let mut req = requests.remove(&request_id).unwrap();
                            by_seq.remove(&req.seq_id);
                            engine.cancel_request(req.seq_id);
                            finish_request(
                                &mut req,
                                &engine,
                                &mut timings,
                                "cancelled",
                                None,
                                worker.now(),
                            );
                            true
                        }
                    } else {
                        false
                    };
                    if let Some(tx) = reply {
                        let _ = tx.send(cancelled);
                    }
                }
                WorkerCommand::Health { reply } => {
                    let bm = &engine.scheduler.block_manager;
                    let _ = reply.send(HealthResponse {
                        status: "ok".to_string(),
                        active: requests.len(),
                        waiting: engine.scheduler.waiting.len(),
                        running: engine.scheduler.running.len(),
                        kv_used: bm.used_block_ids.len(),
                        kv_free: bm.free_block_ids.len(),
                        kv_total: bm.blocks.len(),
                        steps,
                        generated_tokens,
                        timings: timings.clone(),
                        timing_scope: "Cumulative worker CPU wall time; model_runner includes GPU synchronization; event is enqueue time",
                    });
                }
                WorkerCommand::Shutdown { reply } => {
                    let all_ids: Vec<String> = requests.keys().cloned().collect();
                    for rid in all_ids {
                        if let Some(mut req) = requests.remove(&rid) {
                            by_seq.remove(&req.seq_id);
                            engine.cancel_request(req.seq_id);
                            finish_request(
                                &mut req,
                                &engine,
                                &mut timings,
                                "cancelled",
                                None,
                                worker.now(),
                            );
                        }
                    }
                    let _ = reply.send(());
                    stopping = true;
                    break;
                }
            }
        }

        if !requests.is_empty() && !stopping {
            let step_outcome = catch_unwind(AssertUnwindSafe(|| engine.step_with_events()));
            match step_outcome {
                Ok(Ok(res)) => {
                    steps += 1;
                    timings.scheduler_s += res.timings.scheduler_s;
                    timings.model_runner_s += res.timings.model_runner_s;
                    timings.postprocess_s += res.timings.postprocess_s;

                    let admitted_ts = res.scheduled_at;
                    for seq_id in res.scheduled {
                        if let Some(rid) = by_seq.get(&seq_id) {
                            if let Some(req) = requests.get_mut(rid) {
                                if req.admitted_at.is_none() {
                                    req.admitted_at = Some(admitted_ts);
                                }
                            }
                        }
                    }

                    let mut slow_or_closed: Vec<String> = Vec::new();
                    for tok in res.tokens {
                        let rid = match by_seq.get(&tok.seq_id).cloned() {
                            Some(r) => r,
                            None => continue,
                        };
                        let produced_at = tok.produced_at;
                        let finished_reason = tok.finish_reason.clone();
                        let should_finish = finished_reason.is_some();

                        if let Some(req) = requests.get_mut(&rid) {
                            if req.first_token.is_none() {
                                req.first_token = Some(produced_at);
                            }
                            let t0 = Instant::now();
                            req.decoder.push(tok.token_id);
                            let delta = req
                                .decoder
                                .flush(engine.tokenizer.as_ref(), should_finish)
                                .unwrap_or_default();
                            timings.text_s += t0.elapsed().as_secs_f64();
                            generated_tokens += 1;

                            if req.streaming {
                                let t1 = Instant::now();
                                let send_res = req.events_tx.try_send(StreamItem::Token(
                                    TokenStreamEvent {
                                        request_id: req.request_id.clone(),
                                        token_id: tok.token_id,
                                        text: delta,
                                        index: tok.index,
                                        produced_at,
                                        emitted_at: worker.now(),
                                    },
                                ));
                                timings.event_s += t1.elapsed().as_secs_f64();
                                if send_res.is_err() && !should_finish {
                                    slow_or_closed.push(rid.clone());
                                }
                            }
                        }

                        if let Some(reason) = finished_reason {
                            if let Some(mut req) = requests.remove(&rid) {
                                by_seq.remove(&req.seq_id);
                                finish_request(
                                    &mut req,
                                    &engine,
                                    &mut timings,
                                    &reason,
                                    None,
                                    worker.now(),
                                );
                            }
                        }
                    }

                    for rid in slow_or_closed {
                        if let Some(mut req) = requests.remove(&rid) {
                            by_seq.remove(&req.seq_id);
                            engine.cancel_request(req.seq_id);
                            finish_request(
                                &mut req,
                                &engine,
                                &mut timings,
                                "cancelled",
                                Some("Client stream closed or buffer overflowed".to_string()),
                                worker.now(),
                            );
                        }
                    }
                }
                Ok(Err(err)) => {
                    let msg = format!("{err:#}");
                    fatal_error = Some(msg);
                    stopping = true;
                }
                Err(payload) => {
                    let msg = format_panic_payload(payload);
                    tracing::error!("{msg}");
                    fatal_error = Some(msg);
                    stopping = true;
                }
            }
        }
    }

    {
        let mut g = worker.lock_control();
        g.accepting = false;
        if let Some(ref msg) = fatal_error {
            g.failure = Some(msg.clone());
        }
    }
    if let Some(msg) = fatal_error {
        for (_, mut req) in requests.drain() {
            finish_request(
                &mut req,
                &engine,
                &mut timings,
                "error",
                Some(msg.clone()),
                worker.now(),
            );
        }
    }
    let _ = engine.exit();
}

struct CancelOnDrop {
    worker: Arc<InferenceWorker>,
    request_id: String,
    tag: u64,
    armed: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.worker
                .cancel_nowait(self.request_id.clone(), Some(self.tag));
        }
    }
}

pub fn create_router(worker: Arc<InferenceWorker>) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/generate", post(handle_generate))
        .route("/requests/{request_id}", delete(handle_cancel))
        .with_state(worker)
}

async fn handle_health(
    State(worker): State<Arc<InferenceWorker>>,
) -> Result<Json<HealthResponse>, ServiceError> {
    Ok(Json(worker.health().await?))
}

async fn handle_cancel(
    State(worker): State<Arc<InferenceWorker>>,
    Path(request_id): Path<String>,
) -> Result<Json<serde_json::Value>, ServiceError> {
    if !worker.cancel(request_id.clone()).await? {
        return Err(ServiceError::new(
            StatusCode::NOT_FOUND,
            "Unknown active request",
        ));
    }
    Ok(Json(serde_json::json!({
        "request_id": request_id,
        "cancelled": true
    })))
}

async fn handle_generate(
    State(worker): State<Arc<InferenceWorker>>,
    Json(body): Json<GenerateRequest>,
) -> Result<Response, ServiceError> {
    let request_id = body
        .request_id
        .clone()
        .unwrap_or_else(|| Uuid::new_v4().simple().to_string());
    let stream = body.stream;
    let queued_at = worker.now();
    let (tag, mut rx) = worker.submit(body, request_id.clone()).await?;
    let mut guard = CancelOnDrop {
        worker: Arc::clone(&worker),
        request_id: request_id.clone(),
        tag,
        armed: true,
    };

    if stream {
        let sse_stream = async_stream(rx, guard, queued_at);
        let mut resp = Sse::new(sse_stream).into_response();
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        resp.headers_mut()
            .insert("X-Accel-Buffering", HeaderValue::from_static("no"));
        return Ok(resp);
    }

    while let Some(item) = rx.recv().await {
        if let StreamItem::Done(done) = item {
            guard.armed = false;
            let status = if done.finish_reason == "error" {
                StatusCode::INTERNAL_SERVER_ERROR
            } else {
                StatusCode::OK
            };
            return Ok((status, Json(done)).into_response());
        }
    }
    Err(ServiceError::new(
        StatusCode::SERVICE_UNAVAILABLE,
        worker
            .failure_message()
            .unwrap_or_else(|| "Inference worker terminated before completion".to_string()),
    ))
}

fn async_stream(
    rx: mpsc::Receiver<StreamItem>,
    guard: CancelOnDrop,
    queued_at: f64,
) -> impl Stream<Item = Result<Event, Infallible>> {
    futures_util::stream::unfold(
        (rx, guard, false),
        move |(mut rx, mut guard, done)| async move {
            if done {
                return None;
            }
            match rx.recv().await {
                Some(StreamItem::Token(tok)) => {
                    let json = serde_json::to_string(&tok).unwrap_or_default();
                    let ev = Event::default().event("token").data(json);
                    Some((Ok(ev), (rx, guard, false)))
                }
                Some(StreamItem::Done(d)) => {
                    guard.armed = false;
                    let json = serde_json::to_string(&d).unwrap_or_default();
                    let ev = Event::default().event("done").data(json);
                    Some((Ok(ev), (rx, guard, true)))
                }
                None => {
                    // Worker died or panicked before emitting Done: report a structured error event.
                    guard.armed = false;
                    let err_msg = guard.worker.failure_message().unwrap_or_else(|| {
                        "Inference worker terminated unexpectedly".to_string()
                    });
                    let err_done = DoneEvent {
                        request_id: guard.request_id.clone(),
                        token_ids: Vec::new(),
                        text: String::new(),
                        text_delta: String::new(),
                        finish_reason: "error".to_string(),
                        timing: RequestTiming {
                            queued_at,
                            admitted_at: None,
                            first_token: None,
                            finished_at: guard.worker.now(),
                        },
                        error: Some(err_msg),
                    };
                    let json = serde_json::to_string(&err_done).unwrap_or_default();
                    let ev = Event::default().event("done").data(json);
                    Some((Ok(ev), (rx, guard, true)))
                }
            }
        },
    )
}
