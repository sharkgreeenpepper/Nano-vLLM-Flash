use std::sync::{Arc, Mutex};
use std::thread::ThreadId;
use std::time::Duration;

use anyhow::Result;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use tokenizers::decoders::byte_fallback::ByteFallback;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::{AddedToken, Tokenizer};
use tower::ServiceExt;

use nanovllm_core::{
    Config, HfTokenizer, LLMEngine, ModelRunner, PromptInput, SamplingParams, Sequence,
    TextAccumulator, TokenizerBackend,
};
use nanovllm_server::{create_router, GenerateRequest, InferenceWorker, PromptField, StreamItem};

struct ByteTestTokenizer {
    inner: HfTokenizer,
    decode_calls: Mutex<usize>,
}

impl ByteTestTokenizer {
    fn new() -> Self {
        let mut vocab = ahash_or_std_map();
        let model = WordLevel::builder()
            .vocab(vocab.drain().collect())
            .unk_token("<eos>".to_string())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_decoder(Some(ByteFallback::default()));
        tok.add_special_tokens(&[AddedToken::from("<eos>", true)]);
        Self {
            inner: HfTokenizer::from_tokenizer(tok, Some(99)),
            decode_calls: Mutex::new(0),
        }
    }
}

fn ahash_or_std_map() -> std::collections::HashMap<String, u32> {
    let mut m = std::collections::HashMap::new();
    m.insert("<0xE4>".to_string(), 20);
    m.insert("<0xBD>".to_string(), 21);
    m.insert("<0xA0>".to_string(), 22);
    m.insert("!".to_string(), 23);
    m.insert("<eos>".to_string(), 99);
    m
}

impl TokenizerBackend for ByteTestTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(vec![1; text.len()])
    }

    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        *self.decode_calls.lock().unwrap() += 1;
        self.inner.decode(token_ids, skip_special_tokens)
    }

    fn eos_token_id(&self) -> Option<i64> {
        Some(99)
    }
}

struct FakeRunner {
    tokens: Vec<u32>,
    delay: Duration,
    calls: Arc<Mutex<Vec<(String, ThreadId)>>>,
}

impl ModelRunner for FakeRunner {
    fn run(&mut self, seqs: &[&Sequence], _is_prefill: bool) -> Result<Vec<u32>> {
        self.calls
            .lock()
            .unwrap()
            .push(("run".to_string(), std::thread::current().id()));
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        Ok(seqs
            .iter()
            .map(|s| self.tokens[s.num_completion_tokens() % self.tokens.len()])
            .collect())
    }

    fn exit(&mut self) -> Result<()> {
        self.calls
            .lock()
            .unwrap()
            .push(("exit".to_string(), std::thread::current().id()));
        Ok(())
    }
}

fn make_factory(
    tokens: Vec<u32>,
    delay: Duration,
) -> (
    impl FnOnce() -> Result<LLMEngine<FakeRunner>> + Send + 'static,
    Arc<Mutex<Vec<(String, ThreadId)>>>,
) {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let calls_ref = Arc::clone(&calls);
    let factory = move || {
        calls_ref
            .lock()
            .unwrap()
            .push(("init".to_string(), std::thread::current().id()));
        let mut config = Config::for_test();
        config.eos = 99;
        let runner = FakeRunner {
            tokens,
            delay,
            calls: calls_ref,
        };
        let tok: Arc<dyn TokenizerBackend> = Arc::new(ByteTestTokenizer::new());
        Ok(LLMEngine::new(config, runner, tok))
    };
    (factory, calls)
}

#[test]
fn test_incremental_text_and_final_utf8_flush() {
    for (tokens, expected) in [
        (vec![20u32, 21, 22, 23, 99], "你!"),
        (vec![20u32], "\u{FFFD}"),
    ] {
        let tok = ByteTestTokenizer::new();
        let mut acc = TextAccumulator::new();
        let mut chunks = Vec::new();
        for t in tokens {
            acc.push(t);
            chunks.push(acc.flush(&tok, false).unwrap());
        }
        chunks.push(acc.flush(&tok, true).unwrap());
        assert_eq!(chunks.concat(), expected);
        assert_eq!(acc.text, expected);
        assert_eq!(acc.flush(&tok, true).unwrap(), "");
    }
}

#[tokio::test]
async fn test_http_stream_utf8_nonstream_validation_and_thread_ownership() {
    let (factory, calls) = make_factory(vec![20, 21, 22, 23, 99], Duration::ZERO);
    let worker = InferenceWorker::start(factory, 256).await.unwrap();
    let app = create_router(Arc::clone(&worker));

    // Streaming SSE request
    let req = Request::builder()
        .method("POST")
        .uri("/generate")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::json!({"prompt": vec![1u32; 13], "max_tokens": 8, "stream": true})
                .to_string(),
        ))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(body_bytes.to_vec()).unwrap();

    let mut token_events = Vec::new();
    let mut done_event = None;
    for block in text.trim().split("\n\n") {
        let mut lines = block.lines();
        let ev = lines.next().unwrap().strip_prefix("event: ").unwrap();
        let data: serde_json::Value =
            serde_json::from_str(lines.next().unwrap().strip_prefix("data: ").unwrap()).unwrap();
        if ev == "token" {
            token_events.push(data);
        } else if ev == "done" {
            done_event = Some(data);
        }
    }
    let done = done_event.expect("missing done event");
    let got_ids: Vec<u64> = token_events
        .iter()
        .map(|e| e["token_id"].as_u64().unwrap())
        .collect();
    assert_eq!(got_ids, vec![20, 21, 22, 23, 99]);
    let joined: String = token_events
        .iter()
        .map(|e| e["text"].as_str().unwrap())
        .collect();
    assert_eq!(joined, "你!");
    assert_eq!(done["text"].as_str().unwrap(), "你!");
    assert_eq!(done["finish_reason"].as_str().unwrap(), "stop");

    // Non-streaming text prompt
    let req = Request::builder()
        .method("POST")
        .uri("/generate")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::json!({"prompt": "abc", "max_tokens": 8}).to_string(),
        ))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let final_json: serde_json::Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(final_json["text"].as_str().unwrap(), "你!");

    // Validation checks
    for bad in [
        serde_json::json!({"prompt": [], "max_tokens": 1}),
        serde_json::json!({"prompt": [100], "max_tokens": 1}),
        serde_json::json!({"prompt": [1], "max_tokens": 256}),
    ] {
        let req = Request::builder()
            .method("POST")
            .uri("/generate")
            .header("content-type", "application/json")
            .body(Body::from(bad.to_string()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // Health check
    let req = Request::builder()
        .method("GET")
        .uri("/health")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let health: serde_json::Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(health["active"], 0);
    assert_eq!(health["kv_used"], 0);
    assert_eq!(health["kv_free"], health["kv_total"]);
    assert!(health["steps"].as_u64().unwrap() >= 10);

    worker.stop().await;

    let recorded = calls.lock().unwrap();
    let unique_threads: std::collections::HashSet<_> =
        recorded.iter().map(|(_, tid)| *tid).collect();
    assert_eq!(unique_threads.len(), 1);
    assert_ne!(recorded[0].1, std::thread::current().id());
    assert_eq!(recorded.last().unwrap().0, "exit");
}

#[tokio::test]
async fn test_dynamic_submit_cancel_queue_limit_and_shutdown() {
    let (factory, calls) = make_factory(vec![23], Duration::from_millis(2));
    let worker = InferenceWorker::start(factory, 2).await.unwrap();
    let body = GenerateRequest {
        prompt: PromptField::Tokens(vec![1; 20]),
        temperature: 0.0,
        max_tokens: 100,
        stream: false,
        request_id: None,
        ignore_eos: true,
    };

    let (tag1, mut rx1) = worker.submit(body.clone(), "first".to_string()).await.unwrap();
    let (_tag2, mut rx2) = worker
        .submit(body.clone(), "second".to_string())
        .await
        .unwrap();

    let dup = worker.submit(body.clone(), "first".to_string()).await;
    assert_eq!(dup.unwrap_err().status, StatusCode::CONFLICT);
    let full = worker.submit(body.clone(), "third".to_string()).await;
    assert_eq!(full.unwrap_err().status, StatusCode::TOO_MANY_REQUESTS);

    assert!(worker.cancel("first".to_string()).await.unwrap());
    assert!(worker.cancel("second".to_string()).await.unwrap());
    assert!(!worker.cancel("unknown".to_string()).await.unwrap());

    for rx in [&mut rx1, &mut rx2] {
        loop {
            if let Some(StreamItem::Done(d)) = rx.recv().await {
                assert_eq!(d.finish_reason, "cancelled");
                break;
            }
        }
    }

    // Stale generation tag cannot cancel a reused request_id.
    let (_new_tag, mut rx_new) = worker.submit(body.clone(), "first".to_string()).await.unwrap();
    worker.cancel_nowait("first".to_string(), Some(tag1));
    assert_eq!(worker.health().await.unwrap().active, 1);

    worker.stop().await;
    loop {
        if let Some(StreamItem::Done(d)) = rx_new.recv().await {
            assert_eq!(d.finish_reason, "cancelled");
            break;
        }
    }
    assert_eq!(calls.lock().unwrap().last().unwrap().0, "exit");
}

#[test]
fn test_reject_final_kv_overflow_but_allow_uncached_final_token() {
    let mut config = Config::for_test();
    config.num_kvcache_blocks = 2;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let runner = FakeRunner {
        tokens: vec![23],
        delay: Duration::ZERO,
        calls,
    };
    let tok: Arc<dyn TokenizerBackend> = Arc::new(ByteTestTokenizer::new());
    let mut engine = LLMEngine::new(config, runner, tok);

    let err = engine.add_request(
        PromptInput::Tokens(vec![1; 4]),
        SamplingParams::new(1.0, 6, false).unwrap(),
    );
    assert!(err.is_err());
    engine
        .add_request(
            PromptInput::Tokens(vec![1; 4]),
            SamplingParams::new(1.0, 5, false).unwrap(),
        )
        .unwrap();
    assert_eq!(engine.scheduler.waiting.len(), 1);
}
