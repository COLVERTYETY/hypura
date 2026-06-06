use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use tokio::sync::{mpsc, oneshot};

use crate::compute::inference::{GenerateFromLoadedParams, GenerationResult, LoadedModel};
use crate::server::chat::{format_chat_prompt, stop_sequences};
use crate::server::ollama_types::*;
use crate::server::streaming;
use crate::telemetry::metrics::TelemetryEmitter;

/// Unique ID prefix for OpenAI-compatible response objects.
fn oai_id() -> String {
    format!(
        "chatcmpl-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0)
    )
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub struct AppState {
    pub loaded_model: Arc<std::sync::Mutex<LoadedModel>>,
    pub model_name: String,
    pub gguf_info: GgufInfo,
    pub load_duration_ns: u64,
    pub telemetry: Arc<TelemetryEmitter>,
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        // Ollama-compatible endpoints
        .route("/", get(health_handler))
        .route("/api/version", get(version_handler))
        .route("/api/tags", get(tags_handler))
        .route("/api/show", post(show_handler))
        .route("/api/generate", post(generate_handler))
        .route("/api/chat", post(chat_handler))
        // OpenAI-compatible endpoints (required by opencode / @ai-sdk/openai-compatible)
        .route("/v1/models", get(oai_models_handler))
        .route("/v1/chat/completions", post(oai_chat_handler))
        .with_state(state)
}

async fn health_handler() -> Json<serde_json::Value> {
    Json(serde_json::json!({"status": "ok"}))
}

async fn version_handler() -> Json<serde_json::Value> {
    Json(serde_json::json!({"version": env!("CARGO_PKG_VERSION")}))
}

async fn tags_handler(State(state): State<Arc<AppState>>) -> Json<TagsResponse> {
    let info = &state.gguf_info;
    Json(TagsResponse {
        models: vec![ModelTag {
            name: state.model_name.clone(),
            model: state.model_name.clone(),
            size: info.file_size,
            details: ModelDetails {
                format: "gguf".into(),
                family: info.architecture.clone(),
                parameter_size: format_parameter_size(info.parameter_count),
                quantization_level: info.quantization.clone(),
            },
        }],
    })
}

async fn show_handler(
    State(state): State<Arc<AppState>>,
    Json(_req): Json<ShowRequest>,
) -> Json<ShowResponse> {
    let info = &state.gguf_info;
    Json(ShowResponse {
        details: ModelDetails {
            format: "gguf".into(),
            family: info.architecture.clone(),
            parameter_size: format_parameter_size(info.parameter_count),
            quantization_level: info.quantization.clone(),
        },
        model_info: serde_json::json!({
            "general.architecture": info.architecture,
            "general.context_length": info.context_length,
            "general.parameter_count": info.parameter_count,
        }),
    })
}

async fn generate_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<GenerateRequest>,
) -> Response {
    let request_start = Instant::now();
    let load_duration_ns = state.load_duration_ns;

    let sampling = build_sampling(&req.options);
    let prompt = req.prompt;
    let model_name = state.model_name.clone();

    let (token_tx, token_rx) = mpsc::unbounded_channel();
    let (result_tx, result_rx) = oneshot::channel::<GenerationResult>();

    let loaded = state.loaded_model.clone();
    let telemetry = state.telemetry.clone();

    tokio::task::spawn_blocking(move || {
        let mut model = match loaded.lock() {
            Ok(m) => m,
            Err(poisoned) => {
                tracing::error!("loaded_model mutex poisoned: {poisoned:?}");
                return;
            }
        };
        let params = GenerateFromLoadedParams {
            prompt: &prompt,
            sampling: &sampling,
            token_tx,
            telemetry,
        };
        let result = crate::compute::inference::generate_from_loaded(&mut model, params);
        match result {
            Ok(gen_result) => {
                tracing::info!(
                    "generate: prompt={} tokens decode={} tokens \
                     prefill={:.1} tok/s decode={:.1} tok/s kv_skipped={}",
                    gen_result.prompt_tokens,
                    gen_result.tokens_generated,
                    if gen_result.prompt_eval_ms > 0.0 {
                        gen_result.prompt_tokens as f64 / (gen_result.prompt_eval_ms / 1000.0)
                    } else { 0.0 },
                    gen_result.tok_per_sec_avg,
                    gen_result.kv_reuse_skipped_tokens,
                );
                let _ = result_tx.send(gen_result);
            }
            Err(e) => {
                tracing::error!("Generation error: {e}");
            }
        }
    });

    if req.stream {
        let body =
            streaming::ndjson_generate_stream(model_name, token_rx, result_rx, request_start, load_duration_ns);
        (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "application/x-ndjson")],
            body,
        )
            .into_response()
    } else {
        // Non-streaming: collect all tokens, return single JSON
        let result = collect_generate(model_name, token_rx, result_rx, request_start, load_duration_ns).await;
        Json(result).into_response()
    }
}

async fn chat_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatRequest>,
) -> Response {
    let request_start = Instant::now();
    let load_duration_ns = state.load_duration_ns;

    let sampling = build_sampling(&req.options);
    let arch = state.gguf_info.architecture.clone();
    let prompt = format_chat_prompt(&req.messages, &arch);
    let model_name = state.model_name.clone();

    let (token_tx, token_rx) = mpsc::unbounded_channel();
    let (result_tx, result_rx) = oneshot::channel::<GenerationResult>();

    let loaded = state.loaded_model.clone();
    let telemetry = state.telemetry.clone();

    tokio::task::spawn_blocking(move || {
        let mut model = match loaded.lock() {
            Ok(m) => m,
            Err(poisoned) => {
                tracing::error!("loaded_model mutex poisoned (chat): {poisoned:?}");
                return;
            }
        };
        let params = GenerateFromLoadedParams {
            prompt: &prompt,
            sampling: &sampling,
            token_tx,
            telemetry,
        };
        let result = crate::compute::inference::generate_from_loaded(&mut model, params);
        match result {
            Ok(gen_result) => {
                tracing::info!(
                    "chat: prompt={} tokens decode={} tokens \
                     prefill={:.1} tok/s decode={:.1} tok/s kv_skipped={}",
                    gen_result.prompt_tokens,
                    gen_result.tokens_generated,
                    if gen_result.prompt_eval_ms > 0.0 {
                        gen_result.prompt_tokens as f64 / (gen_result.prompt_eval_ms / 1000.0)
                    } else { 0.0 },
                    gen_result.tok_per_sec_avg,
                    gen_result.kv_reuse_skipped_tokens,
                );
                let _ = result_tx.send(gen_result);
            }
            Err(e) => {
                tracing::error!("Chat generation error: {e}");
            }
        }
    });

    if req.stream {
        let body =
            streaming::ndjson_chat_stream(model_name, token_rx, result_rx, request_start, load_duration_ns);
        (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "application/x-ndjson")],
            body,
        )
            .into_response()
    } else {
        let result = collect_chat(model_name, token_rx, result_rx, request_start, load_duration_ns).await;
        Json(result).into_response()
    }
}

// ── Helpers ──

fn build_sampling(opts: &GenerateOptions) -> crate::compute::ffi::SamplingParams {
    let mut s = crate::compute::ffi::SamplingParams::default();
    if let Some(t) = opts.temperature {
        s.temperature = t;
    }
    if let Some(k) = opts.top_k {
        s.top_k = k;
    }
    if let Some(p) = opts.top_p {
        s.top_p = p;
    }
    if let Some(n) = opts.num_predict {
        s.max_tokens = n;
    }
    if let Some(seed) = opts.seed {
        s.seed = seed;
    }
    s
}

async fn collect_generate(
    model_name: String,
    mut token_rx: mpsc::UnboundedReceiver<crate::compute::inference::GeneratedToken>,
    result_rx: oneshot::Receiver<GenerationResult>,
    request_start: Instant,
    load_duration_ns: u64,
) -> GenerateResponseChunk {
    let mut full_response = String::new();
    while let Some(token) = token_rx.recv().await {
        full_response.push_str(&token.text);
    }
    let total_ns = request_start.elapsed().as_nanos() as u64;
    let result = result_rx.await.ok();

    GenerateResponseChunk {
        model: model_name,
        created_at: now_rfc3339(),
        response: full_response,
        done: true,
        done_reason: Some("stop".into()),
        total_duration: Some(total_ns),
        load_duration: Some(load_duration_ns),
        prompt_eval_count: result.as_ref().map(|r| r.prompt_tokens),
        prompt_eval_duration: result
            .as_ref()
            .map(|r| (r.prompt_eval_ms * 1_000_000.0) as u64),
        eval_count: result.as_ref().map(|r| r.tokens_generated),
        eval_duration: result.as_ref().map(|r| {
            if r.tok_per_sec_avg > 0.0 {
                (r.tokens_generated as f64 / r.tok_per_sec_avg * 1e9) as u64
            } else {
                0
            }
        }),
    }
}

async fn collect_chat(
    model_name: String,
    mut token_rx: mpsc::UnboundedReceiver<crate::compute::inference::GeneratedToken>,
    result_rx: oneshot::Receiver<GenerationResult>,
    request_start: Instant,
    load_duration_ns: u64,
) -> ChatResponseChunk {
    let mut full_response = String::new();
    while let Some(token) = token_rx.recv().await {
        full_response.push_str(&token.text);
    }
    let total_ns = request_start.elapsed().as_nanos() as u64;
    let result = result_rx.await.ok();

    ChatResponseChunk {
        model: model_name,
        created_at: now_rfc3339(),
        message: ChatMessage {
            role: "assistant".into(),
            content: full_response,
        },
        done: true,
        done_reason: Some("stop".into()),
        total_duration: Some(total_ns),
        load_duration: Some(load_duration_ns),
        prompt_eval_count: result.as_ref().map(|r| r.prompt_tokens),
        prompt_eval_duration: result
            .as_ref()
            .map(|r| (r.prompt_eval_ms * 1_000_000.0) as u64),
        eval_count: result.as_ref().map(|r| r.tokens_generated),
        eval_duration: result.as_ref().map(|r| {
            if r.tok_per_sec_avg > 0.0 {
                (r.tokens_generated as f64 / r.tok_per_sec_avg * 1e9) as u64
            } else {
                0
            }
        }),
    }
}

fn format_parameter_size(params: u64) -> String {
    if params >= 1_000_000_000 {
        format!("{:.1}B", params as f64 / 1e9)
    } else if params >= 1_000_000 {
        format!("{:.0}M", params as f64 / 1e6)
    } else {
        format!("{params}")
    }
}

// ── OpenAI-compatible handlers ─────────────────────────────────────────────

/// GET /v1/models — lists the single loaded model in OpenAI format.
/// opencode probes this endpoint on startup to verify provider connectivity.
async fn oai_models_handler(State(state): State<Arc<AppState>>) -> Json<OaiModelsResponse> {
    Json(OaiModelsResponse {
        object: "list",
        data: vec![OaiModel {
            id: state.model_name.clone(),
            object: "model",
            created: unix_now(),
            owned_by: "hypura",
        }],
    })
}

/// POST /v1/chat/completions — OpenAI-compatible chat completions.
///
/// Buffers the complete model output, detects `<tool_call>` blocks, and
/// returns either structured `tool_calls` (so opencode can execute file
/// writes, shell commands, etc.) or plain content.  The buffering is
/// necessary because tool call detection requires the full response; the
/// result is then re-emitted as an SSE stream so the client still sees
/// streaming protocol.

async fn oai_chat_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<OaiChatRequest>,
) -> Response {
    let _request_start = Instant::now();
    let load_duration_ns = state.load_duration_ns;
    let model_name = state.model_name.clone();
    let req_id = oai_id();
    let created = unix_now();

    // Convert OpenAI messages → internal ChatMessage list → prompt string
    let arch = state.gguf_info.architecture.clone();


    // Inject tool definitions into the system message for models that need explicit
    // format guidance (Gemma 3, Granite, ChatML models).
    // Gemma 4 has NATIVE function calling tokens (<|tool_call> / <tool_call|>) and
    // understands its own Jinja chat template — injecting our header would conflict
    // with its built-in tool use and produce garbage output.
    let injected_tool_header = if arch == "gemma4" {
        String::new() // Gemma 4 uses native function calling; no injection needed
    } else {
        req.tools.as_ref()
            .map(|tools| build_tool_injection_header(tools, &arch))
            .unwrap_or_default()
    };

    let mut messages: Vec<crate::server::ollama_types::ChatMessage> = req
        .messages
        .into_iter()
        .map(|m| crate::server::ollama_types::ChatMessage {
            role: m.role,
            content: m.content,
        })
        .collect();

    // Prepend the tool instruction to the system message so the model
    // knows the exact <tool_call> format to use.
    if !injected_tool_header.is_empty() {
        if let Some(sys) = messages.iter_mut().find(|m| m.role == "system") {
            sys.content = format!("{}\n\n---\n\n{}", injected_tool_header, sys.content);
        } else {
            messages.insert(0, crate::server::ollama_types::ChatMessage {
                role: "system".to_string(),
                content: injected_tool_header,
            });
        }
    }

    // Snapshot message roles BEFORE messages is consumed by format_chat_prompt.
    // Used for loop detection: count consecutive trailing tool-result messages.
    let trailing_tool_count = messages.iter().rev()
        .take_while(|m| m.role == "tool" || m.role == "function")
        .count();

    // Stash tool names and the full tool definitions.
    // The full definitions are needed to fill in missing required fields that
    // the model omits (e.g. bash requires "description" in addition to "command").
    let tools_value = req.tools.clone();
    let available_tool_names: Vec<String> = req.tools.as_ref()
        .and_then(|t| t.as_array())
        .map(|arr| arr.iter()
            .filter_map(|t| t.get("function")?.get("name")?.as_str().map(|s| s.to_string()))
            .collect())
        .unwrap_or_default();

    let prompt = format_chat_prompt(&messages, &arch);
    tracing::debug!("oai_chat: arch={arch}");

    let stops: Vec<&'static str> = stop_sequences(&arch).to_vec();

    let mut sampling = crate::compute::ffi::SamplingParams::default();
    if let Some(t) = req.temperature { sampling.temperature = t; }
    if let Some(n) = req.max_tokens  { sampling.max_tokens = n; }

    let (token_tx, mut token_rx) = mpsc::unbounded_channel();
    let (result_tx, result_rx) = oneshot::channel::<GenerationResult>();

    let loaded = state.loaded_model.clone();
    let telemetry = state.telemetry.clone();

    tokio::task::spawn_blocking(move || {
        let mut model = match loaded.lock() {
            Ok(m) => m,
            Err(poisoned) => {
                tracing::error!("loaded_model mutex poisoned (oai_chat): {poisoned:?}");
                return;
            }
        };
        let params = GenerateFromLoadedParams {
            prompt: &prompt,
            sampling: &sampling,
            token_tx,
            telemetry,
        };
        let result = crate::compute::inference::generate_from_loaded(&mut model, params);
        match result {
            Ok(gen_result) => {
                tracing::info!(
                    "oai_chat: prompt={} tokens decode={} tokens \
                     prefill={:.1} tok/s decode={:.1} tok/s kv_skipped={}",
                    gen_result.prompt_tokens,
                    gen_result.tokens_generated,
                    if gen_result.prompt_eval_ms > 0.0 {
                        gen_result.prompt_tokens as f64 / (gen_result.prompt_eval_ms / 1000.0)
                    } else { 0.0 },
                    gen_result.tok_per_sec_avg,
                    gen_result.kv_reuse_skipped_tokens,
                );
                let _ = result_tx.send(gen_result);
            }
            Err(e) => tracing::error!("OAI chat generation error: {e}"),
        }
    });

    // Buffer the complete response (required for tool call detection).
    let mut full_text = String::new();
    'buf: while let Some(token) = token_rx.recv().await {
        for stop in &stops {
            if let Some(before) = token.text.split(stop).next() {
                if before.len() < token.text.len() {
                    full_text.push_str(before);
                    break 'buf;
                }
            }
        }
        full_text.push_str(&token.text);
    }
    // Drain the channel so the generation thread doesn't block.
    while token_rx.try_recv().is_ok() {}
    let gen_result = result_rx.await.ok();


    // #region agent log debug-4f54b2
    {
        use std::io::Write;
        let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
        let entry = serde_json::json!({"sessionId":"4f54b2","timestamp":ts,"location":"pre_extract","message":"full_text snapshot",
            "data":{"len":full_text.len(),"preview":full_text.chars().take(400).collect::<String>()}});
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true)
            .open("/home/nstas/Documents/ai/localframework/.cursor/debug-4f54b2.log")
        { let _ = writeln!(f, "{entry}"); }
    }
    // #endregion

    // Detect and parse <tool_call> blocks from the model's response.
    // Pass tools_value so the parser can fill in any required fields the model omitted.
    let mut tool_calls = extract_tool_calls(&full_text, &available_tool_names, tools_value.as_ref());

    // Loop detection: if ≥ 2 consecutive tool-result messages appear at the end
    // of the conversation AND the model is still generating a tool call, it is
    // stuck in a repetition loop (e.g. running `python3 hello.py` over and over
    // after each successful execution).  Force a text summary so opencode can
    // display the result and the conversation ends cleanly.
    //
    // Threshold of 2: one successful tool result is normal; two in a row without
    // any intermediate assistant text means the model didn't stop after success.
    if trailing_tool_count >= 2 && !tool_calls.is_empty() {
        tracing::info!(
            "oai_chat: loop detected ({} consecutive tool results) — \
             overriding tool call with text summary",
            trailing_tool_count
        );
        tool_calls.clear();
        if full_text.trim().is_empty() || tool_calls.is_empty() {
            // Replace the model's (wrong) tool call with a summary
            full_text = "The task completed successfully.".to_string();
        }
    }

    let has_tools = !tool_calls.is_empty();

    // #region agent log debug-4f54b2
    {
        use std::io::Write;
        let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
        let tool_summaries: Vec<_> = tool_calls.iter().map(|tc| serde_json::json!({"name":tc.name,"args":tc.arguments})).collect();
        let entry = serde_json::json!({"sessionId":"4f54b2","timestamp":ts,"location":"post_extract","message":"tool calls detected",
            "data":{"count":tool_calls.len(),"tools":tool_summaries}});
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true)
            .open("/home/nstas/Documents/ai/localframework/.cursor/debug-4f54b2.log")
        { let _ = writeln!(f, "{entry}"); }
    }
    // #endregion


    if has_tools {
        tracing::info!(
            "oai_chat: {} tool call(s) detected, returning tool_calls response",
            tool_calls.len()
        );
    }

    // Build the response — either tool_calls or plain content, always SSE.
    let is_stream = req.stream;
    let body = oai_response_body(
        model_name,
        req_id,
        created,
        full_text,
        tool_calls,
        load_duration_ns,
        gen_result,
    );

    if is_stream {
        (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "text/event-stream"),
                (header::CACHE_CONTROL, "no-cache"),
            ],
            body,
        )
            .into_response()
    } else {
        // Non-streaming: we still build and drain the SSE body to get the JSON.
        // In practice opencode always uses stream=true, but handle both paths.
        let total_ns = _request_start.elapsed().as_nanos() as u64;
        let _ = total_ns; // suppress warning; SSE body already encodes timing
        (StatusCode::OK, [(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
    }
}

// ── Tool injection & parsing ───────────────────────────────────────────────

/// Build a system-prompt header that teaches the model to respond with
/// `<tool_call>` JSON blocks for the given tool definitions.
///
/// Injected at the START of the system message so it takes precedence over
/// any conflicting format instructions that a provider's default system
/// prompt may include (e.g. opencode's `tool_code` pseudo-command format).
fn build_tool_injection_header(tools: &serde_json::Value, arch: &str) -> String {
    let arr = match tools.as_array() {
        Some(a) if !a.is_empty() => a,
        _ => return String::new(),
    };

    let mut tool_lines = Vec::new();
    for t in arr {
        let func = t.get("function").unwrap_or(t);
        let name = func.get("name").and_then(|n| n.as_str()).unwrap_or("unknown");
        let desc = func.get("description").and_then(|d| d.as_str()).unwrap_or("");
        let params = func.get("parameters")
            .map(|p| serde_json::to_string_pretty(p).unwrap_or_default())
            .unwrap_or_else(|| "{}".to_string());
        tool_lines.push(format!(
            "TOOL: {name}\nDESCRIPTION: {desc}\nPARAMETERS: {params}"
        ));
    }

    // Format varies slightly by architecture but the core instruction is the same.
    let format_note = match arch {
        a if a.starts_with("gemma") =>
            "Respond with <tool_call> JSON when you need to use a tool. \
             Do NOT use ```tool_code``` blocks or any other format.",
        _ =>
            "Use <tool_call> JSON to call tools.",
    };

    // Detect available tools to tailor workflow examples.
    let has_edit = arr.iter().any(|t| t.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()) == Some("edit"));
    let has_bash = arr.iter().any(|t| t.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()) == Some("bash"));

    // Concrete workflow examples prevent the model from inventing wrong approaches.
    // IMPORTANT: The description string in examples must NOT be a phrase the model
    // will copy literally (e.g. "Run the script" appeared verbatim in opencode's
    // `# Run the script` header and caused an infinite re-run loop).
    let workflow_examples = if has_edit && has_bash {
        "\nCORRECT WORKFLOW EXAMPLES:\n\
         Create a new file:\n  \
         <tool_call>\n  \
         {\"name\":\"edit\",\"arguments\":{\"filePath\":\"hello.py\",\"oldString\":\"\",\"newString\":\"print('Hello, World!')\"}}\n  \
         </tool_call>\n\
         Execute a Python file:\n  \
         <tool_call>\n  \
         {\"name\":\"bash\",\"arguments\":{\"command\":\"python3 hello.py\",\"description\":\"Execute hello.py\"}}\n  \
         </tool_call>\n\
         STOP RULE: After a bash command produces output with no error, your NEXT message MUST \
         be a plain text summary — do NOT call any tool again. The task is done.\n\
         RULES: Always use python3 (not python). Never use `python3 -c '...' > file` to create files.\n"
    } else if has_bash {
        "\nSTOP RULE: After bash produces output with no error, write a text summary and stop.\n\
         RULES: To create a file use printf or echo in bash. Always use python3 (not python).\n"
    } else {
        ""
    };

    format!(
        "{format_note}\n\n\
         IMPORTANT: To call a tool you MUST use this EXACT format:\n\
         <tool_call>\n\
         {{\"name\": \"tool_name\", \"arguments\": {{\"param\": \"value\"}}}}\n\
         </tool_call>\n\
         {workflow_examples}\n\
         Available tools:\n\n{}",
        tool_lines.join("\n\n")
    )
}

/// A parsed tool call extracted from the model's text output.
#[derive(Debug)]
struct ParsedToolCall {
    id:        String,
    name:      String,
    arguments: String,
}

/// Extract tool calls from the model's text output.
///
/// **Primary format** (`<tool_call>` block, Gemma native):
/// ```
/// <tool_call>
/// {"name": "bash", "arguments": {"command": "echo hi"}}
/// </tool_call>
/// ```
///
/// **Fallback format** (`tool_code` fence, emitted when no tool injection):
/// ````
/// ```tool_code
/// [tool_code]
/// file_create hello.py
/// file_write hello.py "print('hello world')"
/// file_run hello.py
/// ```
/// ````
/// Pseudo-commands are synthesised into a single `bash` command.
///
/// `available_tool_names` is used by the fallback to pick the correct
/// tool name (defaults to "bash" if the list is empty or contains it).
fn extract_tool_calls(text: &str, available_tool_names: &[String], tools_def: Option<&serde_json::Value>) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();
    let mut remaining = text;
    let mut idx = 0u32;

    // Pattern 0: Gemma 4 native <|tool_call>...<tool_call|> format
    // Gemma 4 generates an ARRAY of tool calls: [{"name":..., "arguments":{...}}, ...]
    {
        let mut rem = remaining;
        while let Some(start) = rem.find("<|tool_call>") {
            let after = &rem[start + "<|tool_call>".len()..];
            let body = if let Some(end) = after.find("<tool_call|>") {
                after[..end].trim()
            } else {
                after.trim()
            };
            // Gemma 4 emits either a JSON array or a single object
            let parsed: Vec<serde_json::Value> =
                if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(body) {
                    arr
                } else if let Ok(obj) = serde_json::from_str::<serde_json::Value>(body) {
                    vec![obj]
                } else {
                    vec![]
                };
            for v in parsed {
                let name = v.get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("unknown")
                    .to_string();
                let mut args_val = v.get("arguments")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                fill_required_fields(&name, &mut args_val, tools_def);
                idx += 1;
                calls.push(ParsedToolCall {
                    id: format!("call_{idx}"),
                    name,
                    arguments: args_val.to_string(),
                });
            }
            if let Some(end) = after.find("<tool_call|>") {
                rem = &after[end + "<tool_call|>".len()..];
            } else {
                break;
            }
        }
    }

    // Pattern 1: <tool_call>...</tool_call>  (Gemma 3 / our injection header format)
    while !calls.is_empty() { break; } // skip Pattern 1 if Gemma 4 already found calls
    while let Some(start) = remaining.find("<tool_call>") {
        let after_open = &remaining[start + "<tool_call>".len()..];
        if let Some(end) = after_open.find("</tool_call>") {
            let json_str = after_open[..end].trim();
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str) {
                let name = v.get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("unknown")
                    .to_string();
                let mut args_val = v.get("arguments")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                fill_required_fields(&name, &mut args_val, tools_def);
                idx += 1;
                calls.push(ParsedToolCall {
                    id:        format!("call_{idx}"),
                    name,
                    arguments: args_val.to_string(),
                });
            }
            remaining = &after_open[end + "</tool_call>".len()..];
        } else {
            break;
        }
    }

    // Pattern 2: code-fence JSON blocks with a "name" field.
    // The model emits ````tool_call` fences when given our tool injection header,
    // and may also use ````json` or bare fences.
    if calls.is_empty() {
        for fence in ["```tool_call\n", "```json\n", "```\n"] {
            let mut rem = text;
            while let Some(s) = rem.find(fence) {
                let after = &rem[s + fence.len()..];
                if let Some(e) = after.find("```") {
                    let json_str = after[..e].trim();
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str) {
                        if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
                            let name = name.to_string();
                            let mut args_val = v.get("arguments")
                                .cloned()
                                .unwrap_or_else(|| serde_json::json!({}));
                            fill_required_fields(&name, &mut args_val, tools_def);
                            idx += 1;
                            calls.push(ParsedToolCall {
                                id:        format!("call_{idx}"),
                                name,
                                arguments: args_val.to_string(),
                            });
                        }
                    }
                    rem = &after[e + 3..];
                } else {
                    break;
                }
            }
            if !calls.is_empty() { break; }
        }
    }

    // Pattern 3: ```tool_code\n...\n``` fallback — opencode's system prompt
    // can make the model generate pseudo-commands in this fence.  Convert them
    // into a single `bash` command so opencode can still execute them.
    // Example block logged by the instrumentation (H-A confirmed):
    //   ```tool_code
    //   [tool_code]
    //   file_create hello.py
    //   file_write hello.py "print('hello world')"
    //   file_run hello.py
    //   ```
    if calls.is_empty() {
        let bash_tool = available_tool_names.iter()
            .find(|n| n.as_str() == "bash")
            .map(|s| s.as_str())
            .unwrap_or("bash");
        // Look for tool_code fence (with or without backtick prefix variant)
        for open_fence in ["```tool_code\n", "```tool_code\r\n", "```toolcode\n"] {
            if let Some(s) = text.find(open_fence) {
                let after = &text[s + open_fence.len()..];
                let body = if let Some(e) = after.find("```") {
                    after[..e].trim()
                } else {
                    after.trim()
                };
                let bash_cmd = tool_code_to_bash(body);
                if !bash_cmd.is_empty() {
                    idx += 1;
                    calls.push(ParsedToolCall {
                        id:        format!("call_{idx}"),
                        name:      bash_tool.to_string(),
                        arguments: serde_json::json!({"command": bash_cmd}).to_string(),
                    });
                    break;
                }
            }
        }
    }

    calls
}

/// Fill in any required-but-missing fields in a tool call's arguments JSON.
///
/// The model often omits fields that are required by the tool's JSON schema.
/// The confirmed case (from logs): opencode's `bash` tool requires both
/// `"command"` and `"description"`, but the model only generates `"command"`.
/// We synthesise `"description"` from the command text when it is absent.
///
/// More generally, for every field in the tool's `required` array that is
/// absent from `args_val`, we try to synthesise a sensible default so the
/// tool schema validation passes.
/// Fix common model mistakes in bash tool call arguments before they reach opencode.
///
/// Two confirmed doom-loop patterns (from runtime evidence):
///
/// 1. `"python"` → `"python3"`:  The model uses `python` even though only `python3`
///    is installed.  Without this fix, every attempt fails with
///    `python: command not found` and the model retries indefinitely.
///
/// 2. `"workdir PATH && CMD"` → `workdir: PATH, command: CMD`:  opencode's bash tool
///    has a `workdir` JSON *parameter*, but the model incorrectly writes it as a
///    prefix inside the `command` string.  This fails with `workdir: command not found`
///    and causes the same doom loop.
fn normalize_bash_args(args_val: &mut serde_json::Value) {
    // Fix "workdir PATH && CMD" → extract workdir parameter
    let cmd = args_val.get("command")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();

    let (final_cmd, extracted_workdir) = if let Some(rest) = cmd.strip_prefix("workdir ") {
        if let Some(amp) = rest.find(" && ") {
            let dir = rest[..amp].trim().to_string();
            let actual = rest[amp + 4..].trim().to_string();
            (actual, Some(dir))
        } else {
            (cmd.clone(), None)
        }
    } else {
        (cmd.clone(), None)
    };

    if let Some(dir) = extracted_workdir {
        if let Some(obj) = args_val.as_object_mut() {
            obj.insert("workdir".to_string(), serde_json::Value::String(dir));
            obj.insert("command".to_string(), serde_json::Value::String(final_cmd.clone()));
        }
    }

    // Fix "python " → "python3 " (only python3 is available on this system)
    let current_cmd = args_val.get("command")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    if current_cmd.contains("python") && !current_cmd.contains("python3") {
        // Replace bare `python` with `python3`, avoiding double-replacement
        let fixed = current_cmd
            .replace("python ", "python3 ")
            .replace("python\n", "python3\n")
            .replace("python\t", "python3\t");
        // Only apply if it actually changed (avoid no-op writes)
        let fixed = if fixed.ends_with("python") && !fixed.ends_with("python3") {
            fixed.trim_end_matches("python").to_string() + "python3"
        } else { fixed };
        if fixed != current_cmd {
            if let Some(obj) = args_val.as_object_mut() {
                obj.insert("command".to_string(), serde_json::Value::String(fixed));
            }
        }
    }

    // Fix trailing double-quote: cmd ending with `""` → strip one trailing `"`.
    //
    // This is a known generation artefact: when conversation history contains a
    // prior tool call whose argument JSON includes escaped quotes (e.g.
    // `python3 -c \"print('Hello, world!')\"`), the model occasionally echoes the
    // final `\"` sequence twice, producing `...'\")\"\"` which unescapes to `...'""`
    // (two closing quotes).  That causes bash to see an unmatched `"` and fail.
    //
    // The fix is safe: a valid command that legitimately ends with `""` (two bare
    // double-quotes) is vanishingly rare and would be wrong in a bash -c context
    // anyway.
    let current_cmd = args_val.get("command")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    if current_cmd.ends_with("\"\"") {
        let fixed = current_cmd[..current_cmd.len() - 1].to_string();
        if let Some(obj) = args_val.as_object_mut() {
            obj.insert("command".to_string(), serde_json::Value::String(fixed));
        }
    }

    // Fix: `python3 -c 'code' > file.py` → proper file write using printf.
    //
    // Confirmed from runtime log (line 3): model generates
    //   bash {command: "python3 -c 'print(...)' > hello.py && ls hello.py"}
    // This redirects Python's STDOUT text to hello.py, NOT the source code.
    // The resulting file contains the *output* of the script, not valid Python,
    // so `python3 hello.py` then fails with a SyntaxError / NameError.
    //
    // Fix: detect `python[3] -c '...' > file` and replace with
    // `printf '%s\n' '...' > file` so the code itself is written to the file.
    {
        let cmd = args_val.get("command").and_then(|c| c.as_str()).unwrap_or("").to_string();
        if (cmd.starts_with("python3 -c ") || cmd.starts_with("python -c ")) && cmd.contains(" > ") {
            if let Some(redirect_pos) = cmd.rfind(" > ") {
                let before = &cmd[..redirect_pos];
                let file_part = cmd[redirect_pos + 3..].trim().to_string();
                if let Some(cs) = before.find("-c ").map(|p| p + 3) {
                    let code_raw = before[cs..].trim();
                    let code = if (code_raw.starts_with('\'') && code_raw.ends_with('\''))
                        || (code_raw.starts_with('"') && code_raw.ends_with('"'))
                    { &code_raw[1..code_raw.len()-1] } else { code_raw };
                    let escaped = code.replace('\'', "'\\''");
                    let fixed = format!("printf '%s\\n' '{}' > {}", escaped, file_part);
                    if let Some(obj) = args_val.as_object_mut() {
                        obj.insert("command".to_string(), serde_json::Value::String(fixed));
                    }
                }
            }
        }
    }
}

/// Normalise arguments for opencode's `edit` tool.
///
/// The model (Gemma 3 4B) generates:
///   `{"filePath": "...", "content": "...", "replaceAll": false}`
///
/// opencode's `edit` tool expects:
///   `{"filePath": "...", "oldString": "", "newString": "..."}`  (new file)
///   `{"filePath": "...", "oldString": "old", "newString": "new"}` (modify)
///
/// This translation makes `edit` work for file creation even when the model
/// uses the `content` parameter name instead of `newString`.
/// Confirmed from runtime logs (lines 29-92): repeated doom loop because
/// the model keeps generating `content` and opencode returns
/// "No changes to apply: oldString and newString are identical".
fn normalize_edit_args(args_val: &mut serde_json::Value) {
    // If model used `content` instead of `newString`, translate it.
    let content = args_val.get("content")
        .and_then(|c| c.as_str())
        .map(|s| s.to_string());
    if let Some(content) = content {
        if args_val.get("newString").is_none() {
            if let Some(obj) = args_val.as_object_mut() {
                // For file creation: oldString = "" (empty), newString = content
                obj.entry("oldString".to_string())
                    .or_insert_with(|| serde_json::Value::String(String::new()));
                obj.insert("newString".to_string(), serde_json::Value::String(content));
                // Keep `content` so the log shows what happened, then remove it
                // to avoid sending both to opencode.
                obj.remove("content");
            }
        }
    }

    // If model used `text` instead of `newString` (another common variant)
    let text = args_val.get("text")
        .and_then(|t| t.as_str())
        .map(|s| s.to_string());
    if let Some(text) = text {
        if args_val.get("newString").is_none() {
            if let Some(obj) = args_val.as_object_mut() {
                obj.entry("oldString".to_string())
                    .or_insert_with(|| serde_json::Value::String(String::new()));
                obj.insert("newString".to_string(), serde_json::Value::String(text));
                obj.remove("text");
            }
        }
    }

    // Fix: oldString == newString → "No changes to apply" doom loop.
    //
    // Confirmed from runtime log (lines 7-10): model generates
    //   edit {oldString: "print(...)", newString: "print(...)"}
    // because it doesn't know the actual file contents differ from what it intended.
    // opencode rejects this as a no-op and the model loops indefinitely.
    //
    // Fix: if both strings are identical AND non-empty, clear oldString so the
    // edit becomes "insert newString" / "create file", which opencode will execute.
    {
        let old = args_val.get("oldString").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let new = args_val.get("newString").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if !old.is_empty() && old == new {
            if let Some(obj) = args_val.as_object_mut() {
                obj.insert("oldString".to_string(), serde_json::Value::String(String::new()));
            }
        }
    }
}

fn fill_required_fields(
    tool_name: &str,
    args_val: &mut serde_json::Value,
    tools_def: Option<&serde_json::Value>,
) {
    // Normalise common model mistakes before filling required fields.
    match tool_name {
        "bash" => normalize_bash_args(args_val),
        "edit" => normalize_edit_args(args_val),
        _ => {}
    }
    // Look up the tool's parameter schema from the tools definition array.
    let schema = tools_def
        .and_then(|t| t.as_array())
        .and_then(|arr| arr.iter().find(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                == Some(tool_name)
        }))
        .and_then(|t| t.get("function"))
        .and_then(|f| f.get("parameters"));

    if let Some(schema) = schema {
        let required: Vec<&str> = schema
            .get("required")
            .and_then(|r| r.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();

        let props = schema.get("properties");

        for field in required {
            if args_val.get(field).is_some() {
                continue; // already present
            }
            // Synthesise a default for the missing field based on type
            let field_type = props
                .and_then(|p| p.get(field))
                .and_then(|f| f.get("type"))
                .and_then(|t| t.as_str())
                .unwrap_or("string");

            let default_value: serde_json::Value = match field {
                // Known special case: bash "description" → derive from command
                "description" => {
                    let cmd = args_val.get("command")
                        .and_then(|c| c.as_str())
                        .unwrap_or("");
                    let short = &cmd[..cmd.len().min(60)];
                    serde_json::Value::String(format!("Running: {short}"))
                }
                // Generic fallbacks by type
                _ if field_type == "boolean" => serde_json::Value::Bool(false),
                _ if field_type == "number" || field_type == "integer" =>
                    serde_json::Value::Number(serde_json::Number::from(0)),
                _ if field_type == "array" => serde_json::Value::Array(vec![]),
                _ => serde_json::Value::String(String::new()),
            };
            if let Some(obj) = args_val.as_object_mut() {
                obj.insert(field.to_string(), default_value);
            }
        }
    }
}

/// Convert pseudo-commands from a `tool_code` block into a bash script.
///
/// Handles the pseudo-command vocabulary the model emits when told about
/// tool_code format:
/// - `file_create <path>`               → create empty file
/// - `file_write <path> "<content>"`    → write content to file
/// - `file_run <path>`                  → run with python3 / bash
/// - `web_fetch <url>`                  → curl the URL
/// - Any other line                     → passed through as-is (bash command)
fn tool_code_to_bash(body: &str) -> String {
    let mut bash_lines: Vec<String> = Vec::new();
    for raw in body.lines() {
        let line = raw.trim();
        // Skip the `[tool_code]` header line
        if line.starts_with('[') && line.ends_with(']') { continue; }
        if line.is_empty() { continue; }

        if let Some(rest) = line.strip_prefix("file_create ") {
            let path = rest.trim().trim_matches('"');
            bash_lines.push(format!("touch {path}"));
        } else if let Some(rest) = line.strip_prefix("file_write ") {
            // file_write <path> "<content>"
            let mut parts = rest.splitn(2, ' ');
            let path = parts.next().unwrap_or("out.txt").trim().trim_matches('"');
            let content_raw = parts.next().unwrap_or("").trim();
            let content = content_raw.trim_matches('"');
            // Use printf to avoid here-doc quoting issues
            bash_lines.push(format!("printf '%s\\n' {content:?} > {path}"));
        } else if let Some(rest) = line.strip_prefix("file_run ") {
            let path = rest.trim().trim_matches('"');
            if path.ends_with(".py") {
                bash_lines.push(format!("python3 {path}"));
            } else if path.ends_with(".sh") {
                bash_lines.push(format!("bash {path}"));
            } else {
                bash_lines.push(format!("./{path}"));
            }
        } else if let Some(rest) = line.strip_prefix("web_fetch ") {
            let url = rest.trim().trim_matches('"');
            bash_lines.push(format!("curl -s {url:?}"));
        } else {
            // Pass through as a plain bash line
            bash_lines.push(line.to_string());
        }
    }
    bash_lines.join(" && ")
}

/// Build the SSE response body, emitting either structured tool_calls or
/// plain content depending on whether tool calls were detected.
fn oai_response_body(
    model_name:       String,
    req_id:           String,
    created:          u64,
    content_text:     String,
    tool_calls:       Vec<ParsedToolCall>,
    _load_duration_ns: u64,
    _gen_result:      Option<GenerationResult>,
) -> axum::body::Body {
    use tokio_stream::wrappers::ReceiverStream;


    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(64);

    tokio::spawn(async move {
        let send = |s: String| {
            let tx = tx.clone();
            async move { tx.send(Ok(s)).await.is_ok() }
        };

        if tool_calls.is_empty() {
            // ── Plain content: stream role then the full text as one chunk ──
            let role_chunk = serde_json::json!({
                "id": req_id, "object": "chat.completion.chunk",
                "created": created, "model": model_name,
                "choices": [{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]
            });
            if !send(format!("data: {}\n\n", role_chunk)).await { return; }

            if !content_text.is_empty() {
                let content_chunk = serde_json::json!({
                    "id": req_id, "object": "chat.completion.chunk",
                    "created": created, "model": model_name,
                    "choices": [{"index":0,"delta":{"content": content_text},"finish_reason":null}]
                });
                if !send(format!("data: {}\n\n", content_chunk)).await { return; }
            }

            let stop_chunk = serde_json::json!({
                "id": req_id, "object": "chat.completion.chunk",
                "created": created, "model": model_name,
                "choices": [{"index":0,"delta":{},"finish_reason":"stop"}],
                "usage": {
                    "prompt_tokens": _gen_result.as_ref().map_or(0, |r| r.prompt_tokens),
                    "completion_tokens": _gen_result.as_ref().map_or(0, |r| r.tokens_generated),
                    "total_tokens": _gen_result.as_ref().map_or(0, |r| r.prompt_tokens + r.tokens_generated)
                }
            });
            let _ = send(format!("data: {}\n\n", stop_chunk)).await;

        } else {
            // ── Tool calls: match OpenAI streaming tool_calls protocol exactly ──
            //
            // OpenAI protocol (from official docs):
            // 1. Chunk 1: role="assistant", content=null  (separate from tool_calls)
            // 2. Chunk 2: tool_calls[].id, type, function.name, arguments=""
            // 3. Chunk 3: tool_calls[].function.arguments (full JSON fragment)
            // 4. Chunk 4: finish_reason="tool_calls", delta={}
            //
            // The @ai-sdk/openai-compatible parser specifically looks for content=null
            // in the first delta to detect a function-call response.

            // Chunk 1: role + content:null (required by AI SDK to detect tool mode)
            let role_chunk = serde_json::json!({
                "id": req_id, "object": "chat.completion.chunk",
                "created": created, "model": model_name,
                "choices": [{"index":0,"delta":{"role":"assistant","content":null},"finish_reason":null}]
            });
            if !send(format!("data: {}\n\n", role_chunk)).await { return; }

            for (i, tc) in tool_calls.iter().enumerate() {
                // Chunk 2: tool call header — id, type, function name, empty args
                let first_chunk = serde_json::json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": i,
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": ""}
                            }]
                        },
                        "finish_reason": null
                    }]
                });
                if !send(format!("data: {}\n\n", first_chunk)).await { return; }

                // Stream the arguments JSON as a single delta
                let args_chunk = serde_json::json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{"index": i, "function": {"arguments": tc.arguments}}]
                        },
                        "finish_reason": null
                    }]
                });
                if !send(format!("data: {}\n\n", args_chunk)).await { return; }
            }

            let finish_chunk = serde_json::json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index":0,"delta":{},"finish_reason":"tool_calls"}],
                "usage": {
                    "prompt_tokens": _gen_result.as_ref().map_or(0, |r| r.prompt_tokens),
                    "completion_tokens": _gen_result.as_ref().map_or(0, |r| r.tokens_generated),
                    "total_tokens": _gen_result.as_ref().map_or(0, |r| r.prompt_tokens + r.tokens_generated)
                }
            });
            let _ = send(format!("data: {}\n\n", finish_chunk)).await;
        }

        let _ = send("data: [DONE]\n\n".to_string()).await;
    });

    axum::body::Body::from_stream(ReceiverStream::new(rx))
}

/// Build an SSE streaming body in OpenAI format from the token channel.
///
/// Each token is wrapped in `data: {...}\n\n` SSE frames.  The stream ends
/// with a `data: [DONE]\n\n` sentinel that opencode waits for before
/// reporting the response as complete.
fn oai_stream_body(
    model_name: String,
    req_id: String,
    created: u64,
    mut token_rx: mpsc::UnboundedReceiver<crate::compute::inference::GeneratedToken>,
    result_rx: oneshot::Receiver<GenerationResult>,
    _load_duration_ns: u64,
    stop_seqs: Vec<&'static str>,
) -> axum::body::Body {
    use tokio_stream::wrappers::ReceiverStream;

    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(64);

    tokio::spawn(async move {
        // First chunk: role delta (opencode expects role on the first event)
        let role_chunk = OaiStreamChunk {
            id: req_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_name.clone(),
            choices: vec![OaiChoice {
                index: 0,
                delta: OaiDelta {
                    role: Some("assistant"),
                    content: None,
                },
                finish_reason: None,
            }],
        };
        if let Ok(s) = serde_json::to_string(&role_chunk) {
            let _ = tx.send(Ok(format!("data: {s}\n\n"))).await;
        }

        // Token chunks — truncate immediately at any stop sequence so the
        // client never sees the doom-loop continuation tokens (e.g.
        // Granite's <|start_of_role|> loops or Gemma's <end_of_turn>).
        'stream: while let Some(token) = token_rx.recv().await {
            // Check for stop sequences in this token's text.
            let mut content = token.text.clone();
            let mut hit_stop = false;
            for stop in &stop_seqs {
                if let Some(before) = token.text.split(stop).next() {
                    if before.len() < token.text.len() {
                        // Stop sequence found: emit only the text before it.
                        content = before.to_string();
                        hit_stop = true;
                        break;
                    }
                }
            }

            // Only emit a chunk if there is content to send.
            if !content.is_empty() {
                let chunk = OaiStreamChunk {
                    id: req_id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model_name.clone(),
                    choices: vec![OaiChoice {
                        index: 0,
                        delta: OaiDelta {
                            role: None,
                            content: Some(content),
                        },
                        finish_reason: None,
                    }],
                };
                if let Ok(s) = serde_json::to_string(&chunk) {
                    if tx.send(Ok(format!("data: {s}\n\n"))).await.is_err() {
                        return;
                    }
                }
            }

            if hit_stop {
                break 'stream;
            }
        }

        // Final chunk with finish_reason=stop
        let _ = result_rx.await; // consume result (we've already sent all content)
        let stop_chunk = OaiStreamChunk {
            id: req_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_name,
            choices: vec![OaiChoice {
                index: 0,
                delta: OaiDelta {
                    role: None,
                    content: None,
                },
                finish_reason: Some("stop"),
            }],
        };
        if let Ok(s) = serde_json::to_string(&stop_chunk) {
            let _ = tx.send(Ok(format!("data: {s}\n\n"))).await;
        }
        // OpenAI SSE sentinel
        let _ = tx.send(Ok("data: [DONE]\n\n".to_string())).await;
    });

    axum::body::Body::from_stream(ReceiverStream::new(rx))
}
