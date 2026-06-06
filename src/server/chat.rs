use crate::server::ollama_types::ChatMessage;

/// Format chat messages into a model-appropriate prompt string.
///
/// Each model family uses a different chat template.  Using the wrong
/// template causes two classes of failure:
///
/// 1. **Doom loop**: special tokens from Template A are not in Model B's
///    vocabulary, so the model never generates its actual EOG token and
///    keeps generating freeform continuation tokens.
///
/// 2. **No tool calls**: the model never sees the tool-call format it was
///    trained on, so it falls back to prose instead of structured JSON.
///
/// # Templates by architecture
///
/// | `general.architecture` in GGUF | Template |
/// |---|---|
/// | `gemma3` | `<start_of_turn>user/model<end_of_turn>` |
/// | `gemma4` | `<\|turn>user/model<turn\|>` (different special tokens!) |
/// | `granitemoe`, `granite` | `<\|start_of_role\|>user<\|end_of_role\|>` |
/// | everything else | ChatML `<\|im_start\|>/<\|im_end\|>` |
pub fn format_chat_prompt(messages: &[ChatMessage], architecture: &str) -> String {
    match architecture {
        "gemma4" => format_gemma4_prompt(messages),
        arch if arch.starts_with("gemma") => format_gemma3_prompt(messages),
        arch if arch.starts_with("granite") => format_granite_prompt(messages),
        _ => format_chatml_prompt(messages),
    }
}

/// Gemma 3 instruction template.
///
/// EOG tokens: `<eos>` (1), `<end_of_turn>` (106), `</s>` (212).
/// llama.cpp prepends `<bos>` automatically.
///
/// `tool` / `function` roles are remapped to `user` with a prefix so the
/// model understands the bash result and can compose a summary.
fn format_gemma3_prompt(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let (turn_role, content) = match msg.role.as_str() {
            "assistant" => ("model", msg.content.clone()),
            "tool" | "function" => {
                // Label the tool result as SUCCESS or ERROR so the model knows
                // whether to stop (success → write summary, no more tools) or
                // try a different approach (error).
                let c = msg.content.to_lowercase();
                let is_error = c.contains("error")
                    || c.contains("failed")
                    || c.contains("not found")
                    || c.contains("permission denied")
                    || c.contains("syntax error")
                    || c.contains("command not found")
                    || c.contains("no such file")
                    || c.contains("traceback");
                let label = if is_error {
                    "[Tool result - ERROR: try a different approach]"
                } else {
                    "[Tool result - SUCCESS: write a plain text summary now, do NOT call any tool again]"
                };
                ("user", format!("{label}\n{}", msg.content))
            }
            other => (other, msg.content.clone()),
        };
        prompt.push_str(&format!(
            "<start_of_turn>{}\n{}<end_of_turn>\n",
            turn_role, content
        ));
    }
    prompt.push_str("<start_of_turn>model\n");
    prompt
}

/// Gemma 4 instruction template.
///
/// Gemma 4 uses **different** special tokens from Gemma 3:
/// - Start of turn: `<|turn>` (token 105) — NOT `<start_of_turn>`
/// - End of turn:   `<turn|>` (token 106, EOG) — NOT `<end_of_turn>`
/// - Native tool call: `<|tool_call>` / `<tool_call|>` (tokens 48/49)
/// - Tool result EOG: `<|tool_response>` (token 50, also marked EOG)
///
/// Using Gemma 3's `<start_of_turn>` with Gemma 4 causes the text to be
/// tokenised as plain characters rather than the special token, producing
/// garbage output (observed: Japanese characters in test runs).
///
/// For tool results, we wrap in `<|tool_response>` / `<tool_response|>` so
/// the model understands it is receiving the result of a tool call.
fn format_gemma4_prompt(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        match msg.role.as_str() {
            "assistant" => {
                prompt.push_str(&format!("<|turn>model\n{}<turn|>\n", msg.content));
            }
            "tool" | "function" => {
                // Wrap tool result in Gemma 4's native tool_response tokens.
                prompt.push_str(&format!(
                    "<|tool_response>\n{}\n<tool_response|>\n",
                    msg.content
                ));
            }
            other => {
                prompt.push_str(&format!(
                    "<|turn>{}\n{}<turn|>\n",
                    other, msg.content
                ));
            }
        }
    }
    prompt.push_str("<|turn>model\n");
    prompt
}

/// Granite 3.x MoE instruction template.
///
/// Granite uses `<|start_of_role|>role<|end_of_role|>` delimiters and
/// `<|end_of_text|>` (token 0) as its EOS / EOG.  The ChatML tokens
/// `<|im_start|>`/`<|im_end|>` are absent from Granite's vocabulary —
/// using ChatML causes the model to hallucinate arbitrary continuations
/// (`<|skill_N|>` loops) because it never generates its real EOG.
fn format_granite_prompt(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str(&format!(
            "<|start_of_role|>{}<|end_of_role|>\n{}<|end_of_text|>\n",
            msg.role, msg.content
        ));
    }
    prompt.push_str("<|start_of_role|>assistant<|end_of_role|>\n");
    prompt
}

/// ChatML template (default).
///
/// Used for models like Mistral/Mixtral, LLaMA 3 Instruct, OLMoE, and any
/// model not explicitly handled above.  EOG token is typically `<|im_end|>`.
fn format_chatml_prompt(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            msg.role, msg.content
        ));
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

/// Stop-sequence strings that signal end-of-response for each template
/// family.  Used by the SSE streaming layer as a belt-and-suspenders check:
/// if llama.cpp doesn't catch the EOG token (e.g. the GGUF does not mark
/// it as EOG), the streaming body truncates the response at this boundary.
pub fn stop_sequences(architecture: &str) -> &'static [&'static str] {
    match architecture {
        // Gemma 4: end-of-turn is <turn|> (token 106)
        // <|tool_response> (50) is also EOG — model uses it after tool calls
        // Thinking blocks (<|channel>thought...<channel|>) are stripped by stop at <turn|>
        "gemma4" => &["<turn|>", "<|tool_response>", "<eos>"],
        // Gemma 3 and other Gemma variants
        arch if arch.starts_with("gemma") => &["<end_of_turn>", "<eos>", "</s>"],
        arch if arch.starts_with("granite") => &["<|end_of_text|>", "<|start_of_role|>"],
        _ => &["<|im_end|>", "<|im_start|>"],
    }
}
