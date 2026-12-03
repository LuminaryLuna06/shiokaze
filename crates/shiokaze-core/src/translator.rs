use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{bail, Result};
use serde_json::{json, Map, Value};

use crate::config::Settings;

const SYSTEM_PROMPT: &str = "You are an expert Japanese-to-English manga translator. \
You receive an ordered JSON object mapping bubble id strings to Japanese text from a single manga screen \
(already sorted in Japanese right-to-left reading order). \
Translate each item into natural, punchy, idiomatic manga English that fits comfortably inside its box. \
For sound effects (SFX), give a concise italicized-style cue like *bam* or *ding-dong*. \
Use surrounding items for pronoun/context continuity. \
Return ONLY a valid flat JSON object mapping each id string to its English translation: {\"0\": \"...\", \"1\": \"...\"} \
with every input id preserved.";

const MAX_HISTORY_ENTRIES: usize = 12;

pub fn format_history_prompt(history: &[(String, String)]) -> String {
    if history.is_empty() {
        return String::new();
    }
    let start = history.len().saturating_sub(MAX_HISTORY_ENTRIES);
    let mut lines = Vec::new();
    for (jp, en) in &history[start..] {
        let jp_clean: String = jp.split_whitespace().collect::<Vec<_>>().join(" ");
        let en_clean: String = en.split_whitespace().collect::<Vec<_>>().join(" ");
        if jp_clean.is_empty() {
            continue;
        }
        if en_clean.is_empty() {
            lines.push(format!("[{jp_clean}] -> (pending)"));
        } else {
            lines.push(format!("[{jp_clean}] -> [{en_clean}]"));
        }
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!(
            "<RECENT_DIALOGUE_HISTORY>\n{}\n</RECENT_DIALOGUE_HISTORY>",
            lines.join("\n")
        )
    }
}

pub fn build_system_prompt(context: &str, history: &[(String, String)]) -> String {
    let mut parts = vec![SYSTEM_PROMPT.to_string()];
    let cleaned = context.trim();
    if !cleaned.is_empty() {
        parts.push(format!(
            "User-provided series context & glossary (follow strictly for character names, genders, \
             pronouns, honorifics, relationships, and tone):\n{cleaned}"
        ));
    }
    let history_block = format_history_prompt(history);
    if !history_block.is_empty() {
        parts.push(format!(
            "Recent dialogue history (read-only reference ONLY for tone, pronouns, honorifics, \
             and speaker continuity; do NOT translate or include these lines in your output — \
             translate ONLY the numbered lines in the current request into {{\"0\": \"...\", \"1\": \"...\"}}):\n{history_block}"
        ));
    }
    parts.join("\n\n")
}

fn build_user_payload(jp_texts: &[String]) -> String {
    let mut map = Map::with_capacity(jp_texts.len());
    for (i, text) in jp_texts.iter().enumerate() {
        map.insert(i.to_string(), Value::String(text.clone()));
    }
    Value::Object(map).to_string()
}

pub struct IncrementalJsonMapParser {
    brace_depth: usize,
    bracket_depth: usize,
    in_string: bool,
    escape: bool,
    str_buf: String,
    pending_key: Option<String>,
    expect_colon: bool,
    expect_value: bool,
    done: bool,
    emitted_ids: HashSet<usize>,
}

impl IncrementalJsonMapParser {
    pub fn new() -> Self {
        Self {
            brace_depth: 0,
            bracket_depth: 0,
            in_string: false,
            escape: false,
            str_buf: String::new(),
            pending_key: None,
            expect_colon: false,
            expect_value: false,
            done: false,
            emitted_ids: HashSet::new(),
        }
    }

    pub fn feed(&mut self, chunk: &str) -> Vec<(usize, String)> {
        if chunk.is_empty() || self.done {
            return Vec::new();
        }
        let mut ready = Vec::new();
        for ch in chunk.chars() {
            if self.done {
                break;
            }
            if self.in_string {
                self.str_buf.push(ch);
                if self.escape {
                    self.escape = false;
                } else if ch == '\\' {
                    self.escape = true;
                } else if ch == '"' {
                    self.in_string = false;
                    let decoded = serde_json::from_str::<String>(&self.str_buf)
                        .unwrap_or_else(|_| {
                            self.str_buf[1..self.str_buf.len().saturating_sub(1)].to_string()
                        });
                    self.str_buf.clear();

                    if self.brace_depth == 1 && self.bracket_depth == 0 {
                        if self.expect_value {
                            if let Some(ref key) = self.pending_key {
                                if !key.is_empty() && key.chars().all(|c| c.is_ascii_digit()) {
                                    if let Ok(idx) = key.parse::<usize>() {
                                        if self.emitted_ids.insert(idx) {
                                            ready.push((idx, decoded.trim().to_string()));
                                        }
                                    }
                                }
                            }
                            self.pending_key = None;
                            self.expect_value = false;
                        } else {
                            self.pending_key = Some(decoded);
                            self.expect_colon = true;
                        }
                    }
                }
                continue;
            }

            match ch {
                '{' => {
                    if self.brace_depth == 1 && self.bracket_depth == 0 && self.expect_value {
                        self.pending_key = None;
                        self.expect_value = false;
                    }
                    self.brace_depth += 1;
                }
                '}' => {
                    if self.brace_depth > 0 {
                        self.brace_depth -= 1;
                        if self.brace_depth == 0 {
                            self.done = true;
                        }
                    }
                }
                _ if self.brace_depth == 0 => {
                    continue;
                }
                '[' => {
                    if self.brace_depth == 1 && self.bracket_depth == 0 && self.expect_value {
                        self.pending_key = None;
                        self.expect_value = false;
                    }
                    self.bracket_depth += 1;
                }
                ']' => {
                    if self.bracket_depth > 0 {
                        self.bracket_depth -= 1;
                    }
                }
                '"' => {
                    self.in_string = true;
                    self.escape = false;
                    self.str_buf.clear();
                    self.str_buf.push('"');
                }
                _ if self.brace_depth == 1 && self.bracket_depth == 0 => {
                    if ch == ':' && self.expect_colon {
                        self.expect_colon = false;
                        self.expect_value = true;
                    } else if ch == ',' {
                        self.pending_key = None;
                        self.expect_colon = false;
                        self.expect_value = false;
                    } else if !ch.is_whitespace() && self.expect_colon {
                        self.pending_key = None;
                        self.expect_colon = false;
                    }
                }
                _ => {}
            }
        }
        ready
    }
}

fn strip_markdown_fences(raw: &str) -> &str {
    let mut s = raw.trim();
    if let Some(rest) = s.strip_prefix("```") {
        let rest_trim = rest.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        s = rest_trim.trim_start_matches(['\r', '\n']);
    }
    if let Some(rest) = s.strip_suffix("```") {
        s = rest.trim_end();
    }
    s.trim()
}

fn is_compact_map(v: &Value) -> bool {
    v.as_object()
        .map(|obj| obj.keys().any(|k| !k.is_empty() && k.chars().all(|c| c.is_ascii_digit())))
        .unwrap_or(false)
}

pub fn parse_json_translations(raw_text: &str, count: usize) -> Result<Vec<String>> {
    let cleaned = strip_markdown_fences(raw_text);
    let mut fallback_data: Option<Value> = None;
    let mut selected_data: Option<Value> = None;

    let mut pos = 0usize;
    while pos < cleaned.len() {
        let tail = &cleaned[pos..];
        let rel = tail.find(['{', '[']);
        let Some(off) = rel else { break };
        let start = pos + off;
        let slice = &cleaned[start..];
        let mut de = serde_json::Deserializer::from_str(slice).into_iter::<Value>();
        match de.next() {
            Some(Ok(val)) => {
                let consumed = de.byte_offset().max(1);
                if is_compact_map(&val)
                    || val
                        .as_object()
                        .and_then(|o| o.get("translations"))
                        .map(|t| t.is_array())
                        .unwrap_or(false)
                {
                    selected_data = Some(val);
                    break;
                }
                if (val.is_array() || val.is_object()) && fallback_data.is_none() {
                    fallback_data = Some(val);
                }
                pos = start + consumed;
            }
            _ => {
                pos = start + 1;
            }
        }
    }

    let data = selected_data
        .or(fallback_data)
        .ok_or_else(|| anyhow::anyhow!("Model returned unexpected JSON structure."))?;

    let mut mapped: HashMap<usize, String> = HashMap::new();
    if let Some(obj) = data.as_object() {
        if !obj.contains_key("translations") {
            for (k, v) in obj {
                if !k.is_empty() && k.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(idx) = k.parse::<usize>() {
                        let s = value_to_trimmed_string(v);
                        mapped.insert(idx, s);
                    }
                }
            }
            if !mapped.is_empty() {
                return Ok((0..count)
                    .map(|i| mapped.remove(&i).unwrap_or_default())
                    .collect());
            }
        }
    }

    let items = if let Some(arr) = data
        .as_object()
        .and_then(|o| o.get("translations"))
        .and_then(|t| t.as_array())
    {
        arr
    } else if let Some(arr) = data.as_array() {
        arr
    } else {
        bail!("Model returned unexpected JSON structure.");
    };

    for (pos_idx, entry) in items.iter().enumerate() {
        if let Some(obj) = entry.as_object() {
            let idx = obj
                .get("id")
                .and_then(|v| v.as_u64().map(|n| n as usize).or_else(|| v.as_str()?.parse().ok()))
                .unwrap_or(pos_idx);
            let en = obj.get("en").map(value_to_trimmed_string).unwrap_or_default();
            mapped.insert(idx, en);
        } else if let Some(s) = entry.as_str() {
            mapped.insert(pos_idx, s.trim().to_string());
        }
    }

    Ok((0..count)
        .map(|i| mapped.remove(&i).unwrap_or_default())
        .collect())
}

fn value_to_trimmed_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.trim().to_string(),
        Value::Null => String::new(),
        other => other.to_string().trim().to_string(),
    }
}

pub fn normalize_effort(effort: &str) -> &'static str {
    match effort.trim().to_ascii_lowercase().as_str() {
        "low" => "low",
        "high" => "high",
        "xhigh" => "xhigh",
        "max" => "max",
        _ => "medium",
    }
}

pub fn supports_temperature(provider: &str, model: &str) -> bool {
    let m = model.trim().to_ascii_lowercase();
    !(provider == "gemini" && m.contains("hydrogen"))
}

pub fn claude_thinking_payload(model: &str, effort: &str) -> (Value, Value, u32) {
    let m = model.trim().to_ascii_lowercase();
    let mut norm = normalize_effort(effort);
    let supports_max = m.contains("opus")
        || m.contains("opus-5")
        || m.contains("sonnet-5")
        || m.contains("claude-5");
    if norm == "max" && !supports_max {
        norm = "high";
    } else if norm == "xhigh" && m.contains("haiku") {
        norm = "high";
    }
    (
        json!({ "type": "adaptive" }),
        json!({ "effort": norm }),
        4096,
    )
}

pub fn gemini_thinking_config(
    model: &str,
    thinking_enabled: bool,
    effort: &str,
) -> (Option<Value>, u32) {
    let m = model.trim().to_ascii_lowercase();
    let norm = normalize_effort(effort);

    if m.contains("1.5") || m.contains("2.0") {
        return (None, 2048);
    }

    if m.contains("2.5") {
        if thinking_enabled {
            let budget = match norm {
                "low" => 1024,
                "medium" => 4096,
                "high" => 8192,
                "xhigh" => 12288,
                "max" => 16384,
                _ => 4096,
            };
            return (
                Some(json!({ "thinkingBudget": budget })),
                4096u32.max(budget + 2048),
            );
        }
        if m.contains("flash") {
            return (Some(json!({ "thinkingBudget": 0 })), 2048);
        }
        return (None, 2048);
    }

    if m.contains("gemini-4") {
        if thinking_enabled {
            let level = if norm == "max" {
                if m.contains("carbon") {
                    "high"
                } else {
                    "xhigh"
                }
            } else if norm == "xhigh" && m.contains("carbon") {
                "high"
            } else {
                norm
            };
            return (Some(json!({ "thinkingLevel": level })), 4096);
        }
        return (Some(json!({ "thinkingLevel": "low" })), 2048);
    }

    if thinking_enabled {
        let level = if norm == "xhigh" || norm == "max" {
            "high"
        } else {
            norm
        };
        return (Some(json!({ "thinkingLevel": level })), 4096);
    }

    if m.contains("flash") {
        return (Some(json!({ "thinkingLevel": "minimal" })), 2048);
    }
    (None, 2048)
}

pub fn normalize_llamacpp_base_url(base_url: &str) -> String {
    let mut cleaned = base_url.trim().trim_end_matches('/').to_string();
    for suffix in ["/v1/chat/completions", "/v1/models", "/v1"] {
        if let Some(stripped) = cleaned.strip_suffix(suffix) {
            cleaned = stripped.to_string();
            break;
        }
    }
    cleaned.trim_end_matches('/').to_string()
}

pub fn fetch_llamacpp_models(base_url: &str, api_key: &str) -> Vec<String> {
    let root = normalize_llamacpp_base_url(base_url);
    if root.is_empty() {
        return Vec::new();
    }
    let client = match reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
    {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };
    let mut req = client.get(format!("{root}/v1/models"));
    if !api_key.trim().is_empty() {
        req = req.header("authorization", format!("Bearer {}", api_key.trim()));
    }
    let resp = match req.send() {
        Ok(r) if r.status().as_u16() < 400 => r,
        _ => return Vec::new(),
    };
    let data: Value = match resp.json() {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };

    let mut models = Vec::new();
    if let Some(arr) = data.get("data").and_then(|v| v.as_array()) {
        for entry in arr {
            if let Some(mid) = entry.get("id").and_then(|v| v.as_str()).map(str::trim) {
                if !mid.is_empty() && !models.iter().any(|m| m == mid) {
                    models.push(mid.to_string());
                }
            }
        }
    }
    if models.is_empty() {
        if let Some(arr) = data.get("models").and_then(|v| v.as_array()) {
            for entry in arr {
                let mid = entry
                    .get("model")
                    .or_else(|| entry.get("name"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .unwrap_or("");
                if !mid.is_empty() && !models.iter().any(|m| m == mid) {
                    models.push(mid.to_string());
                }
            }
        }
    }
    models
}

#[derive(Hash, Eq, PartialEq, Clone)]
struct TranslationCacheKey {
    provider: String,
    endpoint_scope: String,
    model: String,
    context: String,
    history: Vec<(String, String)>,
    thinking_enabled: bool,
    thinking_effort: String,
    effective_temp_bps: Option<i64>,
    jp_texts: Vec<String>,
}

pub struct TranslationCache {
    max_entries: usize,
    entries: Mutex<(
        VecDeque<TranslationCacheKey>,
        HashMap<TranslationCacheKey, Vec<String>>,
    )>,
}

impl TranslationCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: Mutex::new((VecDeque::new(), HashMap::new())),
        }
    }

    fn get(&self, key: &TranslationCacheKey) -> Option<Vec<String>> {
        let mut guard = self.entries.lock().expect("translation cache mutex");
        let val = guard.1.get(key).cloned()?;
        if let Some(pos) = guard.0.iter().position(|k| k == key) {
            let k = guard.0.remove(pos).expect("valid pos");
            guard.0.push_back(k);
        }
        Some(val)
    }

    fn put(&self, key: TranslationCacheKey, value: Vec<String>) {
        let mut guard = self.entries.lock().expect("translation cache mutex");
        if guard.1.contains_key(&key) {
            if let Some(pos) = guard.0.iter().position(|k| k == &key) {
                guard.0.remove(pos);
            }
        }
        guard.0.push_back(key.clone());
        guard.1.insert(key, value);
        while guard.0.len() > self.max_entries {
            if let Some(oldest) = guard.0.pop_front() {
                guard.1.remove(&oldest);
            }
        }
    }

    pub fn clear(&self) {
        let mut guard = self.entries.lock().expect("translation cache mutex");
        guard.0.clear();
        guard.1.clear();
    }
}

pub struct Translator {
    client: reqwest::blocking::Client,
    cache: TranslationCache,
}

impl Translator {
    pub fn new() -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(60))
            .pool_max_idle_per_host(4)
            .build()?;
        Ok(Self {
            client,
            cache: TranslationCache::new(256),
        })
    }

    pub fn clear_cache(&self) {
        self.cache.clear();
    }

    pub fn translate_bubbles(
        &self,
        jp_texts: &[String],
        settings: &Settings,
        history: &[(String, String)],
        on_bubble: &mut dyn FnMut(usize, &str),
        should_cancel: &dyn Fn() -> bool,
    ) -> Result<(Vec<String>, bool)> {
        if jp_texts.is_empty() {
            return Ok((Vec::new(), false));
        }

        let provider = settings.provider.as_str();
        let model = match provider {
            "claude" => settings.claude_model.trim(),
            "gemini" => settings.gemini_model.trim(),
            _ => settings.llamacpp_model.trim(),
        };
        let context = settings.translation_context.trim();
        let thinking_enabled = settings.thinking_enabled;
        let thinking_effort = if thinking_enabled {
            normalize_effort(&settings.thinking_effort)
        } else {
            "off"
        };
        let effective_temp = if settings.temperature_enabled
            && !thinking_enabled
            && supports_temperature(provider, model)
        {
            Some((settings.temperature * 100.0).round() / 100.0)
        } else {
            None
        };

        let endpoint_scope = if provider == "llamacpp" {
            normalize_llamacpp_base_url(&settings.llamacpp_base_url)
        } else {
            String::new()
        };

        let cache_key = TranslationCacheKey {
            provider: provider.to_string(),
            endpoint_scope,
            model: model.to_string(),
            context: context.to_string(),
            history: history.to_vec(),
            thinking_enabled,
            thinking_effort: thinking_effort.to_string(),
            effective_temp_bps: effective_temp.map(|t| (t * 100.0).round() as i64),
            jp_texts: jp_texts.to_vec(),
        };

        if let Some(cached) = self.cache.get(&cache_key) {
            for (idx, en_text) in cached.iter().enumerate() {
                if should_cancel() {
                    return Ok((cached, true));
                }
                on_bubble(idx, en_text);
            }
            return Ok((cached, false));
        }

        let system_prompt = build_system_prompt(context, history);
        let (result, cancelled) = match provider {
            "claude" => self.translate_claude(
                jp_texts,
                &settings.anthropic_api_key,
                model,
                &system_prompt,
                thinking_enabled,
                thinking_effort,
                effective_temp,
                on_bubble,
                should_cancel,
            )?,
            "gemini" => self.translate_gemini(
                jp_texts,
                &settings.gemini_api_key,
                model,
                &system_prompt,
                thinking_enabled,
                thinking_effort,
                effective_temp,
                on_bubble,
                should_cancel,
            )?,
            "llamacpp" => self.translate_llamacpp(
                jp_texts,
                &settings.llamacpp_base_url,
                &settings.llamacpp_api_key,
                model,
                &system_prompt,
                thinking_enabled,
                effective_temp,
                on_bubble,
                should_cancel,
            )?,
            other => bail!("Unsupported provider: {other}"),
        };

        if !cancelled {
            self.cache.put(cache_key, result.clone());
        }
        Ok((result, cancelled))
    }

    #[allow(clippy::too_many_arguments)]
    fn translate_claude(
        &self,
        jp_texts: &[String],
        api_key: &str,
        model: &str,
        system_prompt: &str,
        thinking_enabled: bool,
        thinking_effort: &str,
        temperature: Option<f64>,
        on_bubble: &mut dyn FnMut(usize, &str),
        should_cancel: &dyn Fn() -> bool,
    ) -> Result<(Vec<String>, bool)> {
        let key = api_key.trim();
        if key.is_empty() {
            bail!("Anthropic API key is missing. Add it in Shiokaze settings.");
        }

        let mut body = json!({
            "model": model.trim(),
            "max_tokens": 2048,
            "system": system_prompt,
            "messages": [{
                "role": "user",
                "content": build_user_payload(jp_texts),
            }],
        });

        if thinking_enabled {
            let (t_cfg, out_cfg, max_tok) = claude_thinking_payload(model, thinking_effort);
            body["thinking"] = t_cfg;
            body["output_config"] = out_cfg;
            body["max_tokens"] = json!(max_tok);
        } else if let Some(t) = temperature {
            body["temperature"] = json!((t.clamp(0.0, 1.0) * 100.0).round() / 100.0);
        }

        let headers = [
            ("x-api-key", key.to_string()),
            ("anthropic-version", "2023-06-01".to_string()),
            ("content-type", "application/json".to_string()),
        ];
        let url = "https://api.anthropic.com/v1/messages";

        let post_fallback = || -> Result<Vec<String>> {
            let data = self.post_json(url, &body, &headers, "Claude")?;
            let raw_text = data
                .get("content")
                .and_then(|c| c.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter(|b| b.get("type").and_then(|t| t.as_str()) == Some("text"))
                        .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_default();
            parse_json_translations(&raw_text, jp_texts.len())
        };

        let mut stream_body = body.clone();
        stream_body["stream"] = json!(true);
        self.stream_json_translation(
            url,
            &stream_body,
            &headers,
            extract_claude_sse_delta,
            jp_texts.len(),
            on_bubble,
            should_cancel,
            "Claude",
            post_fallback,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn translate_gemini(
        &self,
        jp_texts: &[String],
        api_key: &str,
        model: &str,
        system_prompt: &str,
        thinking_enabled: bool,
        thinking_effort: &str,
        temperature: Option<f64>,
        on_bubble: &mut dyn FnMut(usize, &str),
        should_cancel: &dyn Fn() -> bool,
    ) -> Result<(Vec<String>, bool)> {
        let key = api_key.trim();
        if key.is_empty() {
            bail!("Gemini API key is missing. Add it in Shiokaze settings.");
        }

        let model_id = model.trim();
        let (thinking_cfg, max_out) =
            gemini_thinking_config(model_id, thinking_enabled, thinking_effort);
        let mut gen_cfg = json!({
            "responseMimeType": "application/json",
            "maxOutputTokens": max_out,
        });
        if let Some(cfg) = thinking_cfg {
            gen_cfg["thinkingConfig"] = cfg;
        }
        if !thinking_enabled {
            if let Some(t) = temperature {
                if supports_temperature("gemini", model_id) {
                    gen_cfg["temperature"] = json!((t.clamp(0.0, 2.0) * 100.0).round() / 100.0);
                }
            }
        }

        let body = json!({
            "systemInstruction": { "parts": [{ "text": system_prompt }] },
            "contents": [{
                "role": "user",
                "parts": [{ "text": build_user_payload(jp_texts) }],
            }],
            "generationConfig": gen_cfg,
        });
        let headers = [
            ("x-goog-api-key", key.to_string()),
            ("content-type", "application/json".to_string()),
        ];

        let non_stream_url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        );
        let stream_url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{model_id}:streamGenerateContent?alt=sse"
        );

        let post_fallback = || -> Result<Vec<String>> {
            let data = self.post_json(&non_stream_url, &body, &headers, "Gemini")?;
            let raw_text = extract_gemini_sse_delta(&data);
            parse_json_translations(&raw_text, jp_texts.len())
        };

        self.stream_json_translation(
            &stream_url,
            &body,
            &headers,
            extract_gemini_sse_delta,
            jp_texts.len(),
            on_bubble,
            should_cancel,
            "Gemini",
            post_fallback,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn translate_llamacpp(
        &self,
        jp_texts: &[String],
        base_url: &str,
        api_key: &str,
        model: &str,
        system_prompt: &str,
        thinking_enabled: bool,
        temperature: Option<f64>,
        on_bubble: &mut dyn FnMut(usize, &str),
        should_cancel: &dyn Fn() -> bool,
    ) -> Result<(Vec<String>, bool)> {
        let root = normalize_llamacpp_base_url(base_url);
        if root.is_empty() {
            bail!("llama.cpp server URL is missing. Add it in Shiokaze settings.");
        }
        let mut model_id = model.trim().to_string();
        if model_id.is_empty() || model_id.eq_ignore_ascii_case("auto") {
            let discovered = fetch_llamacpp_models(&root, api_key);
            model_id = discovered
                .into_iter()
                .next()
                .unwrap_or_else(|| "default".to_string());
        }

        let mut body = json!({
            "model": model_id,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": build_user_payload(jp_texts) }
            ],
            "max_tokens": if thinking_enabled { 4096 } else { 2048 },
            "response_format": { "type": "json_object" },
            "chat_template_kwargs": { "enable_thinking": thinking_enabled },
        });
        if !thinking_enabled {
            if let Some(t) = temperature {
                body["temperature"] = json!((t.clamp(0.0, 2.0) * 100.0).round() / 100.0);
            }
        }

        let mut headers = vec![("content-type", "application/json".to_string())];
        if !api_key.trim().is_empty() {
            headers.push(("authorization", format!("Bearer {}", api_key.trim())));
        }
        let url = format!("{root}/v1/chat/completions");

        let post_fallback = || -> Result<Vec<String>> {
            let data = self.post_json(&url, &body, &headers, "llama.cpp")?;
            let raw_text = data
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|arr| arr.first())
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("content"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            parse_json_translations(raw_text, jp_texts.len())
        };

        let mut stream_body = body.clone();
        stream_body["stream"] = json!(true);
        self.stream_json_translation(
            &url,
            &stream_body,
            &headers,
            extract_llamacpp_sse_delta,
            jp_texts.len(),
            on_bubble,
            should_cancel,
            "llama.cpp",
            post_fallback,
        )
    }

    fn post_json(
        &self,
        url: &str,
        body: &Value,
        headers: &[(&str, String)],
        provider_label: &str,
    ) -> Result<Value> {
        let mut req = self.client.post(url).json(body);
        for (k, v) in headers {
            req = req.header(*k, v);
        }
        let resp = req.send()?;
        let status = resp.status();
        let text = resp.text()?;
        if status.as_u16() >= 400 {
            let snippet: String = text.chars().take(300).collect();
            bail!("{provider_label} API {}: {snippet}", status.as_u16());
        }
        let parsed: Value = serde_json::from_str(&text)?;
        Ok(parsed)
    }

    #[allow(clippy::too_many_arguments)]
    fn stream_json_translation<F, FB>(
        &self,
        url: &str,
        body: &Value,
        headers: &[(&str, String)],
        extract_delta: F,
        count: usize,
        on_bubble: &mut dyn FnMut(usize, &str),
        should_cancel: &dyn Fn() -> bool,
        provider_label: &str,
        fallback_fn: FB,
    ) -> Result<(Vec<String>, bool)>
    where
        F: Fn(&Value) -> String,
        FB: FnOnce() -> Result<Vec<String>>,
    {
        let mut parser = IncrementalJsonMapParser::new();
        let mut raw_chunks = String::new();
        let mut streamed: HashMap<usize, String> = HashMap::new();
        let mut cancelled = false;

        let mut req = self.client.post(url).json(body);
        for (k, v) in headers {
            req = req.header(*k, v);
        }

        let stream_res: Result<()> = (|| {
            let resp = req.send()?;
            let status = resp.status();
            if status.as_u16() >= 400 {
                let text = resp.text().unwrap_or_default();
                let snippet: String = text.chars().take(300).collect();
                bail!("{provider_label} API {}: {snippet}", status.as_u16());
            }
            let reader = BufReader::new(resp);
            for line_res in reader.lines() {
                if should_cancel() {
                    cancelled = true;
                    break;
                }
                let line = line_res?;
                let trimmed = line.trim();
                let Some(payload) = trimmed.strip_prefix("data:") else {
                    continue;
                };
                let payload = payload.trim();
                if payload.is_empty() || payload == "[DONE]" {
                    continue;
                }
                let Ok(event) = serde_json::from_str::<Value>(payload) else {
                    continue;
                };
                let delta = extract_delta(&event);
                if delta.is_empty() {
                    continue;
                }
                raw_chunks.push_str(&delta);
                for (idx, en_text) in parser.feed(&delta) {
                    if idx < count {
                        on_bubble(idx, &en_text);
                        streamed.insert(idx, en_text);
                    }
                }
            }
            Ok(())
        })();

        if cancelled || should_cancel() {
            let out = (0..count)
                .map(|i| streamed.get(&i).cloned().unwrap_or_default())
                .collect();
            return Ok((out, true));
        }

        if let Err(err) = stream_res {
            let msg = err.to_string();
            // Do not mask HTTP 4xx/5xx API authentication or quota errors behind fallback retry unless transport error
            if msg.contains(" API ") {
                return Err(err);
            }
            let fallback = fallback_fn()?;
            return Ok((emit_missing_and_merge(&streamed, &fallback, count, on_bubble), false));
        }

        if streamed.len() == count {
            let out = (0..count)
                .map(|i| streamed.get(&i).cloned().unwrap_or_default())
                .collect();
            return Ok((out, false));
        }

        match parse_json_translations(&raw_chunks, count) {
            Ok(parsed) => Ok((emit_missing_and_merge(&streamed, &parsed, count, on_bubble), false)),
            Err(_) => {
                let fallback = fallback_fn()?;
                Ok((emit_missing_and_merge(&streamed, &fallback, count, on_bubble), false))
            }
        }
    }
}

fn emit_missing_and_merge(
    streamed: &HashMap<usize, String>,
    completed: &[String],
    count: usize,
    on_bubble: &mut dyn FnMut(usize, &str),
) -> Vec<String> {
    for idx in 0..count {
        let text = completed.get(idx).map(String::as_str).unwrap_or("");
        if !streamed.contains_key(&idx) && !text.is_empty() {
            on_bubble(idx, text);
        }
    }
    (0..count)
        .map(|i| {
            streamed
                .get(&i)
                .cloned()
                .unwrap_or_else(|| completed.get(i).cloned().unwrap_or_default())
        })
        .collect()
}

fn extract_claude_sse_delta(event: &Value) -> String {
    if event.get("type").and_then(|v| v.as_str()) != Some("content_block_delta") {
        return String::new();
    }
    let Some(delta) = event.get("delta") else {
        return String::new();
    };
    if delta.get("type").and_then(|v| v.as_str()) == Some("text_delta") {
        delta
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    } else {
        String::new()
    }
}

fn extract_gemini_sse_delta(event: &Value) -> String {
    let Some(parts) = event
        .get("candidates")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
    else {
        return String::new();
    };
    let mut out = String::new();
    for part in parts {
        let is_thought = part.get("thought").and_then(|v| v.as_bool()).unwrap_or(false);
        if !is_thought {
            if let Some(txt) = part.get("text").and_then(|v| v.as_str()) {
                out.push_str(txt);
            }
        }
    }
    out
}

fn extract_llamacpp_sse_delta(event: &Value) -> String {
    event
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("delta"))
        .and_then(|d| d.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_incremental_json_map_parser_across_splits() {
        let mut parser = IncrementalJsonMapParser::new();
        let chunks = [
            "```json\n{\"0\": \"He",
            "llo \\\"world\\\"!\", \"1\": ",
            "\"*bam*\", \"meta\": {\"x\": 1}, \"2\": \"Go\\u3000now\"}",
            "\n```",
        ];
        let mut out = Vec::new();
        for c in chunks {
            out.extend(parser.feed(c));
        }
        assert_eq!(
            out,
            vec![
                (0, "Hello \"world\"!".to_string()),
                (1, "*bam*".to_string()),
                (2, "Go\u{3000}now".to_string()),
            ]
        );
    }

    #[test]
    fn test_parse_json_translations_variants() {
        let flat = "Here is output:\n```json\n{\"0\": \"Hey\", \"1\": \"Wait\"}\n```\nDone!";
        assert_eq!(
            parse_json_translations(flat, 2).unwrap(),
            vec!["Hey".to_string(), "Wait".to_string()]
        );

        let wrapped = r#"{"translations": [{"id": 1, "en": "Two"}, {"id": 0, "en": "One"}]}"#;
        assert_eq!(
            parse_json_translations(wrapped, 2).unwrap(),
            vec!["One".to_string(), "Two".to_string()]
        );

        let arr = r#"["First", "Second"]"#;
        assert_eq!(
            parse_json_translations(arr, 2).unwrap(),
            vec!["First".to_string(), "Second".to_string()]
        );
    }

    #[test]
    fn test_gemini_and_claude_thinking_configs() {
        assert_eq!(gemini_thinking_config("gemini-2.0-flash", true, "high"), (None, 2048));
        assert_eq!(
            gemini_thinking_config("gemini-2.5-flash", false, "low"),
            (Some(json!({"thinkingBudget": 0})), 2048)
        );
        assert_eq!(
            gemini_thinking_config("gemini-2.5-pro", true, "xhigh"),
            (Some(json!({"thinkingBudget": 12288})), 14336)
        );
        assert_eq!(
            gemini_thinking_config("gemini-4-carbon", true, "max"),
            (Some(json!({"thinkingLevel": "high"})), 4096)
        );
        assert_eq!(
            gemini_thinking_config("gemini-3-flash-preview", false, "low"),
            (Some(json!({"thinkingLevel": "minimal"})), 2048)
        );

        let (_t, out_sonnet, _) = claude_thinking_payload("claude-sonnet-4-6", "max");
        assert_eq!(out_sonnet, json!({"effort": "high"}));
        let (_t, out_opus, _) = claude_thinking_payload("claude-opus-4-6", "max");
        assert_eq!(out_opus, json!({"effort": "max"}));
        assert!(!supports_temperature("gemini", "gemini-4-hydrogen"));
        assert!(supports_temperature("claude", "claude-sonnet-4-6"));
    }

    #[test]
    fn test_llamacpp_url_and_history_prompt() {
        assert_eq!(
            normalize_llamacpp_base_url("https://conv.shore-keeper.com/v1/chat/completions/"),
            "https://conv.shore-keeper.com"
        );
        assert_eq!(
            normalize_llamacpp_base_url("http://127.0.0.1:8080/v1"),
            "http://127.0.0.1:8080"
        );
        let hist: Vec<(String, String)> = (0..15)
            .map(|i| (format!("jp{i}"), format!("en{i}")))
            .collect();
        let block = format_history_prompt(&hist);
        assert!(block.contains("[jp3] -> [en3]"));
        assert!(block.contains("[jp14] -> [en14]"));
        assert!(!block.contains("[jp2] -> [en2]"));
    }
}
