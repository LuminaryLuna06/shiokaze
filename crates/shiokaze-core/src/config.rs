use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

pub const DEFAULT_LLAMACPP_BASE_URL: &str = "https://conv.shore-keeper.com";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Settings {
    pub provider: String,
    pub anthropic_api_key: String,
    pub gemini_api_key: String,
    pub llamacpp_api_key: String,
    pub llamacpp_base_url: String,
    pub claude_model: String,
    pub gemini_model: String,
    pub llamacpp_model: String,
    pub thinking_enabled: bool,
    pub thinking_effort: String,
    pub temperature_enabled: bool,
    pub temperature: f64,
    pub live_interval_ms: u32,
    pub bubble_confidence: f32,
    pub hide_from_capture: bool,
    pub always_on_top: bool,
    pub hide_bubble_on_hover: bool,
    pub split_two_page_spread: bool,
    pub translation_context: String,
    pub region: Option<[i32; 4]>,
    pub font_family: String,
    pub min_font_size: i32,
    pub max_font_size: i32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            provider: "claude".to_string(),
            anthropic_api_key: String::new(),
            gemini_api_key: String::new(),
            llamacpp_api_key: String::new(),
            llamacpp_base_url: DEFAULT_LLAMACPP_BASE_URL.to_string(),
            claude_model: "claude-sonnet-4-6".to_string(),
            gemini_model: "gemini-2.5-flash".to_string(),
            llamacpp_model: String::new(),
            thinking_enabled: false,
            thinking_effort: "medium".to_string(),
            temperature_enabled: false,
            temperature: 0.2,
            live_interval_ms: 750,
            bubble_confidence: 0.30,
            hide_from_capture: true,
            always_on_top: true,
            hide_bubble_on_hover: true,
            split_two_page_spread: true,
            translation_context: String::new(),
            region: None,
            font_family: "Roboto".to_string(),
            min_font_size: 6,
            max_font_size: 28,
        }
    }
}

pub fn app_support_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join("Library/Application Support/Shiokaze")
}

pub fn settings_path() -> PathBuf {
    app_support_dir().join("settings.json")
}

pub fn default_onnx_dir() -> PathBuf {
    let std_dir = app_support_dir().join("models/onnx");
    if std_dir.join("rtdetr_v2.onnx").is_file() && std_dir.join("yolo26s_640_det.onnx").is_file() {
        return std_dir;
    }
    let dev_fallback = PathBuf::from("benchmarks/artifacts");
    if dev_fallback.join("rtdetr_v2.onnx").is_file() {
        return dev_fallback;
    }
    std_dir
}

pub fn default_ocr_dir() -> PathBuf {
    app_support_dir().join("models/manga-ocr-base")
}

pub fn default_coreml_cache_dir() -> PathBuf {
    app_support_dir().join("coreml_cache")
}

impl Settings {
    pub fn load() -> Self {
        Self::load_from_path(&settings_path())
    }

    pub fn load_from_path(path: &Path) -> Self {
        let mut settings = if path.is_file() {
            match fs::read_to_string(path) {
                Ok(raw) => serde_json::from_str::<Settings>(&raw).unwrap_or_default(),
                Err(_) => Settings::default(),
            }
        } else {
            Settings::default()
        };

        if settings.anthropic_api_key.is_empty() {
            if let Ok(v) = std::env::var("ANTHROPIC_API_KEY") {
                settings.anthropic_api_key = v;
            }
        }
        if settings.gemini_api_key.is_empty() {
            if let Ok(v) = std::env::var("GEMINI_API_KEY").or_else(|_| std::env::var("GOOGLE_API_KEY"))
            {
                settings.gemini_api_key = v;
            }
        }
        if settings.llamacpp_api_key.is_empty() {
            if let Ok(v) = std::env::var("LLAMACPP_API_KEY") {
                settings.llamacpp_api_key = v;
            }
        }
        if settings.llamacpp_base_url.trim().is_empty() {
            settings.llamacpp_base_url = DEFAULT_LLAMACPP_BASE_URL.to_string();
        }
        if settings.provider != "claude" && settings.provider != "gemini" && settings.provider != "llamacpp" {
            settings.provider = "claude".to_string();
        }
        settings
    }

    pub fn save(&self) -> Result<()> {
        self.save_to_path(&settings_path())
    }

    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create settings dir {}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(self)?;
        fs::write(path, body).with_context(|| format!("write settings {}", path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = fs::Permissions::from_mode(0o600);
            fs::set_permissions(path, perms)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("shiokaze_test_{name}_{nanos}.json"))
    }

    #[test]
    fn test_settings_roundtrip_and_malformed_fallback() {
        let p = temp_path("roundtrip");
        let mut s = Settings::default();
        s.provider = "gemini".to_string();
        s.thinking_enabled = true;
        s.region = Some([10, 20, 800, 600]);
        s.save_to_path(&p).expect("save");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let loaded = Settings::load_from_path(&p);
        assert_eq!(loaded.provider, "gemini");
        assert!(loaded.thinking_enabled);
        assert_eq!(loaded.region, Some([10, 20, 800, 600]));

        fs::write(&p, "{broken json").unwrap();
        let fallback = Settings::load_from_path(&p);
        assert_eq!(fallback.provider, "claude");
        let _ = fs::remove_file(&p);
    }

    #[test]
    fn test_settings_ignores_unknown_and_fills_missing_fields() {
        let p = temp_path("partial");
        fs::write(&p, r#"{"provider": "llamacpp", "unknown_field": 42}"#).unwrap();
        let loaded = Settings::load_from_path(&p);
        assert_eq!(loaded.provider, "llamacpp");
        assert_eq!(loaded.claude_model, "claude-sonnet-4-6");
        assert_eq!(loaded.llamacpp_base_url, DEFAULT_LLAMACPP_BASE_URL);
        let _ = fs::remove_file(&p);
    }
}
