use std::ffi::{c_char, c_int, c_void, CString};
use std::path::Path;

use anyhow::{bail, Result};
use shiokaze_core::ocr::{post_process, OcrBackend};

extern "C" {
    fn mlx_ocr_create(model_dir: *const c_char) -> *mut c_void;
    fn mlx_ocr_infer_batch(
        handle: *mut c_void,
        nhwc_data: *const f32,
        batch_size: c_int,
        out_ids: *mut i32,
        out_lens: *mut i32,
        max_out_len: c_int,
    ) -> c_int;
    fn mlx_ocr_destroy(handle: *mut c_void);
}

pub struct MlxNativeOcr {
    handle: *mut c_void,
    vocab: Vec<String>,
}

unsafe impl Send for MlxNativeOcr {}
unsafe impl Sync for MlxNativeOcr {}

impl Drop for MlxNativeOcr {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { mlx_ocr_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl MlxNativeOcr {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let c_dir = CString::new(model_dir.to_string_lossy().as_ref())?;
        let handle = unsafe { mlx_ocr_create(c_dir.as_ptr()) };
        if handle.is_null() {
            bail!("mlx_ocr_create failed for {}", model_dir.display());
        }
        let vocab_raw = std::fs::read_to_string(model_dir.join("vocab.txt"))?;
        let vocab: Vec<String> = vocab_raw.lines().map(|s| s.to_string()).collect();
        Ok(Self { handle, vocab })
    }

    fn decode_tokens(&self, ids: &[i32]) -> String {
        let mut raw = String::new();
        for &id in ids {
            if id <= 4 {
                continue;
            }
            if let Some(tok) = self.vocab.get(id as usize) {
                raw.push_str(tok);
            }
        }
        post_process(&raw).trim().to_string()
    }
}

impl OcrBackend for MlxNativeOcr {
    fn infer_batch(&self, flat_nhwc: &[f32], n: usize) -> Result<Vec<String>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let max_out_len = 128usize;
        let mut out_ids = vec![0i32; n * max_out_len];
        let mut out_lens = vec![0i32; n];
        let rc = unsafe {
            mlx_ocr_infer_batch(
                self.handle,
                flat_nhwc.as_ptr(),
                n as c_int,
                out_ids.as_mut_ptr(),
                out_lens.as_mut_ptr(),
                max_out_len as c_int,
            )
        };
        if rc != 0 {
            bail!("mlx_ocr_infer_batch returned error code {rc}");
        }
        let mut texts = Vec::with_capacity(n);
        for i in 0..n {
            let len = (out_lens[i].max(0) as usize).min(max_out_len);
            let slice = &out_ids[i * max_out_len..i * max_out_len + len];
            texts.push(self.decode_tokens(slice));
        }
        Ok(texts)
    }
}
