use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;

use shiokaze_backend_mlx::MlxNativeOcr;
use shiokaze_core::config::{
    default_coreml_cache_dir, default_ocr_dir, default_onnx_dir, Settings,
};
use shiokaze_core::detectors_ort::OrtDetectors;
use shiokaze_core::engine::{bgra_to_rgb, EngineEvent, LiveCheckResult, ShiokazeEngine};
use shiokaze_core::translator::fetch_llamacpp_models;

pub struct ShiokazeHandle {
    engine: ShiokazeEngine<MlxNativeOcr>,
}

pub type ShiokazeEventCallback = extern "C" fn(event_json: *const c_char, user_data: *mut c_void);

fn to_c_string(s: &str) -> *mut c_char {
    let clean = s.replace('\0', " ");
    CString::new(clean)
        .unwrap_or_else(|_| CString::new("").unwrap())
        .into_raw()
}

unsafe fn opt_cstr(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let s = CStr::from_ptr(ptr).to_string_lossy().trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

unsafe fn write_out_str(out_ptr: *mut *mut c_char, msg: &str) {
    if !out_ptr.is_null() {
        *out_ptr = to_c_string(msg);
    }
}

#[no_mangle]
pub extern "C" fn shiokaze_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

#[no_mangle]
pub extern "C" fn shiokaze_load_settings_json() -> *mut c_char {
    catch_unwind(|| {
        let s = Settings::load();
        let json = serde_json::to_string(&s).unwrap_or_else(|_| "{}".to_string());
        to_c_string(&json)
    })
    .unwrap_or_else(|_| to_c_string("{}"))
}

#[no_mangle]
pub extern "C" fn shiokaze_save_settings_json(settings_json: *const c_char) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(raw) = (unsafe { opt_cstr(settings_json) }) else {
            return -1;
        };
        let Ok(settings) = serde_json::from_str::<Settings>(&raw) else {
            return -2;
        };
        if settings.save().is_ok() {
            0
        } else {
            -3
        }
    }))
    .unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn shiokaze_fetch_llamacpp_models_json(
    base_url: *const c_char,
    api_key: *const c_char,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| {
        let url = unsafe { opt_cstr(base_url) }.unwrap_or_default();
        let key = unsafe { opt_cstr(api_key) }.unwrap_or_default();
        let models = fetch_llamacpp_models(&url, &key);
        let json = serde_json::to_string(&models).unwrap_or_else(|_| "[]".to_string());
        to_c_string(&json)
    }))
    .unwrap_or_else(|_| to_c_string("[]"))
}

#[no_mangle]
pub extern "C" fn shiokaze_engine_create(
    onnx_dir: *const c_char,
    ocr_dir: *const c_char,
    cache_dir: *const c_char,
    out_error: *mut *mut c_char,
) -> *mut ShiokazeHandle {
    catch_unwind(AssertUnwindSafe(|| {
        let onnx = unsafe { opt_cstr(onnx_dir) }
            .map(PathBuf::from)
            .unwrap_or_else(default_onnx_dir);
        let ocr = unsafe { opt_cstr(ocr_dir) }
            .map(PathBuf::from)
            .unwrap_or_else(default_ocr_dir);
        let cache = unsafe { opt_cstr(cache_dir) }
            .map(PathBuf::from)
            .unwrap_or_else(default_coreml_cache_dir);

        let detectors = match OrtDetectors::load_with_cache(&onnx, &cache) {
            Ok(d) => d,
            Err(e) => {
                unsafe {
                    write_out_str(
                        out_error,
                        &format!("Failed loading ONNX detectors from {}: {e}", onnx.display()),
                    );
                }
                return std::ptr::null_mut();
            }
        };
        let ocr_backend = match MlxNativeOcr::load(&ocr) {
            Ok(o) => o,
            Err(e) => {
                unsafe {
                    write_out_str(
                        out_error,
                        &format!("Failed loading MLX OCR from {}: {e}", ocr.display()),
                    );
                }
                return std::ptr::null_mut();
            }
        };
        match ShiokazeEngine::new(detectors, ocr_backend) {
            Ok(engine) => Box::into_raw(Box::new(ShiokazeHandle { engine })),
            Err(e) => {
                unsafe { write_out_str(out_error, &format!("Engine init failed: {e}")) };
                std::ptr::null_mut()
            }
        }
    }))
    .unwrap_or_else(|_| {
        unsafe { write_out_str(out_error, "Panic during shiokaze_engine_create") };
        std::ptr::null_mut()
    })
}

#[no_mangle]
pub extern "C" fn shiokaze_engine_destroy(handle: *mut ShiokazeHandle) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(handle));
        }));
    }
}

#[no_mangle]
pub extern "C" fn shiokaze_engine_cancel(handle: *mut ShiokazeHandle) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            (*handle).engine.cancel_active();
        }));
    }
}

#[no_mangle]
pub extern "C" fn shiokaze_engine_reset_history(handle: *mut ShiokazeHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe {
        (*handle).engine.reset_history() as u32
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn shiokaze_engine_clear_cache(handle: *mut ShiokazeHandle) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            (*handle).engine.clear_cache();
        }));
    }
}

#[no_mangle]
pub extern "C" fn shiokaze_engine_reset_live_baseline(handle: *mut ShiokazeHandle) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            (*handle).engine.reset_live_baseline();
        }));
    }
}

#[no_mangle]
pub extern "C" fn shiokaze_engine_check_live_frame(
    handle: *mut ShiokazeHandle,
    pixels: *const u8,
    width: u32,
    height: u32,
    bytes_per_row: u32,
    is_bgra: u32,
    origin_x: i32,
    origin_y: i32,
    settings_json: *const c_char,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || pixels.is_null() || width == 0 || height == 0 || bytes_per_row < width * 4
        {
            return to_c_string(r#"{"kind":"unchanged"}"#);
        }
        let settings = unsafe { opt_cstr(settings_json) }
            .and_then(|raw| serde_json::from_str::<Settings>(&raw).ok())
            .unwrap_or_else(Settings::load);
        let slice_len = (bytes_per_row as usize).saturating_mul(height as usize);
        let raw_pixels = unsafe { std::slice::from_raw_parts(pixels, slice_len) };
        let rgb = bgra_to_rgb(raw_pixels, width, height, bytes_per_row, is_bgra != 0);
        let res: LiveCheckResult = unsafe { &(*handle).engine }.check_live_frame(
            &rgb,
            width,
            height,
            origin_x,
            origin_y,
            &settings,
        );
        let json = serde_json::to_string(&res)
            .unwrap_or_else(|_| r#"{"kind":"unchanged"}"#.to_string());
        to_c_string(&json)
    }))
    .unwrap_or_else(|_| to_c_string(r#"{"kind":"unchanged"}"#))
}

#[no_mangle]
pub extern "C" fn shiokaze_engine_process_frame(
    handle: *mut ShiokazeHandle,
    pixels: *const u8,
    width: u32,
    height: u32,
    bytes_per_row: u32,
    is_bgra: u32,
    origin_x: i32,
    origin_y: i32,
    logical_w: f32,
    logical_h: f32,
    settings_json: *const c_char,
    cb: Option<ShiokazeEventCallback>,
    user_data: *mut c_void,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || pixels.is_null() || width == 0 || height == 0 || bytes_per_row < width * 4
        {
            return -1;
        }
        let settings = unsafe { opt_cstr(settings_json) }
            .and_then(|raw| serde_json::from_str::<Settings>(&raw).ok())
            .unwrap_or_else(Settings::load);
        let slice_len = (bytes_per_row as usize).saturating_mul(height as usize);
        let raw_pixels = unsafe { std::slice::from_raw_parts(pixels, slice_len) };
        let rgb = bgra_to_rgb(raw_pixels, width, height, bytes_per_row, is_bgra != 0);

        let user_data_addr = user_data as usize;
        let emit = move |ev: EngineEvent| {
            if let Some(func) = cb {
                if let Ok(json) = serde_json::to_string(&ev) {
                    let c_str = to_c_string(&json);
                    func(c_str, user_data_addr as *mut c_void);
                    shiokaze_free_string(c_str);
                }
            }
        };

        let engine = unsafe { &(*handle).engine };
        match engine.process_frame(
            &rgb,
            width,
            height,
            origin_x,
            origin_y,
            logical_w,
            logical_h,
            &settings,
            &emit,
        ) {
            Ok(()) => 0,
            Err(err) => {
                emit(EngineEvent::Error {
                    message: err.to_string(),
                });
                -2
            }
        }
    }))
    .unwrap_or(-99)
}

#[no_mangle]
pub extern "C" fn shiokaze_engine_self_test_image(
    handle: *mut ShiokazeHandle,
    image_path: *const c_char,
    out_summary: *mut *mut c_char,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            unsafe { write_out_str(out_summary, "null engine handle") };
            return -1;
        }
        let Some(path_str) = (unsafe { opt_cstr(image_path) }) else {
            unsafe { write_out_str(out_summary, "missing image_path") };
            return -2;
        };
        let engine = unsafe { &(*handle).engine };
        match engine.self_test_image(std::path::Path::new(&path_str)) {
            Ok((pages, valid_jp, ms)) => {
                let summary = format!(
                    "Self-test OK: image={path_str}, pages={pages}, valid_jp_bubbles={valid_jp}, pre_llm={ms:.1}ms"
                );
                unsafe { write_out_str(out_summary, &summary) };
                0
            }
            Err(err) => {
                unsafe { write_out_str(out_summary, &format!("Self-test failed: {err}")) };
                -3
            }
        }
    }))
    .unwrap_or_else(|_| {
        unsafe { write_out_str(out_summary, "Panic during self_test_image") };
        -99
    })
}
