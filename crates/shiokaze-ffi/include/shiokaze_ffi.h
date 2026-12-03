#ifndef SHIOKAZE_FFI_H
#define SHIOKAZE_FFI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ShiokazeHandle ShiokazeHandle;

typedef void (*ShiokazeEventCallback)(const char *event_json, void *user_data);

void shiokaze_free_string(char *ptr);

char *shiokaze_load_settings_json(void);
int32_t shiokaze_save_settings_json(const char *settings_json);
char *shiokaze_fetch_llamacpp_models_json(const char *base_url, const char *api_key);

ShiokazeHandle *shiokaze_engine_create(
    const char *onnx_dir,
    const char *ocr_dir,
    const char *cache_dir,
    char **out_error
);
void shiokaze_engine_destroy(ShiokazeHandle *handle);
void shiokaze_engine_cancel(ShiokazeHandle *handle);
uint32_t shiokaze_engine_reset_history(ShiokazeHandle *handle);
void shiokaze_engine_clear_cache(ShiokazeHandle *handle);
void shiokaze_engine_reset_live_baseline(ShiokazeHandle *handle);

char *shiokaze_engine_check_live_frame(
    ShiokazeHandle *handle,
    const uint8_t *pixels,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    uint32_t is_bgra,
    int32_t origin_x,
    int32_t origin_y,
    const char *settings_json
);

int32_t shiokaze_engine_process_frame(
    ShiokazeHandle *handle,
    const uint8_t *pixels,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    uint32_t is_bgra,
    int32_t origin_x,
    int32_t origin_y,
    float logical_w,
    float logical_h,
    const char *settings_json,
    ShiokazeEventCallback cb,
    void *user_data
);

int32_t shiokaze_engine_self_test_image(
    ShiokazeHandle *handle,
    const char *image_path,
    char **out_summary
);

#ifdef __cplusplus
}
#endif

#endif /* SHIOKAZE_FFI_H */
