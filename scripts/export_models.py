"""Step 2: Export RT-DETR-v2 and YOLO26s-detect-only to ONNX (and CoreML .mlpackage if supported) and verify numerical parity."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "benchmarks" / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from shiokaze.config import resolve_detector_model_id, resolve_panel_detector_model_id


class _RTDetrWrapper(torch.nn.Module):
    def __init__(self, model: RTDetrV2ForObjectDetection) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(pixel_values=pixel_values)
        return out.logits, out.pred_boxes


class _YoloDetectOnlyWrapper(torch.nn.Module):
    def __init__(self, yolo_model: torch.nn.Module) -> None:
        super().__init__()
        self.yolo_model = yolo_model
        head = self.yolo_model.model[-1]
        # Replace mask prototype network with a trivial no-op so ONNX/CoreML never runs proto convs
        head.proto = torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Temporarily bypass Segment26.forward's proto call cleanly via model layers
        # Run backbone+neck up to head, then call Detect.forward on head
        from ultralytics.nn.modules.head import Detect

        y = []
        for m in self.yolo_model.model[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.yolo_model.save else None)
        head = self.yolo_model.model[-1]
        feats = [x if j == -1 else y[j] for j in head.f]
        det_out = Detect.forward(head, feats)
        preds = det_out[0] if isinstance(det_out, tuple) else det_out
        # Slice [B, 4 + nc, N_anchors] -> drop 32 mask coeffs
        return preds[:, :7, :]


def _letterbox_640(img_rgb: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = img_rgb.shape[:2]
    r = min(640.0 / h, 640.0 / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = (640 - new_w) / 2.0, (640 - new_h) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    chw = padded.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
    return np.ascontiguousarray(chw[None]), r, (dw, dh)


def export_and_verify_rtdetr(sample_img: Image.Image) -> None:
    print("\n--- Exporting RT-DETR-v2 ---")
    model_id = resolve_detector_model_id()
    processor = AutoImageProcessor.from_pretrained(model_id)
    pt_model = RTDetrV2ForObjectDetection.from_pretrained(model_id).eval().cpu()
    wrapper = _RTDetrWrapper(pt_model).eval()

    inputs = processor(images=sample_img, return_tensors="pt")
    pv = inputs["pixel_values"].contiguous()
    with torch.no_grad():
        pt_logits, pt_boxes = wrapper(pv)

    onnx_path = ARTIFACTS / "rtdetr_v2.onnx"
    torch.onnx.export(
        wrapper,
        (pv,),
        str(onnx_path),
        input_names=["pixel_values"],
        output_names=["logits", "pred_boxes"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    print(f"Exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    for ep in (["CoreMLExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]):
        t0 = time.perf_counter()
        sess = ort.InferenceSession(str(onnx_path), providers=ep)
        t_init = (time.perf_counter() - t0) * 1000.0
        pv_np = pv.numpy()
        _ = sess.run(None, {"pixel_values": pv_np})
        times = []
        for _ in range(5):
            t1 = time.perf_counter()
            ort_logits, ort_boxes = sess.run(None, {"pixel_values": pv_np})
            times.append((time.perf_counter() - t1) * 1000.0)
        diff_l = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
        diff_b = float(np.max(np.abs(pt_boxes.numpy() - ort_boxes)))
        print(
            f"  ORT {ep[0]}: init={t_init:.0f}ms, avg={np.mean(times):.1f}ms, "
            f"min={np.min(times):.1f}ms | max_diff logits={diff_l:.2e}, boxes={diff_b:.2e}"
        )

    # Try CoreML .mlpackage export
    try:
        import coremltools as ct

        traced = torch.jit.trace(wrapper, pv)
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="pixel_values", shape=(1, 3, 640, 640))],
            compute_units=ct.ComputeUnit.ALL,
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.macOS14,
        )
        ml_path = ARTIFACTS / "rtdetr_v2.mlpackage"
        mlmodel.save(str(ml_path))
        _ = mlmodel.predict({"pixel_values": pv.numpy()})
        times = []
        for _ in range(5):
            t1 = time.perf_counter()
            out = mlmodel.predict({"pixel_values": pv.numpy()})
            times.append((time.perf_counter() - t1) * 1000.0)
        keys = list(out.keys())
        print(f"  CoreML .mlpackage (ALL, FP16): avg={np.mean(times):.1f}ms, min={np.min(times):.1f}ms, keys={keys}")
    except Exception as exc:
        print(f"  CoreML RT-DETR conversion skipped/failed: {exc}")


def export_and_verify_yolo(sample_img: Image.Image) -> None:
    print("\n--- Exporting YOLO26s-640 Detect-Only ---")
    model_ref = resolve_panel_detector_model_id()
    local_dir = Path(model_ref)
    if local_dir.is_dir():
        yaml_path = str(local_dir / "yolo26s-seg.yaml")
        weights_path = str(local_dir / "model.safetensors")
    else:
        yaml_path = hf_hub_download(model_ref, "yolo26s-seg.yaml", local_files_only=True)
        weights_path = hf_hub_download(model_ref, "model.safetensors", local_files_only=True)

    ym = YOLO(yaml_path, task="segment")
    ym.model.load_state_dict(load_file(weights_path, device="cpu"), strict=True)
    ym.model.eval().cpu()

    wrapper = _YoloDetectOnlyWrapper(ym.model).eval()
    img_np = np.asarray(sample_img)
    inp_np, ratio, (dw, dh) = _letterbox_640(img_np)
    inp_t = torch.from_numpy(inp_np)
    with torch.no_grad():
        pt_out = wrapper(inp_t)
    print(f"PyTorch detect-only output shape: {tuple(pt_out.shape)}")

    onnx_path = ARTIFACTS / "yolo26s_640_det.onnx"
    torch.onnx.export(
        wrapper,
        (inp_t,),
        str(onnx_path),
        input_names=["images"],
        output_names=["preds"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    print(f"Exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    for ep in (["CoreMLExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]):
        t0 = time.perf_counter()
        sess = ort.InferenceSession(str(onnx_path), providers=ep)
        t_init = (time.perf_counter() - t0) * 1000.0
        _ = sess.run(None, {"images": inp_np})
        times = []
        for _ in range(5):
            t1 = time.perf_counter()
            ort_out = sess.run(None, {"images": inp_np})[0]
            times.append((time.perf_counter() - t1) * 1000.0)
        diff = float(np.max(np.abs(pt_out.numpy() - ort_out)))
        # Count class 0 ('frame') boxes >= 0.40 after NMS
        preds = ort_out[0]  # (7, 8400)
        scores = preds[4, :]
        mask = scores >= 0.40
        cx, cy, bw, bh = preds[0, mask], preds[1, mask], preds[2, mask], preds[3, mask]
        boxes_xywh = np.stack([cx - bw * 0.5, cy - bh * 0.5, bw, bh], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores[mask].tolist(), 0.40, 0.70)
        print(
            f"  ORT {ep[0]}: init={t_init:.0f}ms, avg={np.mean(times):.1f}ms, "
            f"min={np.min(times):.1f}ms | max_diff={diff:.2e} | nms_frames={len(idxs)}"
        )

    # CoreML .mlpackage export (ANE!)
    try:
        import coremltools as ct

        traced = torch.jit.trace(wrapper, inp_t)
        for cu_name, cu in [("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE), ("ALL", ct.ComputeUnit.ALL)]:
            mlmodel = ct.convert(
                traced,
                inputs=[ct.TensorType(name="images", shape=(1, 3, 640, 640))],
                compute_units=cu,
                compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS14,
            )
            ml_path = ARTIFACTS / "yolo26s_640_det.mlpackage"
            if cu_name == "CPU_AND_NE":
                mlmodel.save(str(ml_path))
            _ = mlmodel.predict({"images": inp_np})
            times = []
            for _ in range(5):
                t1 = time.perf_counter()
                out = mlmodel.predict({"images": inp_np})
                times.append((time.perf_counter() - t1) * 1000.0)
            arr = next(iter(out.values()))
            diff = float(np.max(np.abs(pt_out.numpy() - arr)))
            print(f"  CoreML .mlpackage ({cu_name}, FP16): avg={np.mean(times):.1f}ms, min={np.min(times):.1f}ms, max_diff={diff:.2e}")
    except Exception as exc:
        print(f"  CoreML YOLO conversion skipped/failed: {exc}")


def main() -> None:
    sample_img = Image.open(ROOT / "2page4.png").convert("RGB")
    export_and_verify_rtdetr(sample_img)
    export_and_verify_yolo(sample_img)


if __name__ == "__main__":
    main()
