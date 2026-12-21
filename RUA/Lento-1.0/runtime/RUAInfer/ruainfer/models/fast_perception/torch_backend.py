# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PyTorch + CUDA Graph backend for FastSAM-x + SigLIP2."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ruainfer.core.config import ModelConfig
from ruainfer.models.fast_perception.options import (
    _cudagraph_options,
    _mask_options,
    _negative_prompts,
    _region_options,
)
from ruainfer.models.perception_common import (
    DEFAULT_ALLOWED_CATEGORIES,
    accepted_label,
    filter_and_cap_regions,
    image_sector,
    mask_to_box_xyxy,
    rank_regions,
    region_crops,
    validate_vocabulary,
)

_SIGLIP_BUCKETS: tuple[int, ...] = (8, 16, 32, 64, 128)


def _unpack_yolo_outputs(raw_out: Any) -> tuple[Any, Any]:
    """Extract ``(preds, protos)`` tensors from YOLOv8x-seg forward output."""
    if isinstance(raw_out, (tuple, list)):
        first = raw_out[0]
        if isinstance(first, (tuple, list)):
            return first[0], first[1]
        if len(raw_out) >= 2:
            second = raw_out[1]
            if isinstance(second, (tuple, list)):
                return first, second[-1]
            return first, second
    raise RuntimeError(f"unexpected FastSAM output structure: {type(raw_out)}")


def _letterbox_gpu(
    rgb_chw: Any,
    imgsz: int,
    pad_value: float = 114.0 / 255.0,
) -> Any:
    """GPU equivalent of Ultralytics ``LetterBox(new_shape=(imgsz, imgsz), auto=False)``."""
    import torch
    import torch.nn.functional as F

    b, c, h, w = rgb_chw.shape
    if h == imgsz and w == imgsz:
        return rgb_chw
    r = min(imgsz / h, imgsz / w)
    new_h, new_w = int(round(h * r)), int(round(w * r))
    resized = F.interpolate(
        rgb_chw, size=(new_h, new_w), mode="bilinear", align_corners=False
    )
    if new_h == imgsz and new_w == imgsz:
        return resized
    top = int(round((imgsz - new_h) / 2.0 - 0.1))
    left = int(round((imgsz - new_w) / 2.0 - 0.1))
    canvas = torch.full(
        (b, c, imgsz, imgsz), pad_value, dtype=resized.dtype, device=resized.device
    )
    canvas[:, :, top : top + new_h, left : left + new_w] = resized
    return canvas


def _dedup_masks_gpu(masks_nhw: Any, iou_threshold: float) -> Any:
    """Greedy mask-IoU deduplication on GPU (masks assumed sorted by score desc)."""
    import torch
    import torch.nn.functional as F

    n = int(masks_nhw.shape[0])
    if n <= 1 or iou_threshold >= 1.0:
        return torch.arange(n, device=masks_nhw.device, dtype=torch.int64)
    small = F.interpolate(
        masks_nhw.unsqueeze(1).to(torch.float32), size=(128, 128), mode="nearest"
    ).reshape(n, -1)
    small_h = small.to(torch.float16)
    inter = (small_h @ small_h.T).to(torch.float32)
    areas = small.sum(dim=1).clamp(min=1.0)
    iou = inter / (areas[:, None] + areas[None, :] - inter).clamp(min=1.0)
    iou_cpu = (iou > float(iou_threshold)).cpu().numpy()
    keep: list[int] = []
    suppressed = np.zeros(n, dtype=bool)
    for idx in range(n):
        if suppressed[idx]:
            continue
        keep.append(idx)
        suppressed |= iou_cpu[idx]
    return torch.tensor(keep, device=masks_nhw.device, dtype=torch.int64)


def _extract_crops_gpu(
    rgb_u8_hwc: Any,
    masks_nhw: Any,
    *,
    image_size: int = 224,
    padding: int = 8,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    mean_t: Any = None,
    std_t: Any = None,
    out_dtype: Any = None,
) -> Any:
    """GPU ROI masked_gray crop + antialiased bilinear resize + normalization."""
    import torch
    import torch.nn.functional as F

    n, h, w = masks_nhw.shape
    device = masks_nhw.device
    if out_dtype is None:
        out_dtype = torch.float16
    if n == 0:
        return torch.empty(
            (0, 3, image_size, image_size), dtype=out_dtype, device=device
        )

    masks_bool = masks_nhw > 0
    any_y = masks_bool.any(dim=2)
    any_x = masks_bool.any(dim=1)
    top = (any_y.to(torch.int64).argmax(dim=1) - padding).clamp(min=0)
    bottom = (h - any_y.flip(1).to(torch.int64).argmax(dim=1) + padding).clamp(max=h)
    left = (any_x.to(torch.int64).argmax(dim=1) - padding).clamp(min=0)
    right = (w - any_x.flip(1).to(torch.int64).argmax(dim=1) + padding).clamp(max=w)

    bounds = torch.stack([top, bottom, left, right], dim=1).cpu().tolist()
    rgb_chw = rgb_u8_hwc.permute(2, 0, 1).to(torch.float32)
    gray_val = rgb_chw.new_full((1, 1, 1), 127.0)
    resized = [
        F.interpolate(
            torch.where(
                masks_bool[i, t:b, l:r].unsqueeze(0), rgb_chw[:, t:b, l:r], gray_val
            ).unsqueeze(0),
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        for i, (t, b, l, r) in enumerate(bounds)
    ]
    cropped = torch.cat(resized, dim=0)
    if mean_t is None:
        mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    if std_t is None:
        std_t = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    pixels = (cropped * (1.0 / 255.0) - mean_t) / std_t
    return pixels.to(dtype=out_dtype).contiguous()


def _select_masks(
    proposals: list[tuple[np.ndarray, float, np.ndarray]],
    area_ratio: float,
    iou_threshold: float,
) -> list[tuple[np.ndarray, float, np.ndarray]]:
    """Filter raw masks before cropping, preserving the associated depth masks."""
    if area_ratio == iou_threshold == 1:
        return proposals
    candidates = []
    for proposal in proposals:
        mask = proposal[0]
        area = int(mask.sum())
        if area <= area_ratio * mask.size:
            candidates.append((proposal, area))
    if iou_threshold == 1:
        return [p for p, _ in candidates]
    candidates.sort(key=lambda item: item[0][1], reverse=True)
    kept = []
    for proposal, area in candidates:
        for other, other_area in kept:
            intersection = int((proposal[0] & other[0]).sum())
            union = area + other_area - intersection
            if union and intersection / union > iou_threshold:
                break
        else:
            kept.append((proposal, area))
    return [p for p, _ in kept]


class PyTorchRegionFrontend:
    """Lazy PyTorch FastSAM-x + SigLIP2 frontend."""

    def __init__(self, config: ModelConfig) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor
        from ultralytics import FastSAM

        args = config.engine_args
        detector_ckpt = str(args.get("detector_checkpoint") or config.model_id)
        matcher_ckpt = str(
            args.get("matcher_checkpoint") or args.get("siglip_checkpoint") or ""
        )
        local_only = bool(args.get("local_files_only", True))
        if local_only and (
            not Path(detector_ckpt).is_file() or not Path(matcher_ckpt).is_dir()
        ):
            raise ValueError(
                "FastPerceptionAdapter requires valid local detector_checkpoint "
                "file and matcher_checkpoint directory "
                f"(got {detector_ckpt!r}, {matcher_ckpt!r}; set local_files_only: false "
                "in engine_args to opt into remote download)"
            )
        vocab = validate_vocabulary(
            args.get("allowed_categories", DEFAULT_ALLOWED_CATEGORIES)
        )
        assert vocab is not None
        negatives = _negative_prompts(args)
        self.device = str(
            args.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.max_mask_area_ratio, self.mask_nms_iou = _mask_options(args)
        self.image_size = int(args.get("image_size", 640))
        self.proposal_confidence = float(args.get("proposal_confidence", 0.4))
        self.max_proposals = int(args.get("max_proposals", 100))
        self.min_mask_pixels = int(args.get("min_mask_pixels", 24))
        self.label_policy = str(args.get("label_policy", "negative_only"))
        self.reject_margin = float(args.get("reject_margin", 0.02))
        self.include_unknown, self.max_regions_per_frame = _region_options(args)
        self.fastsam_cudagraph, self.siglip_cudagraph, self.detector_dtype = (
            _cudagraph_options(args)
        )
        self.labels = [c for c in vocab if c != "unknown"]

        self._torch = torch
        use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        if use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.detector = FastSAM(detector_ckpt).to(self.device)
        if use_cuda:
            want_bf16 = str(config.dtype or "").lower() == "bfloat16"
            dtype = (
                torch.bfloat16
                if want_bf16 and torch.cuda.is_bf16_supported()
                else torch.float16
            )
        else:
            dtype = torch.float32
        self._dtype = dtype
        self.processor = AutoProcessor.from_pretrained(
            matcher_ckpt, local_files_only=local_only, use_fast=True
        )
        img_proc = getattr(self.processor, "image_processor", None)
        size_cfg = getattr(img_proc, "size", None)
        if isinstance(size_cfg, dict):
            self._siglip_imgsz = int(size_cfg.get("height", size_cfg.get("width", 224)))
        elif isinstance(size_cfg, int):
            self._siglip_imgsz = int(size_cfg)
        else:
            self._siglip_imgsz = 224
        self._image_mean = tuple(
            float(v) for v in (getattr(img_proc, "image_mean", None) or (0.5, 0.5, 0.5))
        )
        self._image_std = tuple(
            float(v) for v in (getattr(img_proc, "image_std", None) or (0.5, 0.5, 0.5))
        )
        self._image_mean_t = torch.tensor(
            self._image_mean, device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self._image_std_t = torch.tensor(
            self._image_std, device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)

        self.matcher = (
            AutoModel.from_pretrained(
                matcher_ckpt, local_files_only=local_only, dtype=dtype
            )
            .eval()
            .to(self.device)
        )
        prompts = [f"a photo of a {label}." for label in self.labels] + negatives
        text = self.processor(
            text=prompts, padding="max_length", truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            out = self.matcher.get_text_features(**text)
            feat = out.pooler_output if hasattr(out, "pooler_output") else out
            self.text_features = torch.nn.functional.normalize(feat.float(), dim=-1)

        self._fastsam_nn: Any = None
        self._fastsam_dtype: Any = None
        self._fastsam_nc: int = 1
        self._fastsam_graphs: dict[int, tuple[Any, Any, Any, Any]] = {}
        self._fastsam_pinned_refs: list[Any] = []
        self._siglip_graphs: dict[int, tuple[Any, Any, Any]] = {}
        if use_cuda:
            if self.fastsam_cudagraph:
                self._capture_fastsam_graphs()
            if self.siglip_cudagraph:
                self._capture_siglip_graphs()
            if self._fastsam_graphs or self._siglip_graphs:
                torch.cuda.synchronize(self.device)

    def _capture_fastsam_graphs(self) -> None:
        torch = self._torch
        nn_model = self.detector.model.eval().to(self.device)
        if hasattr(nn_model, "fuse"):
            nn_model = nn_model.fuse()
        det_dtype = torch.bfloat16 if self.detector_dtype == "bf16" else torch.float16
        nn_model = nn_model.to(dtype=det_dtype)
        for p in nn_model.parameters():
            p.requires_grad_(False)
        self._fastsam_nn = nn_model
        self._fastsam_dtype = det_dtype
        self._fastsam_nc = len(getattr(nn_model, "names", {0: "object"}))

        for bs in (1, 2):
            static_in = torch.zeros(
                (bs, 3, self.image_size, self.image_size),
                dtype=det_dtype,
                device=self.device,
            )
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(s), torch.inference_mode():
                for _ in range(3):
                    _ = _unpack_yolo_outputs(nn_model(static_in))
            torch.cuda.current_stream(device=self.device).wait_stream(s)
            for mod in nn_model.modules():
                for attr in ("anchors", "strides"):
                    t = getattr(mod, attr, None)
                    if isinstance(t, torch.Tensor):
                        self._fastsam_pinned_refs.append(t)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s), torch.inference_mode():
                out_preds, out_protos = _unpack_yolo_outputs(nn_model(static_in))
            self._fastsam_graphs[bs] = (g, static_in, out_preds, out_protos)
        for bs in (1, 2):
            self._fastsam_graphs[bs][0].replay()

    def _run_siglip_vision_eager(self, pixel_values: Any) -> Any:
        out = self.matcher.get_image_features(pixel_values=pixel_values)
        return out.pooler_output if hasattr(out, "pooler_output") else out

    def _capture_siglip_graphs(self) -> None:
        torch = self._torch
        for bucket in _SIGLIP_BUCKETS:
            static_px = torch.zeros(
                (bucket, 3, self._siglip_imgsz, self._siglip_imgsz),
                dtype=self._dtype,
                device=self.device,
            )
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(s), torch.inference_mode():
                for _ in range(3):
                    _ = self._run_siglip_vision_eager(static_px)
            torch.cuda.current_stream(device=self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s), torch.inference_mode():
                static_out = self._run_siglip_vision_eager(static_px)
            self._siglip_graphs[bucket] = (g, static_px, static_out)

    def _run_fastsam_batch(self, x_bchw: Any) -> tuple[Any, Any]:
        bs = int(x_bchw.shape[0])
        if bs in self._fastsam_graphs:
            g, static_in, out_preds, out_protos = self._fastsam_graphs[bs]
            static_in.copy_(x_bchw)
            g.replay()
            return out_preds.clone(), out_protos.clone()
        with self._torch.inference_mode():
            return _unpack_yolo_outputs(self._fastsam_nn(x_bchw))

    def _encode_crops_siglip(self, pixel_values: Any) -> Any:
        torch = self._torch
        n = int(pixel_values.shape[0])
        if n == 0:
            return torch.empty(
                (0, int(self.text_features.shape[-1])),
                dtype=torch.float32,
                device=self.device,
            )
        if not self._siglip_graphs:
            with torch.inference_mode():
                return self._run_siglip_vision_eager(pixel_values).float()
        max_bucket = max(self._siglip_graphs.keys())
        if n <= max_bucket:
            bucket = next(b for b in sorted(self._siglip_graphs.keys()) if b >= n)
            g, static_px, static_out = self._siglip_graphs[bucket]
            static_px[:n].copy_(pixel_values)
            if n < bucket:
                static_px[n:].zero_()
            g.replay()
            return static_out[:n].float().clone()
        chunks = []
        g, static_px, static_out = self._siglip_graphs[max_bucket]
        for start in range(0, n, max_bucket):
            chunk_n = min(start + max_bucket, n) - start
            static_px[:chunk_n].copy_(pixel_values[start : start + chunk_n])
            if chunk_n < max_bucket:
                static_px[chunk_n:].zero_()
            g.replay()
            chunks.append(static_out[:chunk_n].float().clone())
        return torch.cat(chunks, dim=0)

    def perceive_raw(
        self,
        observation_id: str,
        items: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
        torch = self._torch
        started = time.perf_counter()
        if self._fastsam_graphs:
            from ultralytics.utils import nms, ops

            rgb_arrays = [np.ascontiguousarray(rgb) for rgb, _ in items]
            same_shape = len({a.shape for a in rgb_arrays}) == 1
            with torch.inference_mode():
                rgb_gpu_list: list[Any] = []
                if same_shape:
                    rgb_u8_batch = torch.from_numpy(np.stack(rgb_arrays, axis=0)).to(
                        device=self.device, non_blocking=True
                    )
                    rgb_gpu_list = [rgb_u8_batch[b] for b in range(len(rgb_arrays))]
                    x_chw = (
                        rgb_u8_batch.permute(0, 3, 1, 2)
                        .contiguous()
                        .to(dtype=self._fastsam_dtype)
                        .mul_(1.0 / 255.0)
                    )
                    x_in = _letterbox_gpu(x_chw, self.image_size)
                    preds_all, protos_all = self._run_fastsam_batch(x_in)
                    dets_list = nms.non_max_suppression(
                        preds_all,
                        conf_thres=self.proposal_confidence,
                        iou_thres=0.9,
                        max_det=self.max_proposals,
                        nc=self._fastsam_nc,
                    )
                    protos_list = [protos_all[b] for b in range(len(rgb_arrays))]
                else:
                    dets_list, protos_list = [], []
                    for rgb_arr in rgb_arrays:
                        rgb_u8 = torch.from_numpy(rgb_arr).to(
                            device=self.device, non_blocking=True
                        )
                        rgb_gpu_list.append(rgb_u8)
                        x_chw = (
                            rgb_u8.permute(2, 0, 1)
                            .unsqueeze(0)
                            .contiguous()
                            .to(dtype=self._fastsam_dtype)
                            .mul_(1.0 / 255.0)
                        )
                        preds_one, protos_one = self._run_fastsam_batch(
                            _letterbox_gpu(x_chw, self.image_size)
                        )
                        dets_one = nms.non_max_suppression(
                            preds_one,
                            conf_thres=self.proposal_confidence,
                            iou_thres=0.9,
                            max_det=self.max_proposals,
                            nc=self._fastsam_nc,
                        )
                        dets_list.append(dets_one[0])
                        protos_list.append(protos_one[0])

                gpu_proposals: list[tuple[Any, Any, list[float]] | None] = []
                crop_batches: list[Any] = []
                for (rgb_arr, valid_depth), rgb_u8, det, proto in zip(
                    items, rgb_gpu_list, dets_list, protos_list, strict=True
                ):
                    if det is None or det.shape[0] == 0:
                        gpu_proposals.append(None)
                        continue
                    h, w = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
                    boxes = ops.scale_boxes(
                        (self.image_size, self.image_size), det[:, :4].clone(), (h, w)
                    )
                    raw_masks = ops.process_mask_native(
                        proto, det[:, 6:], boxes, (h, w)
                    )
                    raw_bool = raw_masks > 0
                    valid_depth_t = torch.from_numpy(
                        np.ascontiguousarray(valid_depth, dtype=bool)
                    ).to(device=self.device, non_blocking=True)
                    valid_bool = raw_bool & valid_depth_t.unsqueeze(0)
                    raw_areas = raw_bool.flatten(1).sum(dim=1)
                    valid_areas = valid_bool.flatten(1).sum(dim=1)
                    max_pixels = int(self.max_mask_area_ratio * h * w)
                    keep_idx = torch.nonzero(
                        (valid_areas >= self.min_mask_pixels)
                        & (raw_areas <= max_pixels),
                        as_tuple=False,
                    ).flatten()
                    if keep_idx.numel() == 0:
                        gpu_proposals.append(None)
                        continue
                    order = torch.argsort(det[keep_idx, 4], descending=True)
                    keep_idx = keep_idx[order]
                    raw_sel = raw_masks[keep_idx]
                    valid_sel = valid_bool[keep_idx]
                    scores_sel = det[keep_idx, 4]
                    if self.mask_nms_iou < 1.0 and raw_sel.shape[0] > 1:
                        nms_keep = _dedup_masks_gpu(raw_sel, self.mask_nms_iou)
                        raw_sel = raw_sel[nms_keep]
                        valid_sel = valid_sel[nms_keep]
                        scores_sel = scores_sel[nms_keep]
                    crop_batches.append(
                        _extract_crops_gpu(
                            rgb_u8,
                            raw_sel,
                            image_size=self._siglip_imgsz,
                            mean=self._image_mean,
                            std=self._image_std,
                            mean_t=self._image_mean_t,
                            std_t=self._image_std_t,
                            out_dtype=self._dtype,
                        )
                    )
                    sc_list = [float(s) for s in scores_sel.float().cpu().tolist()]
                    gpu_proposals.append((raw_sel, valid_sel, sc_list))

                if crop_batches:
                    pixels = torch.cat(crop_batches, dim=0)
                    feat = self._encode_crops_siglip(pixels)
                    norm = torch.nn.functional.normalize(feat.float(), dim=-1)
                    scores = (norm @ self.text_features.T).cpu().numpy()
                    ranked = rank_regions(
                        scores, self.labels, reject_margin=self.reject_margin
                    )
                else:
                    ranked = []

            # Filter and cap BEFORE any D2H mask transfer so rejected proposals
            # never pay D2H copy or CPU box/sector cost.
            per_frame_cg: list[list[dict[str, Any]]] = []
            offset = 0
            for item in gpu_proposals:
                if item is None:
                    per_frame_cg.append([])
                    continue
                raw_sel, valid_sel, sc_list = item
                kept_meta: list[tuple[int, float, str, dict[str, Any]]] = []
                for idx, score_det in enumerate(sc_list):
                    match_row = ranked[offset]
                    offset += 1
                    category = accepted_label(match_row, self.label_policy)
                    if not self.include_unknown and category == "unknown":
                        continue
                    kept_meta.append((idx, score_det, category, match_row))
                if 0 < self.max_regions_per_frame < len(kept_meta):
                    kept_meta.sort(
                        key=lambda row: (row[3]["cosine_margin"], row[1]),
                        reverse=True,
                    )
                    kept_meta = kept_meta[: self.max_regions_per_frame]
                if not kept_meta:
                    per_frame_cg.append([])
                    continue
                sel_idx = torch.tensor(
                    [row[0] for row in kept_meta],
                    device=self.device,
                    dtype=torch.int64,
                )
                raw_np = (raw_sel[sel_idx] > 0).cpu().numpy()
                valid_np = valid_sel[sel_idx].cpu().numpy()
                recognized_cg: list[dict[str, Any]] = []
                for out_idx, (_, score_det, category, match_row) in enumerate(
                    kept_meta
                ):
                    raw_mask = raw_np[out_idx]
                    valid_mask = valid_np[out_idx]
                    recognized_cg.append(
                        {
                            "score": score_det,
                            "valid_mask": valid_mask,
                            "box_xyxy": mask_to_box_xyxy(valid_mask),
                            "label": {
                                "region_id": f"r{out_idx}",
                                "category": category,
                                "description": category,
                                "kind": "unknown"
                                if category == "unknown"
                                else "object",
                            },
                            "matching": match_row,
                            "image_sector": image_sector(raw_mask),
                        }
                    )
                per_frame_cg.append(recognized_cg)

            elapsed = time.perf_counter() - started
            return per_frame_cg, {
                "observation_id": observation_id,
                "frontend_seconds": elapsed,
                "num_frames": len(items),
                "fastsam_cudagraph_active": bool(self._fastsam_graphs),
                "siglip_cudagraph_active": bool(self._siglip_graphs),
            }
        else:
            predict_kwargs: dict[str, Any] = {
                "imgsz": self.image_size,
                "conf": self.proposal_confidence,
                "device": self.device,
                "retina_masks": True,
                "verbose": False,
                "save": False,
                "iou": 0.9,
                "max_det": self.max_proposals,
                "batch": len(items),
            }
            if self.device.startswith("cuda"):
                predict_kwargs["half"] = True
            results = self.detector.predict(
                [rgb[..., ::-1].copy() for rgb, _ in items],
                **predict_kwargs,
            )
            proposals = []
            for (rgb, valid_depth), result in zip(items, results, strict=True):
                masks = (
                    result.masks.data.cpu().numpy().astype(bool)
                    if result.masks is not None
                    else []
                )
                boxes = (
                    result.boxes.data.cpu().numpy() if result.boxes is not None else []
                )
                kept: list[tuple[np.ndarray, float, np.ndarray]] = []
                for mask, box in zip(masks, boxes, strict=True):
                    valid = mask & valid_depth
                    if int(valid.sum()) < self.min_mask_pixels:
                        continue
                    kept.append((mask, float(box[4]), valid))
                proposals.append(
                    _select_masks(kept, self.max_mask_area_ratio, self.mask_nms_iou)
                )

            crops = [
                crop
                for (rgb, _), kept in zip(items, proposals, strict=True)
                for crop in region_crops(
                    rgb, [m for m, _, _ in kept], style="masked_gray"
                )
            ]
            if crops:
                with torch.inference_mode():
                    proc_kwargs: dict[str, Any] = {
                        "images": crops,
                        "return_tensors": "pt",
                    }
                    if self.device.startswith("cuda"):
                        proc_kwargs["device"] = self.device
                    pixels = self.processor.image_processor(**proc_kwargs)[
                        "pixel_values"
                    ].to(self.device, dtype=self._dtype)
                    feat = self._encode_crops_siglip(pixels)
                    norm = torch.nn.functional.normalize(feat.float(), dim=-1)
                    scores = (norm @ self.text_features.T).cpu().numpy()
                    ranked = rank_regions(
                        scores, self.labels, reject_margin=self.reject_margin
                    )
            else:
                ranked = []

        per_frame: list[list[dict[str, Any]]] = []
        offset = 0
        for kept in proposals:
            recognized: list[dict[str, Any]] = []
            for idx, (mask, score_det, valid) in enumerate(kept):
                match_row = ranked[offset]
                offset += 1
                category = accepted_label(match_row, self.label_policy)
                recognized.append(
                    {
                        "score": score_det,
                        "valid_mask": valid,
                        "box_xyxy": mask_to_box_xyxy(valid),
                        "label": {
                            "region_id": f"r{idx}",
                            "category": category,
                            "description": category,
                            "kind": "unknown" if category == "unknown" else "object",
                        },
                        "matching": match_row,
                        "image_sector": image_sector(mask),
                    }
                )
            per_frame.append(
                filter_and_cap_regions(
                    recognized,
                    include_unknown=self.include_unknown,
                    max_regions_per_frame=self.max_regions_per_frame,
                )
            )

        elapsed = time.perf_counter() - started
        return per_frame, {
            "observation_id": observation_id,
            "frontend_seconds": elapsed,
            "num_frames": len(items),
            "fastsam_cudagraph_active": bool(self._fastsam_graphs),
            "siglip_cudagraph_active": bool(self._siglip_graphs),
        }


_PyTorchRegionFrontend = PyTorchRegionFrontend
