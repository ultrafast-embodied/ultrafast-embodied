"""Complete-image adapter over the upstream RTX FP8 / NVFP4 frontends."""
import torch
from backbone import build_complete_backbone


class CompleteVisual:
    # Never silently take the old 18-layer/unfused fallback.
    _run_kernel_backbone_fp8 = build_complete_backbone
    _run_kernel_backbone_fp8_fused = build_complete_backbone

    def _load_calibration_cache(self):
        # Do not reuse an aux-era calibration from another layout/input recipe.
        return None

    def _save_calibration_cache(self, *args):
        # This experiment must not overwrite the user's upstream cache.
        pass

    def _prepare_complete_visual(self, buf, keep, layout, vit_h, llm_h,
                                 visual_indices, gemm, kernels):
        from flash_rt.frontends.torch._groot_n17_fusion import fast_pos_embed_interpolate
        from flash_rt.frontends.torch.groot_n17_thor_fp8 import GrootN17TorchFrontendThorFP8

        rows = self._S_vit
        pixels = buf(rows, 1536)
        pixels.copy_(self.input_pixels.to(self.device, dtype=torch.float16))
        self.input_pixels = pixels
        patch_w = keep(self._patch_embed_w.reshape(1024, 1536).t().contiguous())
        pos = keep(fast_pos_embed_interpolate(
            self._vit_pos_embed, layout['grid_thw'].tolist(), device=self.device))
        text = keep(torch.nn.functional.embedding(
            self.input_ids.to(self.device), self._embed_tokens_w).reshape(self.Se, 2048))

        # Same FP16 GEMMs and elementwise kernels as FlashRT's Thor full-vision path.
        # No Thor-specific attention kernel is used here.
        GrootN17TorchFrontendThorFP8._load_merger_fp16(self)
        norm = buf(rows, 1024)
        hidden = buf(rows // 4, 4096)
        images = buf(rows // 4, 2048)

        def begin(stream):
            gemm.fp16_nn(pixels.data_ptr(), patch_w.data_ptr(), vit_h.data_ptr(),
                         rows, 1024, 1536, stream)
            kernels.add_bias_fp16(vit_h.data_ptr(), self._patch_embed_b.data_ptr(),
                                  rows, 1024, stream)
            kernels.residual_add_fp16(vit_h.data_ptr(), pos.data_ptr(), rows * 1024, stream)
            # LLM modifies its residual buffer, so restore text on every replay.
            llm_h.copy_(text)

        def finish(stream):
            kernels.layer_norm_fp16(vit_h.data_ptr(), self._merger_norm_w.data_ptr(),
                                    self._merger_norm_b.data_ptr(), norm.data_ptr(),
                                    rows, 1024, 1e-6, stream)
            gemm.fp16_nn(norm.data_ptr(), self._mg_fc1_w.data_ptr(), hidden.data_ptr(),
                         rows // 4, 4096, 4096, stream)
            kernels.add_bias_fp16(hidden.data_ptr(), self._mg_fc1_b.data_ptr(), rows // 4, 4096, stream)
            kernels.gelu_inplace_fp16(hidden.data_ptr(), rows // 4 * 4096, stream)
            gemm.fp16_nn(hidden.data_ptr(), self._mg_fc2_w.data_ptr(), images.data_ptr(),
                         rows // 4, 2048, 4096, stream)
            kernels.add_bias_fp16(images.data_ptr(), self._mg_fc2_b.data_ptr(), rows // 4, 2048, stream)
            llm_h.index_copy_(0, visual_indices, images)

        return begin, finish

    def replay_pixels(self, pixels):
        self.input_pixels.copy_(pixels.to(self.device, dtype=torch.float16).reshape_as(self.input_pixels))
        self._kbb_graph.replay()
        self._backbone_features = self._kbb_vlsa_h.unsqueeze(0)


def make_frontend(checkpoint, recipe, embodiment_tag='oxe_droid_relative_eef_relative_joint'):
    from flash_rt.frontends.torch.groot_n17_rtx_fp8 import GrootN17TorchFrontendRtxFP8
    from flash_rt.frontends.torch.groot_n17_rtx_fp4 import GrootN17TorchFrontendRtxFP4
    base = {'fp8': GrootN17TorchFrontendRtxFP8, 'nvfp4': GrootN17TorchFrontendRtxFP4}[recipe]
    cls = type('Complete' + base.__name__, (CompleteVisual, base), {})
    return cls(checkpoint, num_views=2,
               embodiment_tag=embodiment_tag)
