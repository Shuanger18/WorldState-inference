import re

from safetensors.torch import load_file

from worldstate import plugin


_ATTENTION_KEY = re.compile(
    r"(\.attn\.)sana\d+_(bucket_bank|erase_delta|write_delta|decay_delta)(?=\.)"
)


def _model_weights(path):
    """Map versioned attention keys to the model's module names."""
    weights = {}
    for key, tensor in load_file(str(path), device="cpu").items():
        name = _ATTENTION_KEY.sub(r"\1\2", key)
        if name in weights:
            raise ValueError(f"Duplicate model parameter: {name}")
        weights[name] = tensor
    return weights


def build_pipeline(runtime, config, weights, *, device, refiner_root=None):
    class WorldStatePipeline(runtime.SanaWMPipeline):
        def _build_model(self, model_path):
            config = self.config
            latent_size = config.model.image_size // config.vae.vae_stride[-1]
            kwargs = runtime.model_video_camctrl_init_config(config, latent_size=latent_size)
            model = runtime.build_model(
                config.model.model,
                use_fp32_attention=config.model.get("fp32_attention", False),
                **kwargs,
            ).to(device=self.device, dtype=self.weight_dtype)

            if plugin.enable(model) != 15:
                raise RuntimeError("Expected 15 converted GDN attention blocks")
            model.load_state_dict(_model_weights(model_path), strict=True)
            self.model = model.eval().requires_grad_(False)

    if refiner_root is None:
        return WorldStatePipeline(config, str(weights), device=device, refiner=None)
    settings = runtime.RefinerSettings(
        root=str(refiner_root), gemma_root=str(refiner_root / "text_encoder"),
        sink_size=1, seed=42, block_size=None, kv_max_frames=11,
    )
    return WorldStatePipeline(config, str(weights), device=device, refiner=settings,
                              offload_refiner=True)
