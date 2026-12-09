from typing import Any

from omegaconf import DictConfig, OmegaConf


def _select(cfg: DictConfig | dict[str, Any], path: str, default: Any = None) -> Any:
    if isinstance(cfg, DictConfig):
        return OmegaConf.select(cfg, path, default=default)
    current: Any = cfg
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def _positive_int(value: Any, path: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"`{path}` must be positive, got {parsed}.")
    return parsed


def _dataset_sampling_value(
    cfg: DictConfig | dict[str, Any],
    key: str,
    default: Any = None,
) -> Any:
    direct = _select(cfg, f"data.train.{key}", None)
    if direct is not None:
        return direct
    dataset_config = _select(cfg, "data.train.dataset_config", None)
    if not dataset_config:
        return default
    loaded = OmegaConf.load(str(dataset_config))
    return OmegaConf.select(loaded, f"sampling.{key}", default=default)


def validate_training_config(cfg: DictConfig | dict[str, Any]) -> None:
    """Fail fast on the frame-window WAM training contract."""
    if bool(_select(cfg, "model.memory.enabled", False)):
        raise ValueError(
            "Persistent model memory has been removed; set model.memory.enabled=false."
        )

    num_frames = _positive_int(
        _select(cfg, "data.train.num_frames"),
        "data.train.num_frames",
    )
    action_horizon = int(
        _select(cfg, "data.train.action_size", num_frames - 1) or num_frames - 1
    )
    if action_horizon != num_frames - 1:
        raise ValueError(
            "Frame training requires one action per RGB-window transition: "
            f"got num_frames={num_frames}, action_horizon={action_horizon}."
        )

    anchor_frames = int(
        _select(cfg, "model.memory.video.num_anchor_frames", 0) or 0
    )
    recent_frames = int(
        _select(cfg, "model.memory.video.num_recent_frames", 0) or 0
    )
    data_anchor_frames = int(
        _dataset_sampling_value(cfg, "memory_video_anchor_size", 0) or 0
    )
    recent_offset = int(
        _dataset_sampling_value(cfg, "memory_recent_frame_offset", 0) or 0
    )
    if bool(_select(cfg, "model.memory.video.enabled", True)):
        if (anchor_frames, recent_frames, data_anchor_frames) != (1, 1, 1):
            raise ValueError(
                "Frame conditioning requires one model anchor, one model recent, "
                f"and one dataset anchor; got {(anchor_frames, recent_frames, data_anchor_frames)}."
            )
        if recent_offset != action_horizon:
            raise ValueError(
                "The recent frame must be the previous decision observation: "
                f"offset={recent_offset}, action_horizon={action_horizon}."
            )
    elif (anchor_frames, recent_frames) != (0, 0):
        raise ValueError("Disabled video memory requires zero model anchor/recent frames.")

    sampling_ratio = _positive_int(
        _dataset_sampling_value(cfg, "action_video_freq_ratio", 4),
        "data.train.action_video_freq_ratio",
    )
    if action_horizon % sampling_ratio != 0:
        raise ValueError(
            "Action horizon must be divisible by action_video_freq_ratio: "
            f"horizon={action_horizon}, ratio={sampling_ratio}."
        )
    sampled_video_frames = action_horizon // sampling_ratio + 1
    if sampled_video_frames % 4 != 1:
        raise ValueError(
            "The sampled RGB window must satisfy T % 4 == 1 for the Wan VAE: "
            f"horizon={action_horizon}, ratio={sampling_ratio}, "
            f"sampled_frames={sampled_video_frames}."
        )

    _positive_int(
        _select(cfg, "model.mot_checkpoint_layer_stride", 1),
        "model.mot_checkpoint_layer_stride",
    )
    num_mot_layers = int(_select(cfg, "model.video_dit_config.num_layers"))
    checkpoint_extra_layers = list(
        _select(cfg, "model.mot_checkpoint_extra_layers", []) or []
    )
    invalid_extra_layers = sorted(
        {
            int(layer_idx)
            for layer_idx in checkpoint_extra_layers
            if int(layer_idx) < 0 or int(layer_idx) >= num_mot_layers
        }
    )
    if invalid_extra_layers:
        raise ValueError(
            "`model.mot_checkpoint_extra_layers` must contain valid zero-based "
            f"indices for {num_mot_layers} layers, got {invalid_extra_layers}."
        )
    if str(_select(cfg, "model.mot_attention_backend", "flex")).lower() != "flex":
        raise ValueError("Frame WAM currently requires model.mot_attention_backend=flex.")
    mot_compile_mode = str(
        _select(cfg, "model.mot_compile_mode", "off") or "off"
    ).strip().lower()
    if mot_compile_mode not in {"off", "default", "reduce-overhead"}:
        raise ValueError(
            "model.mot_compile_mode must be one of "
            f"('off', 'default', 'reduce-overhead'), got {mot_compile_mode!r}."
        )
    if mot_compile_mode != "off" and bool(
        _select(cfg, "model.mot_checkpoint_mixed_attn", True)
    ):
        raise ValueError(
            "model.mot_compile_mode requires "
            "model.mot_checkpoint_mixed_attn=false for the initial validation."
        )
    mot_compile_gradient_checkpointing = bool(
        _select(cfg, "model.mot_compile_gradient_checkpointing", False)
    )
    if mot_compile_gradient_checkpointing and mot_compile_mode == "off":
        raise ValueError(
            "model.mot_compile_gradient_checkpointing=true requires "
            "model.mot_compile_mode to be 'default' or 'reduce-overhead'."
        )
    mot_compile_action_context_pad_to = int(
        _select(cfg, "model.mot_compile_action_context_pad_to", 640)
    )
    if mot_compile_action_context_pad_to < 0:
        raise ValueError(
            "model.mot_compile_action_context_pad_to must be non-negative."
        )
    if (
        mot_compile_mode != "off"
        and bool(_select(cfg, "model.understanding.enabled", False))
        and mot_compile_action_context_pad_to == 0
    ):
        raise ValueError(
            "Compiled MoT with understanding enabled requires a positive "
            "model.mot_compile_action_context_pad_to to prevent recompilation "
            "for variable VLM sequence lengths."
        )
    for field in ("num_layers", "num_heads", "attn_head_dim"):
        video_value = int(_select(cfg, f"model.video_dit_config.{field}"))
        action_value = int(_select(cfg, f"model.action_dit_config.{field}"))
        if video_value != action_value:
            raise ValueError(
                f"MoT video/action {field} must match, got "
                f"video={video_value}, action={action_value}."
            )

    if bool(_select(cfg, "model.future_delta.enabled", False)):
        future_delta_num_tokens = _select(
            cfg, "model.future_delta.num_tokens", None
        )
        if future_delta_num_tokens is not None:
            _positive_int(
                future_delta_num_tokens, "model.future_delta.num_tokens"
            )
        else:
            layout = str(
                _select(cfg, "data.train.concat_multi_camera", "single") or "single"
            ).lower()
            num_cameras = int(
                _select(cfg, "data.train.processor.num_output_cameras", 1) or 1
            )
            expected_views = num_cameras if layout == "latent_horizontal" else 1
            configured_views = _positive_int(
                _select(cfg, "model.future_delta.num_views", 1),
                "model.future_delta.num_views",
            )
            if configured_views != expected_views:
                raise ValueError(
                    "Future Delta queries must match the post-layout video raster: "
                    f"layout={layout!r} expects num_views={expected_views}, "
                    f"got {configured_views}."
                )
        future_delta_weight = float(
            _select(cfg, "model.future_delta.loss_weight", 0.5)
        )
        if future_delta_weight < 0.0:
            raise ValueError(
                "model.future_delta.loss_weight must be non-negative."
            )

    if bool(_select(cfg, "model.understanding.enabled", False)):
        if not str(_select(cfg, "model.understanding.vlm_model_path", "")):
            raise ValueError(
                "model.understanding.vlm_model_path is required when understanding is enabled."
            )
        vlm_batch_size = int(
            _select(cfg, "model.understanding.vlm_batch_size", 0) or 0
        )
        if vlm_batch_size < 0:
            raise ValueError(
                f"model.understanding.vlm_batch_size must be >= 0, got {vlm_batch_size}."
            )
        if bool(_select(cfg, "model.understanding.train_vlm", False)):
            vlm_learning_rate = float(
                _select(cfg, "vlm_learning_rate", 5.0e-5)
            )
            if not 0.0 < vlm_learning_rate <= 5.0e-5:
                raise ValueError(
                    "Trainable VLM learning rate must be in (0, 5e-5], "
                    f"got {vlm_learning_rate}."
                )
