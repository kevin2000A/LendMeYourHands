import torch
import torch.distributed as dist
import torch.nn.functional as F

from wam.model.modules.codecs import video_latent_codec as video_codec
from wam.model.modules.conditioning.frame_attention import (
    build_frame_memory_attention_mask,
)
from wam.model.modules.conditioning.input_builder import build_wam_inputs
from wam.model.modules.understanding.sequence_conditioning import build_frame_vlm_pack


def _distributed_sum_detached(
    local_values: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Sum non-differentiable loss statistics across data-parallel ranks."""
    global_values = local_values.detach().clone()
    if not dist.is_available() or not dist.is_initialized():
        return global_values, 1
    dist.all_reduce(global_values, op=dist.ReduceOp.SUM)
    return global_values, dist.get_world_size()


def _distributed_masked_mean(
    element: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    valid_float = valid.to(device=element.device, dtype=element.dtype)
    local_numerator = (element * valid_float).sum()
    local_denominator = valid_float.sum()
    global_stats, world_size = _distributed_sum_detached(
        torch.stack((local_numerator, local_denominator))
    )
    global_numerator, global_denominator = global_stats.unbind()
    global_denominator = global_denominator.clamp(min=1.0)
    # DDP averages rank gradients, so each local differentiable contribution
    # needs a world-size factor. Keep the returned scalar globally identical.
    backward_loss = world_size * local_numerator / global_denominator
    global_loss = global_numerator / global_denominator
    return backward_loss + (global_loss - backward_loss.detach())


def _frame_future_delta_loss(
    *,
    pred_future_delta: torch.Tensor,
    target_future_delta: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    # (B, S, P) -> (B, S), where P is the predicted latent patch width.
    element = F.mse_loss(
        pred_future_delta.float(),
        target_future_delta.float(),
        reduction="none",
    ).mean(dim=2)
    return _distributed_masked_mean(element, valid)


def _frame_semantic_future_loss(
    *,
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    # (B, S, C) -> (B, S).
    cosine = F.cosine_similarity(
        student_hidden.float(),
        teacher_hidden.float(),
        dim=-1,
        eps=1.0e-6,
    )
    return _distributed_masked_mean(1.0 - cosine, valid)


def _encode_single_memory_frame(
    model,
    inputs: dict,
    *,
    name: str,
    tiled: bool,
    deduplicate_identical_batch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not getattr(model, "memory_video_enabled", True):
        reference = inputs["input_latents"]
        return reference[:, :, :0], torch.zeros((reference.shape[0], 0), device=reference.device, dtype=torch.bool)
    cached_latents = inputs.get(f"{name}_latents")
    if cached_latents is not None:
        if not isinstance(cached_latents, torch.Tensor) or cached_latents.ndim != 5:
            raise ValueError(
                f"{name}_latents must be [B,C,1,H,W], got "
                f"{type(cached_latents)} "
                f"{getattr(cached_latents, 'shape', None)}."
            )
        if int(cached_latents.shape[2]) != 1:
            raise ValueError(
                f"{name}_latents must contain one frame, got "
                f"{tuple(cached_latents.shape)}."
            )
        pad = inputs.get(f"{name}_is_pad")
        if pad is None:
            pad = torch.zeros(
                (int(cached_latents.shape[0]), 1),
                dtype=torch.bool,
                device=model.device,
            )
        return cached_latents, pad[:, :1].to(
            device=model.device, dtype=torch.bool
        )

    video = inputs.get(name)
    if video is None:
        raise ValueError(f"Frame-memory training requires {name}.")
    num_frames = int(video.shape[2] if video.ndim == 5 else video.shape[3])
    if num_frames != 1:
        raise ValueError(
            f"{name} must contain exactly one RGB frame, got {num_frames}."
        )
    batch_size = int(video.shape[0])
    encode_video = video
    video_layout = inputs.get("video_layout")
    video_view_names = inputs.get("video_view_names")
    expand_batch = False
    layouts = video_codec.normalize_video_layouts(video_layout, batch_size)
    view_names = video_codec.normalize_video_metadata(
        video_view_names, batch_size, default=""
    )
    metadata_is_identical = len(set(layouts)) == 1 and len(set(view_names)) == 1
    if (
        deduplicate_identical_batch
        and batch_size > 1
        and metadata_is_identical
        and torch.equal(video, video[:1].expand_as(video))
    ):
        encode_video = video[:1]
        video_layout = layouts[0]
        video_view_names = view_names[0]
        expand_batch = True

    latents = video_codec.encode_video_latents(
        model,
        encode_video,
        tiled=tiled,
        video_layout=video_layout,
        video_view_names=video_view_names,
    )
    if expand_batch:
        # Restore the baseline contiguous [B,C,T,H,W] layout so every
        # downstream kernel sees exactly the same shape and strides.
        latents = latents.expand(batch_size, -1, -1, -1, -1).contiguous()
    if int(latents.shape[2]) != 1:
        raise ValueError(
            f"{name} must encode to one latent frame, got {tuple(latents.shape)}."
        )
    pad = inputs.get(f"{name}_is_pad")
    if pad is None:
        pad = torch.zeros(
            (int(latents.shape[0]), 1), dtype=torch.bool, device=model.device
        )
    return latents, pad[:, :1].to(device=model.device, dtype=torch.bool)


def _latent_and_token_spatial_valid_masks(
    pixel_valid_mask: torch.Tensor | None,
    *,
    latents: torch.Tensor,
    patch_size: tuple[int, int, int],
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Project a canvas-pixel validity mask onto VAE and DiT grids."""
    if pixel_valid_mask is None:
        return None, None
    if pixel_valid_mask.ndim != 3:
        raise ValueError(
            "video_spatial_valid_mask must be [B,H,W], got "
            f"{tuple(pixel_valid_mask.shape)}"
        )
    batch_size = int(latents.shape[0])
    if int(pixel_valid_mask.shape[0]) != batch_size:
        raise ValueError(
            "video_spatial_valid_mask batch mismatch: "
            f"{tuple(pixel_valid_mask.shape)} vs latents {tuple(latents.shape)}"
        )

    latent_h, latent_w = map(int, latents.shape[-2:])
    latent_fraction = F.adaptive_avg_pool2d(
        pixel_valid_mask.to(device=latents.device, dtype=torch.float32).unsqueeze(1),
        output_size=(latent_h, latent_w),
    ).squeeze(1)
    # A latent cell is valid only when its complete source region is valid.
    latent_valid = latent_fraction >= (1.0 - 1.0e-6)

    patch_h = int(patch_size[1])
    patch_w = int(patch_size[2])
    if latent_h % patch_h != 0 or latent_w % patch_w != 0:
        raise ValueError(
            "Latent spatial mask cannot align to DiT patches: "
            f"latent=({latent_h},{latent_w}) patch=({patch_h},{patch_w})"
        )
    token_fraction = F.avg_pool2d(
        latent_valid.to(dtype=torch.float32).unsqueeze(1),
        kernel_size=(patch_h, patch_w),
        stride=(patch_h, patch_w),
    ).squeeze(1)
    token_valid = (token_fraction >= (1.0 - 1.0e-6)).reshape(batch_size, -1)
    return latent_valid, token_valid


def _frame_video_loss(
    model,
    *,
    pred_video: torch.Tensor,
    target_video: torch.Tensor,
    image_is_pad: torch.Tensor | None,
    latent_spatial_valid_mask: torch.Tensor | None,
    timestep: torch.Tensor,
) -> torch.Tensor:
    element = F.mse_loss(
        pred_video.float(), target_video.float(), reduction="none"
    )
    valid = torch.ones_like(element, dtype=torch.bool)
    if latent_spatial_valid_mask is not None:
        expected = (int(pred_video.shape[0]), *map(int, pred_video.shape[-2:]))
        if tuple(latent_spatial_valid_mask.shape) != expected:
            raise ValueError(
                "Video latent spatial loss-mask shape mismatch: "
                f"{tuple(latent_spatial_valid_mask.shape)} vs {expected}"
            )
        # (B, H, W) -> (B, 1, 1, H, W).
        valid &= latent_spatial_valid_mask[:, None, None]
    if image_is_pad is not None:
        temporal_factor = int(model.vae.temporal_downsample_factor)
        tail_pad = image_is_pad[:, 1:]
        if int(tail_pad.shape[1]) % temporal_factor != 0:
            raise ValueError(
                "Future video padding cannot be aligned to VAE latent frames: "
                f"future_frames={int(tail_pad.shape[1])}, factor={temporal_factor}."
            )
        latent_pad = tail_pad.reshape(
            int(tail_pad.shape[0]), -1, temporal_factor
        ).all(dim=2)
        expected = (int(element.shape[0]), int(element.shape[2]))
        if tuple(latent_pad.shape) != expected:
            raise ValueError(
                "Future video loss-mask shape mismatch: "
                f"{tuple(latent_pad.shape)} vs {expected}."
            )
        # (B, T) -> (B, 1, T, 1, 1).
        valid &= ~latent_pad[:, None, :, None, None]
    weight = model.train_video_scheduler.training_weight(timestep).to(
        device=element.device, dtype=element.dtype
    ).reshape(-1)
    weighted_element = element * weight[:, None, None, None, None]
    return _distributed_masked_mean(weighted_element, valid)


def _frame_action_loss(
    model,
    *,
    pred_action: torch.Tensor,
    target_action: torch.Tensor,
    action_is_pad: torch.Tensor | None,
    action_dim_is_pad: torch.Tensor | None,
    timestep: torch.Tensor,
    action_mask: torch.Tensor | None = None,
    action_dim_loss_weight: torch.Tensor | None = None,
    action_loss_weighted_valid_cells: torch.Tensor | None = None,
) -> torch.Tensor:
    raw_element = F.mse_loss(
        pred_action.float(), target_action.float(), reduction="none"
    )
    element = raw_element
    if action_dim_loss_weight is not None:
        # Per-sample canonical dimension weights: (B, D) -> (B, 1, D).
        element = element * action_dim_loss_weight.unsqueeze(1)
    valid = torch.ones_like(element, dtype=torch.bool)
    if action_mask is not None:
        valid &= action_mask
    if action_is_pad is not None:
        valid &= ~action_is_pad.unsqueeze(-1)
    if action_dim_is_pad is not None:
        valid &= ~action_dim_is_pad.unsqueeze(1)
    valid_float = valid.to(device=element.device, dtype=element.dtype)
    per_sample = (element * valid_float).sum(dim=(1, 2)) / valid_float.sum(
        dim=(1, 2)
    ).clamp(min=1.0)
    weight = model.train_action_scheduler.training_weight(timestep).to(
        device=per_sample.device, dtype=per_sample.dtype
    ).reshape(-1)
    if action_loss_weighted_valid_cells is None:
        policy = torch.zeros_like(per_sample, dtype=torch.bool)
    else:
        policy = action_loss_weighted_valid_cells.to(
            device=per_sample.device, dtype=torch.bool
        ).reshape(-1)
        if int(policy.numel()) != int(per_sample.shape[0]):
            raise ValueError(
                "action_loss_weighted_valid_cells batch mismatch: "
                f"{tuple(policy.shape)} vs {tuple(per_sample.shape)}"
            )
    legacy = ~policy
    legacy_sum = (per_sample[legacy] * weight[legacy]).sum()
    legacy_count = legacy.sum().to(per_sample.dtype)

    cell_weight = valid_float
    if action_dim_loss_weight is not None:
        cell_weight = cell_weight * action_dim_loss_weight.unsqueeze(1)
    ego_weight = cell_weight[policy]
    ego_denominator = ego_weight.sum()
    ego_valid_samples = (
        ego_weight.sum(dim=(1, 2)) > 0
    ).sum().to(per_sample.dtype)
    ego_numerator = (
        raw_element[policy]
        * ego_weight
        * weight[policy, None, None]
    ).sum()

    global_stats, world_size = _distributed_sum_detached(
        torch.stack(
            (
                legacy_sum,
                ego_numerator,
                ego_denominator,
                legacy_count,
                ego_valid_samples,
            )
        )
    )
    (
        global_legacy_sum,
        global_ego_numerator,
        global_ego_denominator,
        global_legacy_count,
        global_ego_valid_samples,
    ) = global_stats.unbind()
    global_ego_denominator = global_ego_denominator.clamp(min=1.0e-12)
    global_total_count = (
        global_legacy_count + global_ego_valid_samples
    ).clamp(min=1.0)
    local_objective_sum = legacy_sum + (
        ego_numerator
        * global_ego_valid_samples
        / global_ego_denominator
    )
    # Preserve legacy-per-sample versus Ego-per-cell mixing while making the
    # resulting gradient equal to one globally materialized batch.
    backward_loss = world_size * local_objective_sum / global_total_count
    global_loss = (
        global_legacy_sum
        + global_ego_numerator
        * global_ego_valid_samples
        / global_ego_denominator
    ) / global_total_count
    return backward_loss + (global_loss - backward_loss.detach())


frame_action_loss = _frame_action_loss

# Canonical80 SKEL arm7 joint slots (left 0:7, right 40:47).
JOINT_SLOTS = (slice(0, 7), slice(40, 47))


def canonical_joint_dims(width: int, device) -> torch.Tensor:
    if int(width) != 80:
        raise ValueError(f"A separate joint loss requires the canonical80 action layout, got {width}.")
    joint = torch.zeros(int(width), dtype=torch.bool, device=device)
    for dims in JOINT_SLOTS:
        joint[dims] = True
    return joint


def _frame_joint_loss(
    model,
    *,
    pred_action: torch.Tensor,
    target_action: torch.Tensor,
    action_is_pad: torch.Tensor | None,
    action_dim_is_pad: torch.Tensor | None,
    timestep: torch.Tensor,
    action_mask: torch.Tensor | None,
    action_dim_loss_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Global valid-cell mean over the joint slots only (B,H,80 -> scalar).

    Independent of any sample's legacy/weighted action policy, so samples
    without joint labels never enter the denominator.
    """
    joint = canonical_joint_dims(pred_action.shape[-1], pred_action.device)
    if action_dim_loss_weight is not None and not bool(
        (action_dim_loss_weight[:, joint] == 1).all()
    ):
        raise ValueError("Joint slots must keep unit dimension loss weights.")
    element = F.mse_loss(pred_action.float(), target_action.float(), reduction="none")
    weight = model.train_action_scheduler.training_weight(timestep).to(
        device=element.device, dtype=element.dtype
    ).reshape(-1)
    valid = joint.view(1, 1, -1).expand_as(element).clone()
    if action_mask is not None:
        valid &= action_mask
    if action_is_pad is not None:
        valid &= ~action_is_pad.unsqueeze(-1)
    if action_dim_is_pad is not None:
        valid &= ~action_dim_is_pad.unsqueeze(1)
    return _distributed_masked_mean(element * weight[:, None, None], valid)


def frame_training_loss(model, sample, tiled: bool = False):
    """FastWAM-style one-window joint video/action objective.

    Each sample contains a clean anchor frame, one previous-decision recent
    frame, and one current/future window. Only the future latent frames and
    action horizon are denoised.
    """
    inputs = build_wam_inputs(model, sample, tiled=tiled)
    input_latents = inputs["input_latents"]
    if input_latents is None:
        raise ValueError("Frame training requires encoded window latents.")
    anchor_latents, anchor_pad = _encode_single_memory_frame(
        model,
        inputs,
        name="memory_video_anchor",
        tiled=tiled,
        deduplicate_identical_batch=bool(
            getattr(model, "deduplicate_identical_anchor_batch", True)
        ),
    )
    recent_latents, recent_pad = _encode_single_memory_frame(
        model, inputs, name="memory_video_recent", tiled=tiled
    )
    latent_spatial_valid_mask, spatial_token_valid_mask = (
        _latent_and_token_spatial_valid_masks(
            inputs.get("video_spatial_valid_mask"),
            latents=input_latents,
            patch_size=tuple(int(v) for v in model.video_expert.patch_size),
        )
    )
    if latent_spatial_valid_mask is not None:
        latent_valid = latent_spatial_valid_mask[:, None, None]
        input_latents = input_latents.masked_fill(~latent_valid, 0.0)
        anchor_latents = anchor_latents.masked_fill(~latent_valid, 0.0)
        recent_latents = recent_latents.masked_fill(~latent_valid, 0.0)
    vlm_pack = build_frame_vlm_pack(model, inputs=inputs)

    batch_size = int(input_latents.shape[0])
    num_condition_frames = 1 + int(anchor_latents.shape[2]) + int(recent_latents.shape[2])
    action = inputs["action"]
    action_mask = inputs.get("action_mask")
    action_dim_loss_weight = inputs.get("action_dim_loss_weight")
    action_loss_weighted_valid_cells = inputs.get(
        "action_loss_weighted_valid_cells"
    )
    action_is_pad = inputs.get("action_is_pad")
    action_dim_is_pad = inputs.get("action_dim_is_pad")
    video_context = inputs["context"]
    video_context_mask = inputs["context_mask"]
    action_context = video_context
    action_context_mask = video_context_mask
    if model.understanding_enabled:
        action_context = vlm_pack["vlm_context"].to(
            device=model.device, dtype=model.torch_dtype
        )
        action_context_mask = vlm_pack["vlm_mask"].to(
            device=model.device, dtype=torch.bool
        )

    noise_video = torch.randn_like(input_latents)
    if latent_spatial_valid_mask is not None:
        noise_video = noise_video.masked_fill(
            ~latent_spatial_valid_mask[:, None, None], 0.0
        )
    timestep_video = model.train_video_scheduler.sample_training_t(
        batch_size=batch_size,
        device=model.device,
        dtype=input_latents.dtype,
    )
    semantic_active = torch.zeros(
        (batch_size,), dtype=torch.bool, device=model.device
    )
    if model.semantic_future_alignment_enabled:
        semantic_active = timestep_video.float() <= (
            model.semantic_future_max_sigma
            * float(model.train_video_scheduler.num_train_timesteps)
        )
    noisy_window = model.train_video_scheduler.add_noise(
        input_latents, noise_video, timestep_video
    )
    target_window = model.train_video_scheduler.training_target(
        input_latents, noise_video, timestep_video
    )
    if latent_spatial_valid_mask is not None:
        latent_valid = latent_spatial_valid_mask[:, None, None]
        noisy_window = noisy_window.masked_fill(~latent_valid, 0.0)
        target_window = target_window.masked_fill(~latent_valid, 0.0)
    noisy_window[:, :, :1] = input_latents[:, :, :1]
    video_latents = torch.cat(
        [anchor_latents, recent_latents, noisy_window], dim=2
    )
    future_latent_frames = int(input_latents.shape[2]) - 1
    if model.future_delta_enabled:
        patch_size = tuple(int(v) for v in model.video_expert.patch_size)
        patch_h = int(patch_size[1])
        patch_w = int(patch_size[2])
        future_delta = input_latents[:, :, 1:] - input_latents[:, :, :-1]
        delta_batch, delta_channels, delta_frames, delta_h, delta_w = (
            future_delta.shape
        )
        future_delta_target = F.unfold(
            future_delta.permute(0, 2, 1, 3, 4).reshape(
                delta_batch * delta_frames,
                delta_channels,
                delta_h,
                delta_w,
            ),
            kernel_size=(patch_h, patch_w),
            stride=(patch_h, patch_w),
        ).transpose(1, 2).reshape(
            delta_batch,
            -1,
            delta_channels * patch_h * patch_w,
        ).contiguous()
    video_frame_timesteps = torch.cat(
        [
            torch.zeros(
                (batch_size, num_condition_frames - 1),
                device=model.device,
                dtype=timestep_video.dtype,
            ),
            timestep_video[:, None].expand(batch_size, future_latent_frames),
        ],
        dim=1,
    )

    action_valid = torch.ones_like(action, dtype=torch.bool)
    if action_mask is not None:
        action_valid &= action_mask
    if action_is_pad is not None:
        action_valid &= ~action_is_pad.unsqueeze(-1)
    if action_dim_is_pad is not None:
        action_valid &= ~action_dim_is_pad.unsqueeze(1)
    action = action.masked_fill(~action_valid, 0.0)
    noise_action = torch.randn_like(action).masked_fill(~action_valid, 0.0)
    timestep_action = model.train_action_scheduler.sample_training_t(
        batch_size=batch_size,
        device=model.device,
        dtype=action.dtype,
    )
    noisy_action = model.train_action_scheduler.add_noise(
        action, noise_action, timestep_action
    ).masked_fill(~action_valid, 0.0)
    target_action = model.train_action_scheduler.training_target(
        action, noise_action, timestep_action
    ).masked_fill(~action_valid, 0.0)

    video_pre = model.video_expert.pre_dit(
        x=video_latents,
        timestep=video_frame_timesteps,
        context=video_context,
        context_mask=video_context_mask,
        action=action if model.video_expert.action_conditioned else None,
        fuse_vae_embedding_in_latents=inputs[
            "fuse_vae_embedding_in_latents"
        ],
    )
    if model.future_delta_enabled:
        model.video_expert.append_future_delta_queries(
            video_pre,
            current_frame_index=num_condition_frames - 1,
        )
    action_pre = model.action_expert.pre_dit(
        action_tokens=noisy_action,
        timestep=timestep_action,
        context=action_context,
        context_mask=action_context_mask,
        state=inputs.get("current_proprio"),
    )

    video_tokens = video_pre["tokens"]
    action_tokens = action_pre["tokens"]
    tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
    num_future_delta_tokens = int(
        video_pre["meta"].get("num_future_delta_tokens", 0)
    )
    video_spatial_query_mask = None
    if spatial_token_valid_mask is not None:
        if int(spatial_token_valid_mask.shape[1]) != tokens_per_frame:
            raise ValueError(
                "Spatial token mask does not match tokens_per_frame: "
                f"{tuple(spatial_token_valid_mask.shape)} vs {tokens_per_frame}"
            )
        num_real_video_frames = int(video_pre["meta"]["grid_size"][0])
        video_spatial_query_mask = spatial_token_valid_mask.repeat(
            1, num_real_video_frames
        )
        if num_future_delta_tokens:
            if num_future_delta_tokens != tokens_per_frame:
                raise ValueError(
                    "Future-delta spatial mask expects one token map, got "
                    f"{num_future_delta_tokens} vs {tokens_per_frame}"
                )
            video_spatial_query_mask = torch.cat(
                [video_spatial_query_mask, spatial_token_valid_mask], dim=1
            )
    attention_mask = build_frame_memory_attention_mask(
        video_seq_len=int(video_tokens.shape[1]),
        action_seq_len=int(action_tokens.shape[1]),
        video_tokens_per_frame=tokens_per_frame,
        num_condition_frames=num_condition_frames,
        device=video_tokens.device,
        num_future_delta_tokens=num_future_delta_tokens,
        num_anchor_condition_frames=int(anchor_latents.shape[2]),
    )

    image_is_pad = inputs.get("image_is_pad")
    if image_is_pad is None:
        current_pad = torch.zeros(
            (batch_size, 1), dtype=torch.bool, device=model.device
        )
        future_latent_pad = torch.zeros(
            (batch_size, future_latent_frames),
            dtype=torch.bool,
            device=model.device,
        )
    else:
        current_pad = image_is_pad[:, :1]
        temporal_factor = int(model.vae.temporal_downsample_factor)
        future_latent_pad = image_is_pad[:, 1:].reshape(
            batch_size, -1, temporal_factor
        ).all(dim=2)
    video_frame_valid = ~torch.cat(
        [anchor_pad, recent_pad, current_pad, future_latent_pad], dim=1
    )
    video_key_mask = video_frame_valid.repeat_interleave(
        tokens_per_frame, dim=1
    )
    if num_future_delta_tokens:
        video_key_mask = torch.cat(
            [
                video_key_mask,
                torch.ones(
                    (batch_size, num_future_delta_tokens),
                    dtype=torch.bool,
                    device=video_key_mask.device,
                ),
            ],
            dim=1,
        )
    if video_spatial_query_mask is not None:
        if tuple(video_spatial_query_mask.shape) != tuple(video_key_mask.shape):
            raise ValueError(
                "Video spatial attention-mask shape mismatch: "
                f"{tuple(video_spatial_query_mask.shape)} vs "
                f"{tuple(video_key_mask.shape)}"
            )
        video_key_mask &= video_spatial_query_mask
    camera_ray = getattr(model.video_expert, "camera_ray", None)
    if camera_ray is not None:
        from wam.model.modules.conditioning.camera_ray import EgoRayPatchify
        if not EgoRayPatchify.has_geometry(sample):
            raise ValueError("camera_conditioning is enabled but the batch carries no camera geometry.")
        # Added once after patch embedding, before the first block (exactly zero for a static camera).
        camera_delta, camera_mask = camera_ray.build_delta(
            sample, latent_hw=tuple(int(v) for v in input_latents.shape[-2:]),
            num_window_latents=int(input_latents.shape[2]), frame_valid=video_frame_valid,
        )
        video_tokens = camera_ray(video_tokens, camera_delta, camera_mask)
    camera_prope = getattr(model, "camera_prope", None)
    video_geometry = None
    if camera_prope is not None:
        if not camera_prope.has_geometry(sample):
            raise ValueError("camera_conditioning is enabled but the batch carries no camera geometry.")
        # Applied inside every MoT attention; None when no sample in the batch has a moving, calibrated camera.
        video_geometry = camera_prope.build(
            sample, latent_hw=tuple(int(v) for v in input_latents.shape[-2:]),
            num_window_latents=int(input_latents.shape[2]), frame_valid=video_frame_valid,
        )
    if camera_ray is None and camera_prope is None and any(key.startswith("camera_pose") for key in sample):
        raise ValueError("Batch carries camera geometry but camera_conditioning is disabled.")
    if action_mask is not None:
        action_step_key_mask = action_valid.any(dim=-1)
    else:
        action_step_key_mask = (
            torch.ones(
                action.shape[:2], dtype=torch.bool, device=action_tokens.device
            )
            if action_is_pad is None
            else ~action_is_pad
        )
    action_key_mask = action_step_key_mask
    if getattr(model.action_expert, "state_position", "context") == "sequence":
        action_key_mask = torch.cat([action_key_mask, torch.ones((batch_size, 1), device=action_key_mask.device, dtype=torch.bool)], dim=1)
    action_context_payload = {
        "context": action_pre["context"],
        "mask": action_pre["context_mask"],
    }

    semantic_capture_layers = None
    if model.semantic_future_alignment_enabled:
        semantic_capture_layers = {
            "video": {
                model.semantic_future_student_layer,
                model.semantic_future_teacher_layer,
            },
        }

    video_context_attention_mask = video_pre["context_mask"]
    if video_spatial_query_mask is not None:
        if video_context_attention_mask.ndim == 3:
            video_context_attention_mask = (
                video_context_attention_mask
                & video_spatial_query_mask[:, :, None]
            )
        elif video_context_attention_mask.ndim == 4:
            video_context_attention_mask = (
                video_context_attention_mask
                & video_spatial_query_mask[:, None, :, None]
            )
        else:
            raise ValueError(
                "Video context mask must be [B,S,L] or [B,1,S,L], got "
                f"{tuple(video_context_attention_mask.shape)}"
            )

    mot_output = model.mot(
        embeds_all={"video": video_tokens, "action": action_tokens},
        attention_mask=attention_mask,
        freqs_all={
            "video": video_pre["freqs"],
            "action": action_pre["freqs"],
        },
        context_all={
            "video": {
                "context": video_pre["context"],
                "mask": video_context_attention_mask,
            },
            "action": action_context_payload,
        },
        t_mod_all={
            "video": video_pre["t_mod"],
            "action": action_pre["t_mod"],
        },
        key_masks_all={
            "video": video_key_mask,
            "action": action_key_mask,
        },
        query_masks_all=(
            {"video": video_spatial_query_mask}
            if video_spatial_query_mask is not None
            else None
        ),
        capture_layers=semantic_capture_layers,
        **({"video_geometry": video_geometry} if video_geometry is not None else {}),
    )
    if model.semantic_future_alignment_enabled:
        tokens_out, semantic_states = mot_output
    else:
        tokens_out = mot_output

    pred_video_all = model.video_expert.post_dit(
        tokens_out["video"], video_pre
    )
    pred_video = pred_video_all[:, :, num_condition_frames:]
    target_video = target_window[:, :, 1:]
    pred_action = model.action_expert.post_dit(
        tokens_out["action"], action_pre
    )
    loss_video = _frame_video_loss(
        model,
        pred_video=pred_video,
        target_video=target_video,
        image_is_pad=image_is_pad,
        latent_spatial_valid_mask=latent_spatial_valid_mask,
        timestep=timestep_video,
    )
    eef_action_mask = action_mask
    if model.loss_lambda_joint > 0:
        # loss_action keeps EEF+gripper with their own denominator, exactly as
        # a run without joint labels; joints get loss_joint below.
        joint = canonical_joint_dims(pred_action.shape[-1], pred_action.device)
        eef_action_mask = (
            torch.ones_like(pred_action, dtype=torch.bool) if action_mask is None else action_mask
        ) & ~joint.view(1, 1, -1)
    loss_action = _frame_action_loss(
        model,
        pred_action=pred_action,
        target_action=target_action,
        action_is_pad=action_is_pad,
        action_dim_is_pad=action_dim_is_pad,
        timestep=timestep_action,
        action_mask=eef_action_mask,
        action_dim_loss_weight=action_dim_loss_weight,
        action_loss_weighted_valid_cells=action_loss_weighted_valid_cells,
    )
    loss_joint = None
    if model.loss_lambda_joint > 0:
        loss_joint = _frame_joint_loss(
            model,
            pred_action=pred_action,
            target_action=target_action,
            action_is_pad=action_is_pad,
            action_dim_is_pad=action_dim_is_pad,
            timestep=timestep_action,
            action_mask=action_mask,
            action_dim_loss_weight=action_dim_loss_weight,
        )
    loss_future_delta = loss_action.new_zeros(())
    if model.future_delta_enabled:
        pred_future_delta = model.video_expert.predict_future_delta(
            tokens_out["video"],
            video_pre,
        )
        future_delta_valid = (~future_latent_pad)[:, :, None].expand(
            -1, -1, tokens_per_frame
        )
        if spatial_token_valid_mask is not None:
            future_delta_valid = (
                future_delta_valid & spatial_token_valid_mask[:, None, :]
            )
        future_delta_valid = future_delta_valid.reshape(
            batch_size, -1
        )
        loss_future_delta = _frame_future_delta_loss(
            pred_future_delta=pred_future_delta,
            target_future_delta=future_delta_target,
            valid=future_delta_valid,
        )

    loss_semantic_future = loss_action.new_zeros(())
    if model.semantic_future_alignment_enabled:
        student_hidden_all = semantic_states["video"][
            model.semantic_future_student_layer
        ]
        teacher_hidden_all = semantic_states["video"][
            model.semantic_future_teacher_layer
        ]
        future_start = (
            num_condition_frames + future_latent_frames - 1
        ) * tokens_per_frame
        future_end = future_start + tokens_per_frame
        teacher_hidden = teacher_hidden_all[
            :, future_start:future_end
        ].detach()
        delta_start = int(video_pre["meta"]["real_video_seq_len"])
        delta_end = delta_start + num_future_delta_tokens
        student_hidden = student_hidden_all[:, delta_start:delta_end]
        semantic_valid = (
            semantic_active & ~future_latent_pad[:, -1]
        )[:, None]
        if spatial_token_valid_mask is not None:
            semantic_valid = semantic_valid & spatial_token_valid_mask
        else:
            semantic_valid = semantic_valid.expand(
                -1, int(student_hidden.shape[1])
            )
        loss_semantic_future = _frame_semantic_future_loss(
            student_hidden=student_hidden,
            teacher_hidden=teacher_hidden,
            valid=semantic_valid,
        )

    loss_total = (
        model.loss_lambda_video * loss_video
        + model.loss_lambda_action * loss_action
        + model.loss_lambda_future_delta * loss_future_delta
        + model.loss_lambda_semantic_future * loss_semantic_future
    )
    if loss_joint is not None:
        loss_total = loss_total + model.loss_lambda_joint * loss_joint
    loss_dict = {
        "loss_video": model.loss_lambda_video * loss_video.detach(),
        "loss_action": model.loss_lambda_action * loss_action.detach(),
        "loss_future_delta": model.loss_lambda_future_delta
        * loss_future_delta.detach(),
        "loss_semantic_future": model.loss_lambda_semantic_future
        * loss_semantic_future.detach(),
    }
    if loss_joint is not None:
        loss_dict["loss_joint"] = model.loss_lambda_joint * loss_joint.detach()
    return loss_total, loss_dict
