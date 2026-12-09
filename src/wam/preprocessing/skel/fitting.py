"""Fit the geometric SKEL branch, shape, pose and root translation to a body22 recording."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from skel.skel_model import SKEL

from .body import PARENTS
from .kinematics import SKELKinematics

SOURCE_POINTS = np.asarray([0, 1, 2, 4, 5, 7, 8, 16, 17, 18, 19, 20, 21])
SKEL_POINTS = np.asarray([0, 6, 1, 7, 2, 8, 3, 20, 15, 21, 16, 23, 18])
SOURCE_ARM = np.asarray([16, 18, 20, 17, 19, 21])
SKEL_ARM = np.asarray([20, 21, 23, 15, 16, 18])
ROTATION_MAP = [0, 2, 5, 8, 8, 11, 1, 4, 7, 7, 10, 3, 6, 15, 14, 17, 19, 19, 21, 13, 16, 18, 18, 20]


def proper_alignment(x, y):
    u, _, vt = np.linalg.svd(x.T @ y)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return (u @ vt).T


def initialize_skel_material_frames(skel, basis, target_global, device):
    """Sequential axis-aware initialization; exact 3DOF, projected 1/2DOF.

    This uses actual joint axis definitions and is only an optimizer seed. It
    does not assume all source joint rotations are realizable by SKEL.
    """
    n = len(target_global)
    result = np.zeros((n, 46), dtype=np.float32)
    global_actual = []
    cursor = 0
    parents = [-1, *skel.parent.detach().cpu().tolist()]
    c = basis.detach().cpu().numpy()[0]
    for j, joint in enumerate(skel.joints_dict):
        dof = int(joint.nb_dof)
        parent = np.broadcast_to(np.eye(3), (n, 3, 3)) if j == 0 else global_actual[parents[j]]
        desired = c[j].T @ (parent.transpose(0, 2, 1) @ target_global[:, j]) @ c[j]
        if dof in (2, 3):
            axes = joint.axis.detach().cpu().numpy() * joint.axis_flip.detach().cpu().numpy().reshape(-1, 1)
            indices = np.argmax(np.abs(axes), axis=1)
            if len(set(indices)) != dof:
                raise ValueError("Noncanonical multi-axis joint")
            signs = axes[np.arange(dof), indices]
            if not np.allclose(axes, np.eye(3)[indices] * signs[:, None]):
                raise ValueError("Oblique multi-axis joint")
            complete = list(indices) + [i for i in range(3) if i not in indices]
            angles = (
                Rotation.from_matrix(desired).as_euler("".join("xyz"[i] for i in complete))[:, :dof] / signs
            )
        elif dof == 1:
            with torch.no_grad():
                small = joint.q_to_rot(torch.full((1, 1), 0.01, device=device)).detach().cpu().numpy()[0]
            axis = Rotation.from_matrix(small).as_rotvec() / 0.01
            magnitude = np.linalg.norm(axis)
            axis /= magnitude
            skew = np.stack(
                [
                    desired[:, 2, 1] - desired[:, 1, 2],
                    desired[:, 0, 2] - desired[:, 2, 0],
                    desired[:, 1, 0] - desired[:, 0, 1],
                ],
                axis=-1,
            )
            sine = skew @ axis
            cosine = np.trace(desired, axis1=-2, axis2=-1) - np.einsum("i,tij,j->t", axis, desired, axis)
            angles = (np.arctan2(sine, cosine) / magnitude)[:, None]
        else:
            raise ValueError(f"Unsupported initialization DOFs: {dof}")
        angles = np.unwrap(angles, axis=0)
        result[:, cursor : cursor + dof] = angles
        with torch.no_grad():
            actual = joint.q_to_rot(torch.as_tensor(angles, dtype=torch.float32, device=device)).cpu().numpy()
        if dof == 3 and np.max(np.abs(actual - desired)) > 2e-5:
            raise ValueError(f"Joint {j} Euler initialization mismatch")
        global_actual.append(parent @ c[j] @ actual @ c[j].T)
        cursor += dof
    if cursor != 46 or not np.isfinite(result).all():
        raise ValueError("Invalid initialized SKEL parameters")
    return result


def calibrate_direct_shape(model, native, ridge=1e-4, iterations=40, *, allow_missing_lower_bones=False):
    """Fit SKEL's own shape and rest axes to native fixed-bone observations."""
    reg = model.J_regressor_osim.detach().cpu().numpy().astype(np.float64)
    template = model.skin_template_v.detach().cpu().numpy().astype(np.float64)
    shapedirs = model.shapedirs.detach().cpu().numpy().astype(np.float64)
    base = reg @ template
    basis = np.einsum("jv,vck->jck", reg, shapedirs)
    rest_native = np.zeros((22, 3))
    for j in range(1, 22):
        rest_native[j] = rest_native[PARENTS[j]] + native["native_parent_frame_bone_offsets_m"][j]
    points = base[SKEL_POINTS] - base[0]
    dirs = basis[SKEL_POINTS] - basis[0]
    target = rest_native[SOURCE_POINTS]
    observed = np.isfinite(target).all(-1)
    if not observed.all():
        missing = SOURCE_POINTS[~observed]
        if not allow_missing_lower_bones or not set(missing).issubset({1, 2, 4, 5, 7, 8}):
            raise ValueError("Unobserved calibration landmarks outside explicit lower-body policy")
        if not np.asarray(native["body_joint_valid"])[:, missing].any():
            points = points[observed]
            dirs = dirs[observed]
            target = target[observed]
        else:
            raise ValueError("Missing rest calibration despite admitted lower-body observations")
    design = dirs.reshape(-1, 10)
    beta = np.zeros(10)
    for _ in range(iterations):
        shaped = points + np.einsum("jck,k->jc", dirs, beta)
        c = proper_alignment(shaped, target)
        beta = np.linalg.lstsq(
            np.concatenate([design, np.sqrt(ridge) * np.eye(10)]),
            np.concatenate([(target @ c - points).reshape(-1), np.zeros(10)]),
            rcond=None,
        )[0]
    shaped = points + np.einsum("jck,k->jc", dirs, beta)
    c = proper_alignment(shaped, target)
    residual = np.linalg.norm(shaped @ c.T - target, axis=-1)
    return beta, c, float(np.sqrt(np.mean(residual**2)))


def model_rest_frames(model, beta):
    """SKEL's shaped anatomical rest points and material-to-bone frames."""
    shaped = model.skin_template_v[None] + torch.einsum("vck,bk->bvc", model.shapedirs, beta)
    rest = torch.einsum("jv,bvc->bjc", model.J_regressor_osim, shaped)
    offsets = rest.clone()
    offsets[:, 1:] = rest[:, 1:] - rest[:, model.parent]
    rk = model.compute_bone_orientation(rest, offsets)
    basis = rk @ model.apose_rel_transfo[None, :, :3, :3].transpose(-1, -2)
    return rest, rk, basis


def fit_batch(native, initial_q, alignment, rest, rest_orientation, fk, adam_steps, lbfgs_steps):
    """Optimize one batch with the production loss and learning-rate schedule."""
    device = rest.device

    def tensor(value):
        return torch.as_tensor(value, device=device, dtype=torch.float32)

    q = torch.nn.Parameter(tensor(initial_q))  # (T, 46)
    xyz = native["world_joint_positions_m"]
    translations = torch.nn.Parameter(tensor(xyz[:, 0]) - rest[:, 0])  # (T, 3)
    target = tensor(xyz)
    valid = native["body_joint_valid"]
    rotations = native["world_from_joint_rotation"]
    points_mask = tensor(valid[:, SOURCE_POINTS])
    arms_mask = tensor(valid[:, SOURCE_ARM])
    wrists_mask = tensor(valid[:, [20, 21]])
    shoulder_source, shoulder_skel = [13, 16, 14, 17], [19, 20, 14, 15]
    shoulder_mask = tensor(valid[:, shoulder_source])
    target_wrists = tensor(rotations[:, [20, 21]] @ alignment)
    target_shoulders = tensor(rotations[:, shoulder_source] @ alignment)
    dt = np.diff(native["timestamp_ns"].astype(np.float64)) * 1e-9
    if not np.all(dt > 0):
        raise ValueError("Body timestamps must increase")
    adjacent = tensor((valid[1:, 20:22] & valid[:-1, 20:22] & (dt[:, None] < 0.05)).all(-1))

    def observed_mean(values, mask):
        return (values * mask).sum() / mask.sum().clamp_min(1)

    def objective():
        fit = fk(q, translations)
        wrists = fit.joints_ori[:, [23, 18]] @ rest_orientation[:, [23, 18]].transpose(-1, -2)
        shoulders = fit.joints_ori[:, shoulder_skel] @ rest_orientation[:, shoulder_skel].transpose(-1, -2)
        body = observed_mean(
            (fit.joints[:, SKEL_POINTS] - target[:, SOURCE_POINTS]).square().sum(-1), points_mask
        )
        arms = observed_mean((fit.joints[:, SKEL_ARM] - target[:, SOURCE_ARM]).square().sum(-1), arms_mask)
        wrist_rot = observed_mean((wrists - target_wrists).square().mean((-1, -2)), wrists_mask)
        shoulder_rot = observed_mean((shoulders - target_shoulders).square().mean((-1, -2)), shoulder_mask)
        smooth = observed_mean((q[1:, 3:] - q[:-1, 3:]).square().mean(-1), adjacent)
        return (
            body
            + arms
            + 0.02 * wrist_rot
            + 0.01 * shoulder_rot
            + 1e-5 * smooth
            + 1e-7 * q[:, 3:].square().mean()
        )

    parameters = [q, translations]
    adam = torch.optim.Adam(parameters, lr=0.03)
    for step in range(adam_steps):
        if step and step in {int(adam_steps * 0.6), int(adam_steps * 0.85)}:
            adam.param_groups[0]["lr"] *= 0.3
        adam.zero_grad(set_to_none=True)
        objective().backward()
        adam.step()

    if lbfgs_steps:
        polish = torch.optim.LBFGS(
            parameters,
            lr=1.0,
            max_iter=lbfgs_steps,
            max_eval=2 * lbfgs_steps,
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
            history_size=20,
            line_search_fn="strong_wolfe",
        )

        def closure():
            polish.zero_grad(set_to_none=True)
            loss = objective() * len(q)
            loss.backward()
            return loss

        polish.step(closure)

    with torch.no_grad():
        fitted = fk(q, translations)
        if not (torch.isfinite(q).all() and torch.isfinite(translations).all()):
            raise ValueError("Nonfinite SKEL fit")
        positions = fitted.joints.cpu().numpy()[:, SKEL_POINTS]
        errors = np.linalg.norm(positions - xyz[:, SOURCE_POINTS], axis=-1)
        wrists = fitted.joints_ori[:, [23, 18]] @ rest_orientation[:, [23, 18]].transpose(-1, -2)
        predicted = wrists.cpu().numpy() @ alignment.T
        relative = predicted.swapaxes(-2, -1) @ rotations[:, [20, 21]]
        angles = np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()).reshape(-1, 2)
    return (
        q.detach().cpu().numpy(),
        translations.detach().cpu().numpy(),
        errors.astype("float32"),
        angles.astype("float32"),
    )


def fit_recording(
    native,
    model_dir,
    *,
    allow_missing_lower_bones,
    device="cuda:0",
    batch_frames=4096,
    adam_steps=800,
    lbfgs_steps=200,
):
    """Share rest calibration and unwrapped initialization across all frame batches."""
    from .labels import fit_quality_mask

    if batch_frames < 1 or adam_steps < 1 or lbfgs_steps < 0:
        raise ValueError("Invalid batch size or optimizer iteration count")
    branches = {}
    for branch in ("male", "female"):
        model = SKEL(gender=branch, model_path=str(model_dir)).to(device).requires_grad_(False)
        branches[branch] = calibrate_direct_shape(
            model, native, allow_missing_lower_bones=allow_missing_lower_bones
        )
        del model
    branch = min(branches, key=lambda name: branches[name][2])
    beta_np, alignment, _ = branches[branch]
    model = SKEL(gender=branch, model_path=str(model_dir)).to(device).requires_grad_(False)
    beta = torch.as_tensor(beta_np[None], dtype=torch.float32, device=device)
    with torch.no_grad():
        rest, rest_orientation, basis = model_rest_frames(model, beta)
    fk = SKELKinematics(model, beta)
    initial_q = initialize_skel_material_frames(
        model, basis, native["world_from_joint_rotation"][:, ROTATION_MAP] @ alignment, device
    )
    batches = []
    for start in range(0, len(initial_q), batch_frames):
        end = start + batch_frames
        batch = {
            key: native[key][start:end]
            for key in (
                "world_joint_positions_m",
                "world_from_joint_rotation",
                "body_joint_valid",
                "timestamp_ns",
            )
        }
        batches.append(
            fit_batch(
                batch, initial_q[start:end], alignment, rest, rest_orientation, fk, adam_steps, lbfgs_steps
            )
        )
    q, trans, errors, wrist_errors = [np.concatenate(parts) for parts in zip(*batches)]
    fit = {
        "q": q,
        "trans": trans,
        "betas": beta.cpu().numpy(),
        "model_branch": np.asarray(branch),
        "native_rest_from_skel_rest": alignment,
        "source_frame_index": native["source_frame_index"],
        "timestamp_ns": native["timestamp_ns"],
        "body_joint_valid": native["body_joint_valid"],
        "arm7_left_right": np.stack([q[:, 39:46], q[:, 29:36]], axis=1),  # (T, left/right, 7)
        "raw_joint_position_error_m": errors,
        "wrist_orientation_error_deg_left_right": wrist_errors,
        "fitted_frame": np.ones(len(q), dtype=bool),
    }
    fit["joint_quality_valid"], _ = fit_quality_mask(fit)
    return fit
