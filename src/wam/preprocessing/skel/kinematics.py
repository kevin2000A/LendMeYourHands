"""Fixed-shape joint-only evaluation of the upstream SKEL kinematics.

Uses SKEL's original joint axes, scapula and spine functions. Matches
skel_model.SKEL.forward joint outputs; omits skin/skeleton vertex evaluation.
Shape is fixed at construction; gradients are supported for q and translation.
"""

from typing import NamedTuple

import torch
from skel.joints_def import curve_torch_3d, left_scapula, right_scapula
from skel.osim_rot import CustomJoint, PinJoint, WalkerKnee
from skel.utils import axis_angle_to_matrix, euler_angles_to_matrix, matmul_chain


class KinematicsOutput(NamedTuple):
    """Shaped rest joints, posed joints and their global orientations."""

    joints: torch.Tensor
    joints_ori: torch.Tensor
    joints_tpose: torch.Tensor


class SKELKinematics(torch.nn.Module):
    def __init__(self, model, beta):
        super().__init__()
        if beta.shape != (1, 10) or beta.requires_grad:
            raise ValueError("Requires fixed beta of shape(1,10)")
        self.parents = [-1, *model.parent.detach().cpu().tolist()]
        self.joint_dofs = [int(j.nb_dof) for j in model.joints_dict]
        axes = []
        for joint in model.joints_dict:
            if isinstance(joint, CustomJoint):
                axes.append(joint.axis * joint.axis_flip.reshape(-1, 1))
            elif isinstance(joint, WalkerKnee):
                axes.append(beta.new_tensor([[0.0, 0.0, -1.0]]))
            elif isinstance(joint, PinJoint):
                matrix = euler_angles_to_matrix(joint.parent_frame_ori, "XYZ")
                axes.append((matrix @ beta.new_tensor([0.0, 0.0, 1.0]))[None])
            else:
                raise TypeError(f"Unsupported upstream joint: {type(joint).__name__}")
        with torch.no_grad():
            shaped = model.skin_template_v[None] + torch.matmul(
                model.shapedirs.view(-1, 10)[None], beta[:, :, None]
            ).view(1, -1, 3)
            rest = torch.einsum("bik,ji->bjk", shaped, model.J_regressor_osim)
            offsets = rest.clone()
            offsets[:, 1:] = rest[:, 1:] - rest[:, model.parent]
            rk = model.compute_bone_orientation(rest, offsets)
        self.register_buffer("rest", rest)
        self.register_buffer("offsets", offsets)
        self.register_buffer("rk", rk)
        self.register_buffer("ra", model.apose_rel_transfo[None, :, :3, :3].detach().clone())
        self.register_buffer("axes", torch.cat(axes).detach().clone())
        if self.axes.shape != (46, 3):
            raise ValueError("Unexpected SKEL axis count")

    def forward(self, q, trans):
        if q.ndim != 2 or q.shape[1] != 46 or trans.shape != (len(q), 3):
            raise ValueError("Expected q(B,46), trans(B,3)")
        if q.device != self.rest.device or q.dtype != self.rest.dtype:
            raise ValueError("Model/input dtype or device mismatch")
        b = len(q)
        # Evaluate all46 elementary axis rotations in one call, without GPU
        # scalar→Python conversions inside the repeated forward.
        elementary = axis_angle_to_matrix((q[:, :, None] * self.axes[None]).reshape(-1, 3)).reshape(
            b, 46, 3, 3
        )
        rp = []
        cursor = 0
        for dofs in self.joint_dofs:
            rotation = elementary[:, cursor]
            for d in range(1, dofs):
                rotation = elementary[:, cursor + d] @ rotation
            rp.append(rotation)
            cursor += dofs
        rp = torch.stack(rp, dim=1)  # (B,24,3,3).
        rotation = matmul_chain([self.rk, self.ra.transpose(-1, -2), rp, self.ra, self.rk.transpose(-1, -2)])
        rest = self.rest.expand(b, -1, -1)
        translation = self.offsets.expand(b, -1, -1).clone()  # (B,24,3).
        zero = torch.zeros_like(q[:, 0])
        width = (rest[:, 19] - rest[:, 14]).norm(dim=-1)
        height = (rest[:, 12] - rest[:, 11]).norm(dim=-1)
        translation[:, 14] += right_scapula(q[:, 26], q[:, 27], q[:, 28], width, height) - right_scapula(
            zero, zero, zero, width, height
        )
        translation[:, 19] += left_scapula(q[:, 36], q[:, 37], q[:, 38], width, height) - left_scapula(
            zero, zero, zero, width, height
        )
        ones = torch.ones_like(zero)
        for j, parent, index in [(11, 0, 17), (12, 11, 20), (13, 12, 23)]:
            length = (rest[:, j, 1] - rest[:, parent, 1]).abs()
            shift = curve_torch_3d(q[:, index], q[:, index + 1], ones, length) - curve_torch_3d(
                zero, zero, ones, length
            )
            translation[:, j] += shift.squeeze(-1)
        local = torch.cat([rotation, translation[:, :, :, None]], dim=-1)
        bottom = q.new_tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 1, 4).expand(b, 24, 1, 4)
        local = torch.cat([local, bottom], dim=2)  # (B,24,4,4).
        global_transform = [local[:, 0]]
        for j in range(1, 24):
            global_transform.append(global_transform[self.parents[j]] @ local[:, j])
        global_transform = torch.stack(global_transform, dim=1)
        return KinematicsOutput(
            joints=global_transform[:, :, :3, 3] + trans[:, None],
            joints_ori=global_transform[:, :, :3, :3] @ self.rk,
            joints_tpose=rest,
        )
