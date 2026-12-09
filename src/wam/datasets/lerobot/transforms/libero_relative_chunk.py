"""Reversible LIBERO command chunks relative to their start in world axes.

Translation integrates scaled OSC commands. Rotation composes their world-frame
increments (left multiplication); it must not sum rotation vectors. These are
command-relative trajectories, not reconstructed future observed EE poses.
"""
import torch
from wam.datasets.frozen_ego_action import rotation_exp, rotation_log

class LiberoRelativeChunkTransform:
    def __init__(self, action_key='default', translation_scale=0.05, rotation_scale=0.5):
        self.action_key=action_key
        self.translation_scale=float(translation_scale)
        self.rotation_scale=float(rotation_scale)
        if self.translation_scale<=0 or self.rotation_scale<=0:
            raise ValueError('OSC scales must be positive')

    def encode(self, action):
        # (..., H, 7): delta world translation, delta axis-angle, absolute grip.
        if action.ndim<2 or action.shape[-1]!=7 or not torch.isfinite(action).all():
            raise ValueError('Expected finite (..., H, 7) LIBERO actions')
        position=torch.cumsum(action[..., :3]*self.translation_scale,dim=-2)
        increments=rotation_exp(action[..., 3:6]*self.rotation_scale)
        orientation=torch.eye(3,dtype=action.dtype,device=action.device).expand(*action.shape[:-2],3,3)
        rotations=[]
        for k in range(action.shape[-2]):
            orientation=increments[...,k,:,:]@orientation
            rotations.append(rotation_log(orientation))
        return torch.cat((position,torch.stack(rotations,dim=-2),action[...,6:7]),dim=-1)

    def decode(self, action):
        if action.ndim<2 or action.shape[-1]!=7 or not torch.isfinite(action).all():
            raise ValueError('Expected finite (..., H, 7) relative actions')
        position=action[..., :3]
        previous=torch.cat((torch.zeros_like(position[...,:1,:]),position[...,:-1,:]),dim=-2)
        orientations=rotation_exp(action[...,3:6])
        identity=torch.eye(3,dtype=action.dtype,device=action.device).expand(*action.shape[:-2],1,3,3)
        prev_orientation=torch.cat((identity,orientations[...,:-1,:,:]),dim=-3)
        delta_rotation=rotation_log(orientations@prev_orientation.transpose(-1,-2))
        return torch.cat(((position-previous)/self.translation_scale,delta_rotation/self.rotation_scale,action[...,6:7]),dim=-1)

    def forward(self,batch):
        if 'action' in batch:
            action=batch['action'][self.action_key]
            if 'action_is_pad' in batch:
                action=action.clone()
                mask=torch.as_tensor(batch['action_is_pad'],device=action.device,dtype=torch.bool)
                action[...,:6]=action[...,:6].masked_fill(mask[...,None],0)
            batch['action'][self.action_key]=self.encode(action)
        return batch

    def backward(self,batch):
        if 'action' in batch:
            batch['action'][self.action_key]=self.decode(batch['action'][self.action_key])
        return batch
