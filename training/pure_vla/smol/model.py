"""Adapt the native SmolVLA flow expert to UR12e motors and paired current/goal views."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def paired_images(current, goal, size):
    """Produce wrist, left, right. Each square contains the current view above its goal."""
    if current.shape != goal.shape or tuple(current.shape[1:]) != (3,54,96,3):
        raise ValueError("Expected matched Bx3x54x96x3 current and goal RGB")
    pairs = torch.cat((current, goal), dim=2).flatten(0,1).permute(0,3,1,2).float()
    pairs = F.pad(pairs, (6,6,0,0))
    pairs = F.interpolate(pairs, (size,size), mode="bilinear", align_corners=False)
    pairs = pairs / 127.5 - 1
    return list(pairs.reshape(len(current),3,3,size,size).unbind(1))


def normalized_commands(actions):
    return torch.cat([actions[...,:6] / .05, 2*actions[...,6:7]-1],dim=-1)


def physical_commands(actions):
    return torch.cat([.05*actions[...,:6].clamp(-1,1), ((actions[...,6:7]+1)*.5).clamp(0,1)],dim=-1)


def seven_inputs(module, args):
    # Discard the upstream embodiment's 25 latent motor coordinates on every denoising step.
    value = args[0]
    return (F.pad(value[...,:7],(0,value.shape[-1]-7)),)


class SmolUR(nn.Module):
    def __init__(self, policy, state_mean, state_std, device):
        super().__init__()
        self.core = policy.model
        self.device = torch.device(device)
        self.core.config.chunk_size = 6
        self.core.config.n_action_steps = 6
        self.core.config.num_steps = 4
        self.core.config.use_cache = True
        self.tokenizer = self.core.vlm_with_expert.processor.tokenizer
        cfg = self.core.vlm_with_expert.config
        self.image_size = int(cfg.vision_config.patch_size * cfg.scale_factor * 6)
        self.register_buffer("state_mean", torch.as_tensor(state_mean,dtype=torch.float32,device=self.device))
        self.register_buffer("state_std", torch.as_tensor(state_std,dtype=torch.float32,device=self.device))
        gen = torch.Generator(device="cpu").manual_seed(63171)
        eps = torch.zeros((1,6,self.core.config.max_action_dim))
        eps[:,:,:7] = torch.randn((1,6,7),generator=gen)
        self.register_buffer("initial_noise",eps.to(self.device),persistent=False)
        self.core.action_in_proj.register_forward_pre_hook(seven_inputs)

    def configure_trainable(self):
        self.core.requires_grad_(False)
        expert = self.core.vlm_with_expert.lm_expert
        modules = [*expert.layers[-4:], expert.norm, self.core.vlm_with_expert.get_vlm_model().connector,
                   self.core.state_proj,self.core.action_in_proj,self.core.action_out_proj,
                   self.core.action_time_mlp_in,self.core.action_time_mlp_out]
        for module in modules:
            module.requires_grad_(True)
        # Fixed dropout in the frozen backbone; trainable projections and blocks remain differentiable.
        self.core.eval()
        return dict((k,v) for k,v in self.core.named_parameters() if v.requires_grad)

    def tokens(self, texts):
        encoded=self.tokenizer(list(texts),padding="max_length",truncation=True,max_length=96,
                               return_tensors="pt",add_special_tokens=True)
        return encoded["input_ids"].to(self.device),encoded["attention_mask"].to(self.device,dtype=torch.bool)

    def inputs(self,current,goal,token,token_mask,state):
        images=paired_images(current,goal,self.image_size)
        valid=torch.ones(len(state),dtype=torch.bool,device=self.device)
        q=F.pad((state-self.state_mean)/self.state_std,(0,self.core.config.max_state_dim-7))
        return images,[valid]*3,token,token_mask,q

    def autocast(self):
        return torch.autocast("cuda",dtype=torch.bfloat16) if self.device.type=="cuda" else nullcontext()

    def flow_loss(self,current,goal,token,token_mask,state,actions,valid):
        norm=normalized_commands(actions)
        targets=F.pad(norm,(0,self.core.config.max_action_dim-7))
        noise=F.pad(torch.randn_like(norm),(0,self.core.config.max_action_dim-7))
        with self.autocast():
            losses=self.core(*self.inputs(current,goal,token,token_mask,state),targets,noise=noise)
        # True length for the two channels of supervision. Absolute opening is one motor.
        return losses[...,:7][valid].float().mean()

    @torch.inference_mode()
    def sample(self,current,goal,token,token_mask,state):
        with self.autocast():
            norm=self.core.sample_actions(*self.inputs(current,goal,token,token_mask,state),
                                          noise=self.initial_noise.expand(len(state),-1,-1))
        return physical_commands(norm.float())

    @torch.inference_mode()
    def act(self,images,instruction,state):
        images=np.asarray(images)
        state=np.asarray(state,dtype=np.float32)
        if images.shape!=(6,54,96,3) or images.dtype!=np.uint8 or state.shape!=(7,) or not np.isfinite(state).all():
            raise ValueError("Expected six 54x96 uint8 RGBs and seven finite measured values")
        rgb=torch.from_numpy(images.copy()).to(self.device)
        tokens,mask=self.tokens([instruction])
        return self.sample(rgb[None,:3],rgb[None,3:],tokens,mask,torch.tensor(state[None],device=self.device))[0].cpu().numpy()


def load_policy(weights_root, device="cpu", adaptation=None):
    from safetensors.torch import load_file
    from training.pretrained_action.smol_base import load_base
    root=Path(weights_root)
    adapter=Path(adaptation) if adaptation else root
    metadata=json.loads((adapter/"adapter.json").read_text())
    file=adapter/metadata["file"]
    if metadata["format"]!="smolvla-ur-v1" or sha256(file.read_bytes()).hexdigest()!=metadata["sha256"]:
        raise ValueError("SmolVLA adaptation does not match its manifest")
    model=SmolUR(load_base(root,device),metadata["state_mean"],metadata["state_std"],device)
    trainable=model.configure_trainable()
    tensors=load_file(str(file))
    if set(tensors)!=set(trainable):
        raise ValueError("Incomplete or unexpected tuned parameters")
    with torch.no_grad():
        for name,p in trainable.items():
            p.copy_(tensors[name])
    return model.eval()
