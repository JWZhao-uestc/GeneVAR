import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from functools import partial
import numpy as np
import torch.func
# _add_constrative ##########

def generate_neg_batch(y, d_y): # x:pred, y:target

    # Obtain neg samples
    bsz = y.shape[0]
    choices = torch.tile(torch.arange(bsz), (bsz, 1)).to(y.device)
    choices.fill_diagonal_(-1.)
    choices = choices.sort(dim=1)[0][:, 1:]
    choices = choices[torch.arange(bsz), torch.randint(0, bsz-1, (bsz,))]
    y_neg = y[choices]
    direction_y_neg = d_y[choices]
    
    return y_neg, direction_y_neg

class Normalizer:
    # minmax for raw image, mean_std for vae latent
    def __init__(self, mode='minmax', mean=None, std=None):
        assert mode in ['minmax', 'mean_std'], "mode must be 'minmax' or 'mean_std'"
        self.mode = mode

        if mode == 'mean_std':
            if mean is None or std is None:
                raise ValueError("mean and std must be provided for 'mean_std' mode")
            self.mean = torch.tensor(mean).view(-1, 1, 1)
            self.std = torch.tensor(std).view(-1, 1, 1)

    @classmethod
    def from_list(cls, config):
        """
        config: [mode, mean, std]
        """
        mode, mean, std = config
        return cls(mode, mean, std)

    def norm(self, x):
        if self.mode == 'minmax':
            return x * 2 - 1
        elif self.mode == 'mean_std':
            return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def unnorm(self, x):
        if self.mode == 'minmax':
            return (x + 1) * 0.5
        elif self.mode == 'mean_std':
            return x * self.std.to(x.device) + self.mean.to(x.device)


def stopgrad(x):
    return x.detach()


def adaptive_l2_loss(error, gamma=0.5, c=1e-3):
    """
    Adaptive L2 loss: sg(w) * ||Δ||_2^2, where w = 1 / (||Δ||^2 + c)^p, p = 1 - γ
    Args:
        error: Tensor of shape (B, N, C)
        gamma: Power used in original ||Δ||^{2γ} loss
        c: Small constant for stability
    Returns:
        Scalar loss
    """
    delta_sq = torch.mean(error ** 2, dim=(1, 2), keepdim=False)
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    loss = delta_sq  # ||Δ||^2
    return (stopgrad(w) * loss).mean()


class SILoss:
    def __init__(self,
            path_type="linear",
            weighting="uniform",
            # New parameters
            time_sampler="logit_normal",  # Time sampling strategy: "uniform" or "logit_normal"
            time_mu=-0.4,                 # Mean parameter for logit_normal distribution
            time_sigma=1.0,               # Std parameter for logit_normal distribution
            ratio_r_not_equal_t=0.75,     # Ratio of samples where r≠t
            adaptive_p=1.0,               # Power param for adaptive weighting
            label_dropout_prob=0.1,       # Drop out label
            # CFG related params
            cfg_omega=1.0,                # CFG omega param, default 1.0 means no CFG
            cfg_kappa=0.0,                # CFG kappa param for mixing class-cond and uncond u
            cfg_min_t=0.0,                # Minium CFG trigger time 
            cfg_max_t=0.8,                # Maximum CFG trigger time
            # Bootstrap params
            bootstrap_ratio=0.25,        # Ratio of batch to use EMA model for GT (1/8)
            device = None
        ):
        super().__init__()
        self.weighting = weighting
        self.path_type = path_type
        
        # Time sampling config
        self.time_sampler = time_sampler
        self.time_mu = time_mu
        self.time_sigma = time_sigma
        self.ratio_r_not_equal_t = ratio_r_not_equal_t
        self.label_dropout_prob = label_dropout_prob
        # Adaptive weight config
        self.adaptive_p = adaptive_p
        
        # CFG config
        self.cfg_omega = cfg_omega
        self.cfg_kappa = cfg_kappa
        self.cfg_min_t = cfg_min_t
        self.cfg_max_t = cfg_max_t
        
        # Bootstrap config
        self.bootstrap_ratio = bootstrap_ratio
        
        # uncondition
        #self.uncond_rna_emb = nn.Embedding(1, 200).to(device)

    
    def sample_time_steps(self, batch_size, device):
        """Sample time steps (r, t) according to the configured sampler"""
        # Step1: Sample two time points
        if self.time_sampler == "uniform":
            time_samples = torch.rand(batch_size, 2, device=device)
        elif self.time_sampler == "logit_normal":
            normal_samples = torch.randn(batch_size, 2, device=device)
            normal_samples = normal_samples * self.time_sigma + self.time_mu
            time_samples = torch.sigmoid(normal_samples)
        else:
            raise ValueError(f"Unknown time sampler: {self.time_sampler}")
        
        # Step2: Ensure t > r by sorting
        sorted_samples, _ = torch.sort(time_samples, dim=1)
        r, t = sorted_samples[:, 0], sorted_samples[:, 1]
        
        # Step3: Control the proportion of r=t samples
        fraction_equal = 1.0 - self.ratio_r_not_equal_t  # e.g., 0.75 means 75% of samples have r=t
        # Create a mask for samples where r should equal t
        equal_mask = torch.rand(batch_size, device=device) < fraction_equal
        # Apply the mask: where equal_mask is True, set r=t (replace)
        r = torch.where(equal_mask, t, r)
        
        return r, t

    def interpolant(self, t):
        """Define interpolation function"""
        if self.path_type == "linear":
            alpha_t = 1 - t
            sigma_t = t
            d_alpha_t = -1
            d_sigma_t =  1
        elif self.path_type == "cosine":
            alpha_t = torch.cos(t * np.pi / 2)
            sigma_t = torch.sin(t * np.pi / 2)
            d_alpha_t = -np.pi / 2 * torch.sin(t * np.pi / 2)
            d_sigma_t =  np.pi / 2 * torch.cos(t * np.pi / 2)
        else:
            raise NotImplementedError()

        return alpha_t, sigma_t, d_alpha_t, d_sigma_t
    

    def __call__(self, model, ema_model, images, images_low, images_co_anom, images_con, images_sharp, rna=None, model_kwargs=None):
        
        if model_kwargs == None:
            model_kwargs = {}
        else:
            model_kwargs = model_kwargs.copy()
        
        batch_size = images.shape[0]
        device = images.device
        unconditional_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        if rna is not None and self.label_dropout_prob > 0:
            y = rna.clone() #model_kwargs['y'].clone()  
            batch_size = y.shape[0]
            #num_classes = ema_model.num_classes
            dropout_mask = torch.rand(batch_size, device=y.device) < self.label_dropout_prob
            uncond_idx = torch.zeros((1,), device=y.device).long()
            if hasattr(model, 'module'):  # DDP
                y[dropout_mask] = model.module.uncond_rna_emb(uncond_idx)
            else:
                y[dropout_mask] = model.uncond_rna_emb(uncond_idx)
            model_kwargs['y'] = y
            
            unconditional_mask = dropout_mask  # Used for unconditional velocity computation
        
        model_kwargs['x_low'] = images_low
        
        r, t = self.sample_time_steps(batch_size, device)

        noises = torch.randn_like(images)
        
        # Calculate interpolation and z_t
        alpha_t, sigma_t, d_alpha_t, d_sigma_t = self.interpolant(t.view(-1, 1, 1)) ###### zjw revise
        z_t = alpha_t * images + sigma_t * noises #(1-t) * images + t * noise
        
        # compute z_t_co_anom & z_t_con & z_t_sharp
        noises_co_anom = torch.randn_like(images_co_anom)
        noises_con = torch.randn_like(images_con)
        noises_sharp = torch.randn_like(images_sharp)
        noises_low = torch.randn_like(images_low)
        z_t_low = alpha_t * images_low + sigma_t * noises_low
        z_t_co_anom = alpha_t * images_co_anom + sigma_t * noises_co_anom
        z_t_con = alpha_t * images_con + sigma_t * noises_con
        z_t_sharp = alpha_t * images_sharp + sigma_t * noises_sharp
        
        # compute z_r
        alpha_r, sigma_r, d_alpha_r, d_sigma_r = self.interpolant(r.view(-1, 1, 1)) ###### zjw revise
        z_r = alpha_r * images + sigma_r * noises #(1-t) * images + t * noise
        
        # compute z_r_co_anom & z_r_con & z_r_sharp
        z_r_low = alpha_r * images_low + sigma_r * noises_low
        z_r_co_anom = alpha_r * images_co_anom + sigma_r * noises_co_anom
        z_r_con = alpha_r * images_con + sigma_r * noises_con
        z_r_sharp = alpha_r * images_sharp + sigma_r * noises_sharp
        
        # compute inven nomlization direction d_co_anom, d_con, d_sharp
        d_low = z_t_low - z_r_low
        d_co_anom = z_t_co_anom - z_r_co_anom #z_t_co_anom - z_r
        d_con = z_t_con - z_r_con #z_t_con - z_r
        d_sharp = z_t_sharp - z_r_sharp #z_t_sharp - z_r
        
        ####################
        # Calculate instantaneous velocity v_t 
        v_t = d_alpha_t * images + d_sigma_t * noises
        
        time_diff = (t - r).view(-1, 1, 1) ##### zjw revise
        
        bootstrap_size = int(batch_size * self.bootstrap_ratio)
        
        u_target = torch.zeros_like(v_t)
        
        u = model(z_t, r, t, **model_kwargs) # [b, N, 64]
        
        
        if bootstrap_size > 0:
            ema_indices = torch.arange(bootstrap_size, device=device)
            
            ema_z_t = z_t[ema_indices]
            ema_v_t = v_t[ema_indices]
            ema_r = r[ema_indices]
            ema_t = t[ema_indices]
            ema_time_diff = time_diff[ema_indices]
            ema_unconditional_mask = unconditional_mask[ema_indices]
            
            ema_kwargs = {}
            for k, v in model_kwargs.items():
                if torch.is_tensor(v) and v.shape[0] == batch_size:
                    ema_kwargs[k] = v[ema_indices]
                else:
                    ema_kwargs[k] = v
            
            def fn_ema(z, cur_r, cur_t):
                return ema_model(z, cur_r, cur_t, **ema_kwargs)
            
            # Check if CFG should be applied (exclude unconditional samples)
            ema_cfg_time_mask = (ema_t >= self.cfg_min_t) & (ema_t <= self.cfg_max_t) & (~ema_unconditional_mask)
            
            if model_kwargs.get('y') is not None and ema_cfg_time_mask.any():
                # Split samples into CFG and non-CFG
                ema_cfg_indices = torch.where(ema_cfg_time_mask)[0]
                ema_no_cfg_indices = torch.where(~ema_cfg_time_mask)[0]
                
                ema_u_target = torch.zeros_like(ema_v_t)
                
                # Process CFG samples
                if len(ema_cfg_indices) > 0:
                    ema_cfg_z_t = ema_z_t[ema_cfg_indices]
                    ema_cfg_v_t = ema_v_t[ema_cfg_indices]
                    ema_cfg_r = ema_r[ema_cfg_indices]
                    ema_cfg_t = ema_t[ema_cfg_indices]
                    ema_cfg_time_diff = ema_time_diff[ema_cfg_indices]
                    
                    ema_cfg_kwargs = {}
                    for k, v in ema_kwargs.items():
                        if torch.is_tensor(v) and v.shape[0] == len(ema_indices):
                            ema_cfg_kwargs[k] = v[ema_cfg_indices]
                        else:
                            ema_cfg_kwargs[k] = v
                    
                    # Compute v_tilde for CFG samples
                    ema_cfg_y = ema_cfg_kwargs.get('y')
                    ema_cfg_z_t_low = ema_cfg_kwargs.get('x_low')
                    #num_classes = ema_model.num_classes
                    
                    ema_cfg_z_t_batch = torch.cat([ema_cfg_z_t, ema_cfg_z_t], dim=0)
                    ema_cfg_t_batch = torch.cat([ema_cfg_t, ema_cfg_t], dim=0)
                    ema_cfg_t_end_batch = torch.cat([ema_cfg_t, ema_cfg_t], dim=0)
                    
                    uncond_idx = torch.zeros((1,), device=ema_cfg_y.device).long()
                    if hasattr(model, 'module'):  # DDP
                        uncond_rna = model.module.uncond_rna_emb(uncond_idx).repeat(ema_cfg_y.shape[0], 1)
                    else:
                        uncond_rna = model.uncond_rna_emb(uncond_idx).repeat(ema_cfg_y.shape[0], 1)
                        
                    # print('ema_cfg_y', ema_cfg_y.shape, uncond_rna.shape) #[b*0.25, N, 64]
                    ema_cfg_y_batch = torch.cat([ema_cfg_y, uncond_rna.unsqueeze(1)], dim=0)
                    
                    ema_cfg_z_t_low_batch = torch.cat([ema_cfg_z_t_low, ema_cfg_z_t_low], dim=0)
                    
                    ema_cfg_combined_kwargs = ema_cfg_kwargs.copy()
                    ema_cfg_combined_kwargs['y'] = ema_cfg_y_batch
                    ema_cfg_combined_kwargs['x_low'] = ema_cfg_z_t_low_batch
                    
                    with torch.no_grad():
                        ema_cfg_combined_u_at_t = ema_model(ema_cfg_z_t_batch, ema_cfg_t_batch, ema_cfg_t_end_batch, **ema_cfg_combined_kwargs)
                        ema_cfg_u_cond_at_t, ema_cfg_u_uncond_at_t = torch.chunk(ema_cfg_combined_u_at_t, 2, dim=0)
                        ema_cfg_v_tilde = (self.cfg_omega * ema_cfg_v_t + 
                                self.cfg_kappa * ema_cfg_u_cond_at_t + 
                                (1 - self.cfg_omega - self.cfg_kappa) * ema_cfg_u_uncond_at_t)
                    
                    # Compute JVP with CFG velocity
                    def fn_ema_cfg(z, cur_r, cur_t):
                        return ema_model(z, cur_r, cur_t, **ema_cfg_kwargs)
                    
                    primals = (ema_cfg_z_t, ema_cfg_r, ema_cfg_t)
                    tangents = (ema_cfg_v_tilde, torch.zeros_like(ema_cfg_r), torch.ones_like(ema_cfg_t))
                    _, ema_cfg_dudt = torch.func.jvp(fn_ema_cfg, primals, tangents)
                    
                    ema_cfg_u_target = ema_cfg_v_tilde - ema_cfg_time_diff * ema_cfg_dudt
                    ema_u_target[ema_cfg_indices] = ema_cfg_u_target
                
                # Process non-CFG samples (including unconditional ones)
                if len(ema_no_cfg_indices) > 0:
                    ema_no_cfg_z_t = ema_z_t[ema_no_cfg_indices]
                    ema_no_cfg_v_t = ema_v_t[ema_no_cfg_indices]
                    ema_no_cfg_r = ema_r[ema_no_cfg_indices]
                    ema_no_cfg_t = ema_t[ema_no_cfg_indices]
                    ema_no_cfg_time_diff = ema_time_diff[ema_no_cfg_indices]
                    
                    ema_no_cfg_kwargs = {}
                    for k, v in ema_kwargs.items():
                        if torch.is_tensor(v) and v.shape[0] == len(ema_indices):
                            ema_no_cfg_kwargs[k] = v[ema_no_cfg_indices]
                        else:
                            ema_no_cfg_kwargs[k] = v
                    
                    def fn_ema_no_cfg(z, cur_r, cur_t):
                        return ema_model(z, cur_r, cur_t, **ema_no_cfg_kwargs)
                    
                    primals = (ema_no_cfg_z_t, ema_no_cfg_r, ema_no_cfg_t)
                    tangents = (ema_no_cfg_v_t, torch.zeros_like(ema_no_cfg_r), torch.ones_like(ema_no_cfg_t))
                    _, ema_no_cfg_dudt = torch.func.jvp(fn_ema_no_cfg, primals, tangents)
                    
                    ema_no_cfg_u_target = ema_no_cfg_v_t - ema_no_cfg_time_diff * ema_no_cfg_dudt
                    ema_u_target[ema_no_cfg_indices] = ema_no_cfg_u_target
            else:
                # No labels or no CFG applicable samples, use standard JVP
                primals = (ema_z_t, ema_r, ema_t)
                tangents = (ema_v_t, torch.zeros_like(ema_r), torch.ones_like(ema_t))
                _, ema_dudt = torch.func.jvp(fn_ema, primals, tangents)
                
                ema_u_target = ema_v_t - ema_time_diff * ema_dudt
            
            u_target[ema_indices] = ema_u_target
        
        # Process non-bootstrap samples (using current model)
        if batch_size > bootstrap_size:
            non_ema_indices = torch.arange(bootstrap_size, batch_size, device=device)
            
            non_ema_z_t = z_t[non_ema_indices]
            non_ema_v_t = v_t[non_ema_indices]
            non_ema_r = r[non_ema_indices]
            non_ema_t = t[non_ema_indices]
            non_ema_time_diff = time_diff[non_ema_indices]
            non_ema_unconditional_mask = unconditional_mask[non_ema_indices]
            
            non_ema_kwargs = {}
            for k, v in model_kwargs.items():
                if torch.is_tensor(v) and v.shape[0] == batch_size:
                    non_ema_kwargs[k] = v[non_ema_indices]
                else:
                    non_ema_kwargs[k] = v
            
            def fn_current(z, cur_r, cur_t):
                return model(z, cur_r, cur_t, **non_ema_kwargs)
            
            # Check if CFG should be applied (exclude unconditional samples)
            non_ema_cfg_time_mask = (non_ema_t >= self.cfg_min_t) & (non_ema_t <= self.cfg_max_t) & (~non_ema_unconditional_mask)
            
            if model_kwargs.get('y') is not None and non_ema_cfg_time_mask.any():
                # Split samples into CFG and non-CFG
                non_ema_cfg_indices = torch.where(non_ema_cfg_time_mask)[0]
                non_ema_no_cfg_indices = torch.where(~non_ema_cfg_time_mask)[0]
                
                non_ema_u_target = torch.zeros_like(non_ema_v_t)
                
                # Process CFG samples
                if len(non_ema_cfg_indices) > 0:
                    non_ema_cfg_z_t = non_ema_z_t[non_ema_cfg_indices]
                    non_ema_cfg_v_t = non_ema_v_t[non_ema_cfg_indices]
                    non_ema_cfg_r = non_ema_r[non_ema_cfg_indices]
                    non_ema_cfg_t = non_ema_t[non_ema_cfg_indices]
                    non_ema_cfg_time_diff = non_ema_time_diff[non_ema_cfg_indices]
                    
                    non_ema_cfg_kwargs = {}
                    for k, v in non_ema_kwargs.items():
                        if torch.is_tensor(v) and v.shape[0] == len(non_ema_indices):
                            non_ema_cfg_kwargs[k] = v[non_ema_cfg_indices]
                        else:
                            non_ema_cfg_kwargs[k] = v
                    
                    # Compute v_tilde for CFG samples
                    non_ema_cfg_y = non_ema_cfg_kwargs.get('y')
                    non_ema_cfg_z_t_low = non_ema_cfg_kwargs.get('x_low')
                    # num_classes = ema_model.num_classes
                    
                    non_ema_cfg_z_t_batch = torch.cat([non_ema_cfg_z_t, non_ema_cfg_z_t], dim=0)
                    non_ema_cfg_t_batch = torch.cat([non_ema_cfg_t, non_ema_cfg_t], dim=0)
                    non_ema_cfg_t_end_batch = torch.cat([non_ema_cfg_t, non_ema_cfg_t], dim=0)
                    # non_ema_cfg_y_batch = torch.cat([non_ema_cfg_y, torch.full_like(non_ema_cfg_y, num_classes)], dim=0)
                    
                    uncond_idx = torch.zeros((1,), device=non_ema_cfg_y.device).long()
                    if hasattr(model, 'module'):  # DDP
                        uncond_rna = model.module.uncond_rna_emb(uncond_idx).repeat(non_ema_cfg_y.shape[0], 1)
                    else:
                        uncond_rna = model.uncond_rna_emb(uncond_idx).repeat(non_ema_cfg_y.shape[0], 1)
                        
                    non_ema_cfg_y_batch = torch.cat([non_ema_cfg_y, uncond_rna.unsqueeze(1)], dim=0)
                    
                    non_ema_cfg_z_t_low_batch = torch.cat([non_ema_cfg_z_t_low, non_ema_cfg_z_t_low], dim=0)
                    
                    non_ema_cfg_combined_kwargs = non_ema_cfg_kwargs.copy()
                    non_ema_cfg_combined_kwargs['y'] = non_ema_cfg_y_batch
                    non_ema_cfg_combined_kwargs['x_low'] = non_ema_cfg_z_t_low_batch
                    
                    
                    with torch.no_grad():
                        non_ema_cfg_combined_u_at_t = model(non_ema_cfg_z_t_batch, non_ema_cfg_t_batch, non_ema_cfg_t_end_batch, **non_ema_cfg_combined_kwargs)
                        non_ema_cfg_u_cond_at_t, non_ema_cfg_u_uncond_at_t = torch.chunk(non_ema_cfg_combined_u_at_t, 2, dim=0)
                        non_ema_cfg_v_tilde = (self.cfg_omega * non_ema_cfg_v_t + 
                                self.cfg_kappa * non_ema_cfg_u_cond_at_t + 
                                (1 - self.cfg_omega - self.cfg_kappa) * non_ema_cfg_u_uncond_at_t)
                    
                    # Compute JVP with CFG velocity
                    def fn_current_cfg(z, cur_r, cur_t):
                        return model(z, cur_r, cur_t, **non_ema_cfg_kwargs)
                    
                    primals = (non_ema_cfg_z_t, non_ema_cfg_r, non_ema_cfg_t)
                    tangents = (non_ema_cfg_v_tilde, torch.zeros_like(non_ema_cfg_r), torch.ones_like(non_ema_cfg_t))
                    _, non_ema_cfg_dudt = torch.func.jvp(fn_current_cfg, primals, tangents)
                    
                    non_ema_cfg_u_target = non_ema_cfg_v_tilde - non_ema_cfg_time_diff * non_ema_cfg_dudt
                    non_ema_u_target[non_ema_cfg_indices] = non_ema_cfg_u_target
                
                # Process non-CFG samples (including unconditional ones)
                if len(non_ema_no_cfg_indices) > 0:
                    non_ema_no_cfg_z_t = non_ema_z_t[non_ema_no_cfg_indices]
                    non_ema_no_cfg_v_t = non_ema_v_t[non_ema_no_cfg_indices]
                    non_ema_no_cfg_r = non_ema_r[non_ema_no_cfg_indices]
                    non_ema_no_cfg_t = non_ema_t[non_ema_no_cfg_indices]
                    non_ema_no_cfg_time_diff = non_ema_time_diff[non_ema_no_cfg_indices]
                    
                    non_ema_no_cfg_kwargs = {}
                    for k, v in non_ema_kwargs.items():
                        if torch.is_tensor(v) and v.shape[0] == len(non_ema_indices):
                            non_ema_no_cfg_kwargs[k] = v[non_ema_no_cfg_indices]
                        else:
                            non_ema_no_cfg_kwargs[k] = v
                    
                    def fn_current_no_cfg(z, cur_r, cur_t):
                        return model(z, cur_r, cur_t, **non_ema_no_cfg_kwargs)
                    
                    primals = (non_ema_no_cfg_z_t, non_ema_no_cfg_r, non_ema_no_cfg_t)
                    tangents = (non_ema_no_cfg_v_t, torch.zeros_like(non_ema_no_cfg_r), torch.ones_like(non_ema_no_cfg_t))
                    _, non_ema_no_cfg_dudt = torch.func.jvp(fn_current_no_cfg, primals, tangents)
                    
                    non_ema_no_cfg_u_target = non_ema_no_cfg_v_t - non_ema_no_cfg_time_diff * non_ema_no_cfg_dudt
                    non_ema_u_target[non_ema_no_cfg_indices] = non_ema_no_cfg_u_target
            else:
                # No labels or no CFG applicable samples, use standard JVP
                primals = (non_ema_z_t, non_ema_r, non_ema_t)
                tangents = (non_ema_v_t, torch.zeros_like(non_ema_r), torch.ones_like(non_ema_t))
                _, non_ema_dudt = torch.func.jvp(fn_current, primals, tangents)
                
                non_ema_u_target = non_ema_v_t - non_ema_time_diff * non_ema_dudt
            
            u_target[non_ema_indices] = non_ema_u_target
        
        # Detach the target to prevent gradient flow
        u_target = u_target.detach()
        ############## zjw added ############
        error = u - u_target
        # zjw added
        # u is velocity, now norm to direction 
        norm_d_u = F.normalize(u.view(u.size(0), -1), p=2, dim=1).view_as(u)
        norm_d_target = F.normalize(u_target.view(u_target.size(0), -1), p=2, dim=1).view_as(u_target) # direction target [b, N, C]
        # normlization direction, remove value
        norm_d_low = F.normalize(d_low.view(d_low.size(0), -1), p=2, dim=1).view_as(d_low) # direction co_anom [b, N, C]
        norm_d_co_anom = F.normalize(d_co_anom.view(d_co_anom.size(0), -1), p=2, dim=1).view_as(d_co_anom) # direction co_anom [b, N, C]
        norm_d_con = F.normalize(d_con.view(d_con.size(0), -1), p=2, dim=1).view_as(d_con) # direction con [b, N, C]
        norm_d_sharp = F.normalize(d_sharp.view(d_sharp.size(0), -1), p=2, dim=1).view_as(d_sharp) # direction sharp [b, N, C]
        
        
        # add value, estimate the negative velocity 7.31
        temperature0 = torch.empty(u_target.shape[0]).uniform_(0.9, 1.1).to(u_target.device)
        temperature1 = torch.empty(u_target.shape[0]).uniform_(0.9, 1.1).to(u_target.device)
        temperature2 = torch.empty(u_target.shape[0]).uniform_(0.9, 1.1).to(u_target.device)
        temperature3 = torch.empty(u_target.shape[0]).uniform_(0.9, 1.1).to(u_target.device)
        v_value_target = torch.norm(u_target.reshape(u_target.shape[0], -1), dim=-1) # [b]
        #print(temperature1.shape, v_value_target.shape, norm_d_co_anom.shape)
        u_low = (temperature0 * v_value_target).view(-1, 1, 1) * norm_d_low
        u_co_anom = (temperature1 * v_value_target).view(-1, 1, 1) * norm_d_co_anom
        u_con = (temperature2 * v_value_target).view(-1, 1, 1) * norm_d_con
        u_sharp = (temperature3 * v_value_target).view(-1, 1, 1) * norm_d_sharp
        # add negative error
        error_low = u - u_low
        error_co_anom = u - u_co_anom
        error_con = u - u_con
        error_sharp = u - u_sharp
        
        # constrative_loss, input: u_target, output: u_targert_non_self
        u_target_neg, norm_d_target_neg = generate_neg_batch(u_target, norm_d_target)
        error_neg = u - u_target_neg
        
        # Apply adaptive weighting based on configuration
        if self.weighting == "adaptive":
            error_norm = torch.norm(error.reshape(error.shape[0], -1), dim=1)
            error_norm_neg = torch.norm(error_neg.reshape(error_neg.shape[0], -1), dim=1)
            error_norm_low = torch.norm(error_low.reshape(error_low.shape[0], -1), dim=1)
            error_norm_co_anom = torch.norm(error_co_anom.reshape(error_co_anom.shape[0], -1), dim=1)
            error_norm_con = torch.norm(error_con.reshape(error_con.shape[0], -1), dim=1)
            error_norm_sharp = torch.norm(error_sharp.reshape(error_sharp.shape[0], -1), dim=1)
            
            # positive
            weights = 1.0 / (error_norm.detach() ** 2 + 1e-3).pow(self.adaptive_p)
            loss_v = weights * error_norm ** 2 
            
            # invention
            lambda_inven = 0.1 #0.
            weights_neg = 1.0 / (error_norm_neg.detach()**2 + 1e-3).pow(self.adaptive_p)
            weights_neg_low = 1.0 / (error_norm_low.detach()**2 + 1e-3).pow(self.adaptive_p)
            weights_neg_co_anom = 1.0 / (error_norm_co_anom.detach()**2 + 1e-3).pow(self.adaptive_p)
            weights_neg_con = 1.0 / (error_norm_con.detach()**2 + 1e-3).pow(self.adaptive_p)
            weights_neg_sharp = 1.0 / (error_norm_sharp.detach()**2 + 1e-3).pow(self.adaptive_p)
            
            loss_inven  = lambda_inven * (weights_neg * error_norm_neg ** 2)                     
            loss_inven2 = lambda_inven * ((weights_neg_low * error_norm_low ** 2 + \
                                           weights_neg_co_anom * error_norm_co_anom ** 2 + \
                                           weights_neg_con * error_norm_con ** 2 + \
                                           weights_neg_sharp * error_norm_sharp ** 2) / 4)
            
            loss = loss_v - loss_inven - loss_inven2
            
            # with torch.no_grad():
            #     print("cos(anchor, target):", F.cosine_similarity(norm_d_u, norm_d_target, dim=-1).mean().item())
            #     print("cos(anchor, tar_neg):", F.cosine_similarity(norm_d_u, norm_d_target_neg, dim=-1).mean().item())
            #     print("cos(anchor, low):", F.cosine_similarity(norm_d_u, norm_d_low, dim=-1).mean().item())
            #     print("cos(anchor, co_anom):", F.cosine_similarity(norm_d_u, norm_d_co_anom, dim=-1).mean().item())
            #     print("cos(anchor, con):", F.cosine_similarity(norm_d_u, norm_d_con, dim=-1).mean().item())
            #     print("cos(anchor, sharp):", F.cosine_similarity(norm_d_u, norm_d_sharp, dim=-1).mean().item())
   
        else:
            error_norm = torch.norm(error.reshape(error.shape[0], -1), dim=1)
            loss = error_norm ** 2
        return loss, loss_v, loss_inven
    
    @torch.no_grad()
    def sample(self, model, c, sample_steps=1, device='cuda'):
        model.eval()

        # c = torch.arange(self.num_classes, device=device).repeat(n_per_class)
        z = torch.randn(c.shape[0], self.image_size**2 ,self.channels, device=device)

        if sample_steps == 1:
            t = torch.ones((c.shape[0],), device=c.device)
            r = torch.zeros((c.shape[0],), device=c.device)

            z = z - model(z, t, r, c)
        else:
            time_steps = torch.linspace(1, 0, sample_steps + 1, device=device)
            batch_size = c.shape[0]
            for i in range(sample_steps):
                t_cur = time_steps[i]
                t_next = time_steps[i + 1]
                
                t = torch.full((batch_size,), t_cur, device=device)
                r = torch.full((batch_size,), t_next, device=device)
                
                # if do_cfg:
                #     z_combined = torch.cat([z, z], dim=0)
                #     r_combined = torch.cat([r, r], dim=0)
                #     t_combined = torch.cat([t, t], dim=0)
                #     y_combined = torch.cat([y, null_y], dim=0)
                    
                #     u_combined = model(z_combined, r_combined, t_combined, y=y_combined)
                #     u_cond, u_uncond = u_combined.chunk(2, dim=0)
                    
                #     # Apply CFG
                #     u = u_uncond + cfg_scale * (u_cond - u_uncond)
                # else:
                u = model(z, t, r, c)
                
                # Update z: z_r = z_t - (t-r)*u(z_t, r, t)
                z = z - (t_cur - t_next) * u
        # z = self.normer.unnorm(z)

        return z