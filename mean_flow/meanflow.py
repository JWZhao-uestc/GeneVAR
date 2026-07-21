import torch
import torch.nn.functional as F
from einops import rearrange
from functools import partial
import numpy as np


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


class MeanFlow:
    def __init__(
        self,
        channels=1,
        image_size=32,
        # num_classes=10,
        normalizer=['minmax', None, None],
        # mean flow settings
        flow_ratio=0.50,
        # time distribution, mu, sigma
        time_dist=['lognorm', -0.4, 1.0],
        cfg_ratio=0.10,
        cfg_scale=2.0,
        # experimental
        cfg_uncond='u',
        jvp_api='autograd',
    ):
        super().__init__()
        self.channels = channels
        self.image_size = image_size
        # self.num_classes = num_classes
        # self.use_cond = num_classes is not None

        self.normer = Normalizer.from_list(normalizer)

        self.flow_ratio = flow_ratio
        self.time_dist = time_dist
        self.cfg_ratio = cfg_ratio
        self.w = cfg_scale

        self.cfg_uncond = cfg_uncond
        self.jvp_api = jvp_api

        assert jvp_api in ['funtorch', 'autograd'], "jvp_api must be 'funtorch' or 'autograd'"
        if jvp_api == 'funtorch':
            self.jvp_fn = torch.func.jvp
            self.create_graph = False
        elif jvp_api == 'autograd':
            self.jvp_fn = torch.autograd.functional.jvp
            self.create_graph = True

    # fix: r should be always not larger than t
    def sample_t_r(self, batch_size, device):
        if self.time_dist[0] == 'uniform':
            samples = np.random.rand(batch_size, 2).astype(np.float32)

        elif self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            normal_samples = np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu
            samples = 1 / (1 + np.exp(-normal_samples))  # Apply sigmoid

        # Assign t = max, r = min, for each pair
        t_np = np.maximum(samples[:, 0], samples[:, 1])
        r_np = np.minimum(samples[:, 0], samples[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        r_np[indices] = t_np[indices]

        t = torch.tensor(t_np, device=device)
        r = torch.tensor(r_np, device=device)
        return t, r

    def loss(self, model, x, c=None):
        batch_size = x.shape[0]
        device = x.device

        t, r = self.sample_t_r(batch_size, device)

        t_ = rearrange(t, "b -> b 1 1")
        r_ = rearrange(r, "b -> b 1 1")

        e = torch.randn_like(x)
        # x = self.normer.norm(x)
        # print("x", x.shape)

        z = (1 - t_) * x + t_ * e
        v = e - x
        v_hat = v
        # region
        # if self.w is not None:
        #     uncond = torch.ones_like(c) * 100
        #     with torch.no_grad():
        #         u_t = model(z, t, t, uncond)
        #     v_hat = self.w * v + (1 - self.w) * u_t
        # else:
        #     v_hat = v
        # cfg_mask = torch.rand_like(c.float()) < self.cfg_ratio
        # c = torch.where(cfg_mask, uncond, c)
        # print(c)
        # exit()
        # endregion
        if self.cfg_uncond == 'v':
            # as v = wv - (1-w)v = wv - (1-w)u in the unconditional case, should we directly use v instead?
            cfg_mask = rearrange(r, "b -> b 1 1").bool()
            v_hat = torch.where(cfg_mask, v, v_hat)

        # forward pass
        # u = model(z, t, r, y=c)
        model_partial = partial(model, condition=c)
        jvp_args = (
            lambda z, t, r: model_partial(z, t, r),
            (z, t, r),
            (v_hat, torch.ones_like(t), torch.zeros_like(r)),
        )

        if self.create_graph:
            u, dudt = self.jvp_fn(*jvp_args, create_graph=True)
        else:
            u, dudt = self.jvp_fn(*jvp_args)

        u_tgt = v_hat - (t_ - r_) * dudt

        error = u - stopgrad(u_tgt) #[b, 121, 64]
        loss = adaptive_l2_loss(error)
        # loss = F.mse_loss(u, stopgrad(u_tgt))

        mse_val = (stopgrad(error) ** 2).mean()
        return loss, mse_val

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
        #z = self.normer.unnorm(z)

        return z