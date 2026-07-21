import torch
import torch.nn as nn
import math
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp
from timm.models.vision_transformer import DropPath
from timm.layers import SwiGLU
import torch.nn.functional as F
from .rope import *



class SiTBlock(nn.Module):
    """
    A SiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
            hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=block_kwargs["qk_norm"]
            )
        if "fused_attn" in block_kwargs.keys():
            self.attn.fused_attn = block_kwargs["fused_attn"]
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0
            )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, t, c, x_low): # 
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c+t).chunk(6, dim=-1)
        )
        x = x + x_low
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))

        return x


class CrossAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            semantic_dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: nn.Module = nn.LayerNorm,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim * 1, bias=qkv_bias)
        self.kv = nn.Linear(semantic_dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        half_head_dim = dim // num_heads // 2
        hw_seq_len = 16
        # self.rope = VisionRotaryEmbeddingFast(
        #     dim=half_head_dim,
        #     pt_seq_len=hw_seq_len,
        # )

    def forward(self, q, kv) -> torch.Tensor:
        B, N, C = q.shape
        B1, N1, C1 = kv.shape
        q = self.q(q).reshape(B, N, self.num_heads, self.head_dim)
        kv = self.kv(kv).reshape(B, N1, 2, self.num_heads, self.head_dim)
        q = q.permute(0,2,1,3)
        kv = kv.permute(2,0,3,1,4)
        k,v = kv.unbind(0)
        # q = self.rope(q) # ERROR is Here
        # k = self.rope(k) # ERROR is Here, containing in-place process
       
        # Attention
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        # attn = maybe_add_mask(attn, attn_mask)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ v
        x = x.transpose(1, 2).reshape(B, N, C)
        # x = self.norm(x)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Block_v2(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            semantic_dim:int,
            mlp_ratio: float = 4.,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_drop: float = 0.,
            attn_drop: float = 0.,
            drop_path: float = 0.,
            act_layer: nn.Module = nn.GELU,
            norm_layer: nn.Module = nn.LayerNorm,
            mlp_layer: nn.Module = SwiGLU,
            block_kwargs: dict={},
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
                dim, num_heads=num_heads, qkv_bias=True, qk_norm=block_kwargs["qk_norm"]
            )
        if "fused_attn" in block_kwargs.keys():
            self.attn.fused_attn = block_kwargs["fused_attn"]
        self.crossattn = CrossAttention(
            dim,
            semantic_dim=semantic_dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
        )
        #self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2_1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2_2 = nn.LayerNorm(semantic_dim, elementwise_affine=False, eps=1e-6)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(dim * mlp_ratio*2/3.)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=dim, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0
            )  
        # self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity() 
        # self.ada_lin_attn = nn.Linear(dim, 3*dim)
        # self.ada_lin_mlp = nn.Linear(dim, 3*dim)
        self.ada_lin_attn = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 3*dim, bias=True)
        )
        self.ada_lin_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 3*dim, bias=True)
        )
        self.dim=dim

    def forward(self, x, t, c, x_low) -> torch.Tensor:
        B,N,C = x_low.shape
        B1,N1,C1 = c.shape ##### zjw added
        # gamma1, scale1, shift1 = self.ada_lin_attn(nn.SiLU()(t)).view(B, 1, 3, self.dim).unbind(2)
        # gamma2, scale2, shift2 = self.ada_lin_mlp(nn.SiLU()(c+t)).view(B, N1, 3, self.dim).unbind(2) #####zjw revised
        gamma1, scale1, shift1 = (
            self.ada_lin_attn(t).chunk(3, dim=-1)
        )
        gamma2, scale2, shift2 = (
            self.ada_lin_mlp(c+t).chunk(3, dim=-1)
        )
        x = x + gamma1*self.attn(modulate(self.norm1(x), scale1, shift1))
        x = x + self.crossattn(self.norm2_1(x), self.norm2_2(x_low))
        x = x + gamma2*self.mlp( modulate(self.norm3(x), scale2, shift2))
        return x

def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
    
    @staticmethod
    def positional_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        self.timestep_embedding = self.positional_embedding
        t_freq = self.timestep_embedding(t, dim=self.frequency_embedding_size).to(t.dtype)
        t_emb = self.mlp(t_freq)
        return t_emb



class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, model_channels, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(model_channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 2 * model_channels, bias=True)
        )
        
    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class SimpleTransformerAdaLN(nn.Module):
    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        z_channels,
        rna_channels,
        num_res_blocks,
        cross=False,
        block_kwargs=None
    ):
        super().__init__()

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks

        self.x_embedder = nn.Linear(in_channels, model_channels)
        self.t_embedder = TimestepEmbedder(model_channels)
        self.r_embedder = TimestepEmbedder(model_channels)
        self.y_embedder = nn.Linear(rna_channels, model_channels)
        self.cond_embed = nn.Linear(in_channels, model_channels)
        self.x_low_embedder = nn.Linear(in_channels, model_channels)
    
        # uncondition
        self.uncond_rna_emb = nn.Embedding(1, 200)#.to(device)
        
        res_blocks = []
        if cross:
            for i in range(num_res_blocks):
                res_blocks.append(Block_v2(
                model_channels,model_channels//64, z_channels, block_kwargs=block_kwargs
            ))
        else:
            for i in range(num_res_blocks):
                res_blocks.append(SiTBlock(model_channels, model_channels // 64, **block_kwargs)
            )

        self.res_blocks = nn.ModuleList(res_blocks)
        self.final_layer = FinalLayer(model_channels, out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize x_embedder embedding MLP:
        # w = self.x_embedder.proj.weight.data
        # nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        # nn.init.constant_(self.x_embedder.proj.bias, 0)
        nn.init.normal_(self.x_embedder.weight, std=0.02)
        
        # Initialize rna embedding MLP
        nn.init.normal_(self.y_embedder.weight, std=0.02)
        
        # Initialize x_low embedding MLP
        nn.init.normal_(self.cond_embed.weight, std=0.02)
        

        # Initialize timestep embedding MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.r_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.r_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers & Zero-out output layers
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x, r, t, y, x_low):
        """
        Apply the model to an input batch.
        :param x: an [N x C x ...] Tensor of inputs.
        :param r: (N,) tensor of start timesteps
        :param t: (N,) tensor of end timesteps
        :param y: (N,) tensor of class labels
        :param x_low: conditioning from AR transformer.
        :return: an [N x C x ...] Tensor of outputs.
        """
        x = self.x_embedder(x)
        N, T, D = x.shape
        t_embed = self.t_embedder(t).unsqueeze(1)
        r_embed = self.r_embedder(r).unsqueeze(1)
        y_embed = self.y_embedder(y)
        c = self.cond_embed(x_low)
        x_low = self.x_low_embedder(x_low)
        
        try_ = t_embed + r_embed + y_embed  # (N, T, D)
        # print('try_', try_.shape, c.shape)
        
        for block in self.res_blocks:
            x = block(x, try_, c, x_low)
        # print('x', x.shape)
        return self.final_layer(x, try_)
