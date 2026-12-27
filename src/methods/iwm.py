"""Image World Models / IWM (Garrido, Assran, LeCun et al., Meta FAIR, arXiv:2403.00504)."""

from typing import Any, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.transforms import get_normalization
from src.masking.multiblock import apply_masks, repeat_interleave_batch
from src.methods.ijepa import IJEPAMethod


class IWMMethod(IJEPAMethod):
    """
    Action-Conditioned Image World Model (Garrido et al., 2024):
      - Target view (y): clean input image encoded by EMA Target Encoder to preserve full semantic info.
      - Source/Context view (x): corrupted by parameterized photometric transforms (brightness,
        contrast, saturation, grayscale, solarization, Gaussian blur) + spatial masking.
      - Predictor is conditioned on the continuous 6D action vector encoding the applied transforms
        to predict the clean target latent representations from the corrupted context view.
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg, probabilistic=False)
        self.method_name = "iwm"

        iwm_cfg = cfg.get("iwm", {})
        self.brightness_range = float(iwm_cfg.get("brightness", 0.4))
        self.contrast_range = float(iwm_cfg.get("contrast", 0.4))
        self.saturation_range = float(iwm_cfg.get("saturation", 0.4))
        self.grayscale_prob = float(iwm_cfg.get("grayscale_prob", 0.2))
        self.solarize_prob = float(iwm_cfg.get("solarize_prob", 0.2))
        self.blur_prob = float(iwm_cfg.get("blur_prob", 0.2))

        mean, std = get_normalization(cfg["data"]["dataset"])
        self.register_buffer("img_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

        pred_dim = self.predictor.predictor_embed.out_features
        self.action_dim = 6  # [brightness, contrast, saturation, is_grayscale, is_solarized, blur_sigma]
        self.action_encoder = nn.Sequential(
            nn.Linear(self.action_dim, pred_dim),
            nn.GELU(),
            nn.Linear(pred_dim, pred_dim),
        )

    @torch.no_grad()
    def _apply_source_corruptions(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Corrupt clean target view y -> source view x and return (x_norm, action_vec)."""
        B = imgs.size(0)
        device = imgs.device
        dtype = imgs.dtype

        # Denormalize clean view to [0, 1]
        x = (imgs.float() * self.img_std + self.img_mean).clamp(0.0, 1.0)

        # Sample continuous & binary photometric action parameters
        b_delta = (torch.rand(B, device=device) * 2.0 - 1.0) * self.brightness_range
        c_delta = (torch.rand(B, device=device) * 2.0 - 1.0) * self.contrast_range
        s_delta = (torch.rand(B, device=device) * 2.0 - 1.0) * self.saturation_range
        gray_flag = (torch.rand(B, device=device) < self.grayscale_prob).float()
        sol_flag = (torch.rand(B, device=device) < self.solarize_prob).float()
        blur_flag = (torch.rand(B, device=device) < self.blur_prob).float()
        blur_sigma = (0.1 + torch.rand(B, device=device) * 1.9) * blur_flag

        # 1. Brightness
        x = (x * (1.0 + b_delta).view(B, 1, 1, 1)).clamp(0.0, 1.0)

        # 2. Contrast
        mean_val = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - mean_val) * (1.0 + c_delta).view(B, 1, 1, 1) + mean_val).clamp(0.0, 1.0)

        # 3. Saturation
        luma_weights = torch.tensor([0.2989, 0.5870, 0.1140], device=device).view(1, 3, 1, 1)
        gray = (x * luma_weights).sum(dim=1, keepdim=True).expand_as(x)
        x = (gray + (x - gray) * (1.0 + s_delta).view(B, 1, 1, 1)).clamp(0.0, 1.0)

        # 4. Random grayscale
        g_mask = gray_flag.view(B, 1, 1, 1)
        x = (x * (1.0 - g_mask) + gray * g_mask).clamp(0.0, 1.0)

        # 5. Random solarization (invert pixels >= 0.5)
        if self.solarize_prob > 0.0 and sol_flag.any():
            solarized = torch.where(x >= 0.5, 1.0 - x, x)
            s_mask = sol_flag.view(B, 1, 1, 1)
            x = x * (1.0 - s_mask) + solarized * s_mask

        # 6. Random Gaussian blur (vectorized separable 5x5 grouped depthwise conv)
        if self.blur_prob > 0.0 and blur_flag.any():
            coords = torch.arange(-2, 3, device=device, dtype=torch.float32).view(1, 5)
            sigma = blur_sigma.clamp_min(1e-3).view(B, 1)
            gauss = torch.exp(-0.5 * (coords / sigma).pow(2))
            gauss = gauss / gauss.sum(dim=1, keepdim=True)
            delta = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0], device=device, dtype=torch.float32).view(1, 5)
            k1d = torch.where(blur_flag.view(B, 1) > 0.5, gauss, delta)
            k_h = k1d.repeat_interleave(3, dim=0).view(B * 3, 1, 1, 5)
            k_v = k1d.repeat_interleave(3, dim=0).view(B * 3, 1, 5, 1)
            H_img, W_img = x.shape[2], x.shape[3]
            x_g = x.reshape(1, B * 3, H_img, W_img)
            x_g = F.conv2d(F.pad(x_g, (2, 2, 0, 0), mode="reflect"), k_h, groups=B * 3)
            x_g = F.conv2d(F.pad(x_g, (0, 0, 2, 2), mode="reflect"), k_v, groups=B * 3)
            x = x_g.reshape(B, 3, H_img, W_img).clamp(0.0, 1.0)

        # Renormalize corrupted source view
        x_norm = ((x - self.img_mean) / self.img_std).to(dtype=dtype)
        actions = torch.stack([b_delta, c_delta, s_delta, gray_flag, sol_flag, blur_sigma], dim=-1).to(dtype=dtype)
        return x_norm, actions

    def forward_loss(
        self, batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor]:
        (imgs, labels), masks_enc, masks_pred = batch
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        masks_enc = [m.to(device, non_blocking=True) for m in masks_enc]
        masks_pred = [m.to(device, non_blocking=True) for m in masks_pred]

        B = imgs.size(0)
        n_enc = len(masks_enc)
        n_pred = len(masks_pred)

        # Target Encoder processes CLEAN target view y (preserving full semantic info)
        self.target_encoder.eval()
        with torch.no_grad():
            h_target = self.target_encoder(imgs)
            h_target_norm = F.layer_norm(h_target, (h_target.size(-1),))
            probe_features = h_target.mean(dim=1).detach()
            h_masked = apply_masks(h_target_norm, masks_pred)
            h_masked = repeat_interleave_batch(h_masked, B, repeat=n_enc)

        # Context Encoder processes CORRUPTED source view x + spatial mask
        imgs_context, actions = self._apply_source_corruptions(imgs)
        z_ctx = self.context_encoder(imgs_context, masks_enc)

        # Action conditioning repeated to match (B * n_enc * n_pred, 1, pred_dim)
        action_emb = self.action_encoder(actions)  # (B, pred_dim)
        action_emb = action_emb.repeat(n_enc * n_pred, 1).unsqueeze(1)

        z_pred = self.predictor(z_ctx, masks_enc, masks_pred, cond_embed=action_emb)
        loss = F.smooth_l1_loss(z_pred, h_masked)

        metrics = {"loss": float(loss.detach().item())}
        return loss, metrics, probe_features, labels
