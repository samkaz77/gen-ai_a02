import math
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


IMAGE_SIZE_DEFAULT = 224
PATCH_SIZE_DEFAULT = 16
MASK_RATIO_DEFAULT = 0.75
CHECKPOINT_PATH_DEFAULT = "results/outputs/mae_best.pt"


class MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio)

    def forward(self, x):
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class Embedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MAEViT(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        enc_dim=768,
        enc_depth=12,
        enc_heads=12,
        dec_dim=384,
        dec_depth=12,
        dec_heads=6,
        mask_ratio=0.75,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.mask_ratio = mask_ratio

        self.patch_embed = Embedding(img_size, patch_size, in_chans, enc_dim)
        self.num_patches = self.patch_embed.num_patches
        self.patch_dim = patch_size * patch_size * in_chans

        self.enc_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, enc_dim))
        self.encoder_blocks = nn.ModuleList([TransformerBlock(enc_dim, enc_heads) for _ in range(enc_depth)])
        self.enc_norm = nn.LayerNorm(enc_dim)

        self.enc_to_dec = nn.Linear(enc_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.dec_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, dec_dim))
        self.decoder_blocks = nn.ModuleList([TransformerBlock(dec_dim, dec_heads) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.dec_pred = nn.Linear(dec_dim, self.patch_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.enc_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.dec_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def patchify(self, imgs):
        p = self.patch_size
        b, c, h, w = imgs.shape
        x = imgs.reshape(b, c, h // p, p, w // p, p)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
        x = x.reshape(b, (h // p) * (w // p), p * p * c)
        return x

    def unpatchify(self, patches):
        p = self.patch_size
        b, n, _ = patches.shape
        h = w = int(math.sqrt(n))
        x = patches.reshape(b, h, w, p, p, self.in_chans)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        imgs = x.reshape(b, self.in_chans, h * p, w * p)
        return imgs

    def random_masking(self, x):
        b, n, d = x.shape
        len_keep = int(n * (1.0 - self.mask_ratio))

        noise = torch.rand(b, n, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_vis = torch.gather(x, 1, ids_keep.unsqueeze(-1).repeat(1, 1, d))

        mask = torch.ones([b, n], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_vis, mask, ids_restore

    def forward_encoder(self, imgs):
        x = self.patch_embed(imgs) + self.enc_pos_embed
        x_vis, mask, ids_restore = self.random_masking(x)
        for blk in self.encoder_blocks:
            x_vis = blk(x_vis)
        x_vis = self.enc_norm(x_vis)
        return x_vis, mask, ids_restore

    def forward_decoder(self, x_vis, ids_restore):
        x = self.enc_to_dec(x_vis)
        b, n_vis, d = x.shape
        n_full = ids_restore.shape[1]

        mask_tokens = self.mask_token.repeat(b, n_full - n_vis, 1)
        x_full = torch.cat([x, mask_tokens], dim=1)
        x_full = torch.gather(x_full, 1, ids_restore.unsqueeze(-1).repeat(1, 1, d))
        x_full = x_full + self.dec_pos_embed

        for blk in self.decoder_blocks:
            x_full = blk(x_full)
        x_full = self.dec_norm(x_full)
        pred = self.dec_pred(x_full)
        return pred

    def forward(self, imgs):
        latent, mask, ids_restore = self.forward_encoder(imgs)
        pred = self.forward_decoder(latent, ids_restore)
        target = self.patchify(imgs)
        loss_per_patch = ((pred - target) ** 2).mean(dim=-1)
        loss = (loss_per_patch * mask).sum() / mask.sum().clamp(min=1.0)
        return loss, pred, mask, target


def apply_patch_mask(imgs, mask, patch_size):
    b, c, h, w = imgs.shape
    gh = h // patch_size
    gw = w // patch_size
    out = imgs.clone()
    mask_grid = mask.reshape(b, gh, gw)
    for bi in range(b):
        for i in range(gh):
            for j in range(gw):
                if mask_grid[bi, i, j] > 0.5:
                    out[bi, :, i * patch_size : (i + 1) * patch_size, j * patch_size : (j + 1) * patch_size] = 0.0
    return out


def to_pil(tensor):
    tensor = tensor.detach().cpu().clamp(0, 1)
    arr = (tensor.permute(1, 2, 0).numpy() * 255).astype("uint8")
    return Image.fromarray(arr)


@st.cache_resource
def load_model(ckpt_path: str, mask_ratio: float, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    image_size = int(ckpt_cfg.get("image_size", IMAGE_SIZE_DEFAULT))
    patch_size = int(ckpt_cfg.get("patch_size", PATCH_SIZE_DEFAULT))

    model = MAEViT(
        img_size=image_size,
        patch_size=patch_size,
        enc_dim=768,
        enc_depth=12,
        enc_heads=12,
        dec_dim=384,
        dec_depth=12,
        dec_heads=6,
        mask_ratio=mask_ratio,
    )

    state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.to(device)
    return model, image_size, patch_size


def main():
    st.set_page_config(page_title="MAE Reconstruction", layout="wide")
    st.title("MAE Image Reconstruction")

    mask_ratio = st.sidebar.slider("Mask ratio", 0.1, 0.9, float(MASK_RATIO_DEFAULT), 0.05)
    seed = st.sidebar.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42)

    if not Path(CHECKPOINT_PATH_DEFAULT).exists():
        st.error(f"Checkpoint not found: {CHECKPOINT_PATH_DEFAULT}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.sidebar.write(f"Device: `{device}`")

    try:
        model, image_size, patch_size = load_model(CHECKPOINT_PATH_DEFAULT, mask_ratio, device)
    except Exception as exc:
        st.exception(exc)
        return

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is None:
        st.info("Upload an image to run reconstruction.")
        return

    img = Image.open(uploaded).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        loss, pred, mask, _ = model(x)
        recon = model.unpatchify(pred).clamp(0, 1)
        masked = apply_patch_mask(x, mask, patch_size).clamp(0, 1)

    col1, col2, col3 = st.columns(3)
    col1.image(img.resize((image_size, image_size)), caption="Original", use_container_width=True)
    col2.image(to_pil(masked[0]), caption=f"Masked Input ({mask_ratio:.2f})", use_container_width=True)
    col3.image(to_pil(recon[0]), caption="Reconstruction", use_container_width=True)

    st.write(f"Masked reconstruction MSE loss: `{loss.item():.6f}`")


if __name__ == "__main__":
    main()
