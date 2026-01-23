import os
import random
import config
import glob
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy 
from model.diffusion_model import Diffusion_Model
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import LambdaLR
import math
import torch.distributed as dist
from dataset import get_dataloader_Autoregressive_wddiff_ALLVAR
from diffusers import UNet2DModel, DDIMScheduler, UVit2DModel, DPMSolverMultistepScheduler, UniPCMultistepScheduler
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
import json
from torch.utils.data import Dataset, DataLoader

class DiffusionModule(pl.LightningModule):
    def __init__(self, cfg, current_step=0):
        super().__init__()
        self.save_hyperparameters(cfg)

        diffusion_model = Diffusion_Model(
            in_channels_atm=cfg["in_channels_atm"],
            in_channels_bound=cfg["in_channels_bound"],
            out_channels=cfg["out_channels"],
            num_attention_heads=cfg["num_attention_heads"],
            attention_head_dim=cfg["attention_head_dim"],
            num_layers=cfg["num_layers"],
            num_layers_encoder=cfg["num_layers_encoder"],
            num_layers_decoder=cfg["num_layers_decoder"],
            sample_size=cfg["sample_size"],
            patch_size=cfg["patch_size"],
        )

        # Replace with DPMSolverMultistepScheduler
        self.scheduler = UniPCMultistepScheduler(
            num_train_timesteps=cfg["num_train_timesteps"],
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
            solver_order=2,  # Recommended for guided sampling
            solver_type="bh2",
            prediction_type="epsilon",  # Noise prediction
            thresholding=False,  # Set to False for latent space diffusion models
            lower_order_final=True,  # Use lower order solver in final steps for stability
            predict_x0=True,
            use_karras_sigmas=False,  # Whether to use Karras noise schedule
            timestep_spacing="linspace",  # Timestep spacing method
        )
        
        self.max_epochs = cfg["max_epochs"]
        self.dpm_steps = cfg["unipc_steps"]  # DPMSolver recommends 20 steps for high quality samples
        self.lr = cfg["lr"]
        self.model = diffusion_model
        
        # Only load pretrained weights at the first step
        self.load_pretrained_weights(cfg["ckpt_path"])

    def forward(self, x, timecode, timestep):
        return self.model(x, timecode, timestep)
    
    def check_unused_parameters(self, model):
        """Check which parameters have no gradients"""
        unused_params = []
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is None:
                unused_params.append(name)
                print(f"Unused parameter: {name}")
        return unused_params

    def training_step(self, batch, batch_idx):
        X, TIMECODE = batch[0], batch[1]
        B, T, C, H, W = X.shape

        # Single-step training: use first two frames to predict the third frame
        x = X[:, 0:2] / 0.18215  # Input first two frames
        y = X[:, 2] / 0.18215    # Target frame
        timecode = TIMECODE[:, 0, 0] * 365

        x_input = x.view(B, -1, x.shape[3], x.shape[4])

        self.scheduler.set_timesteps(self.scheduler.num_train_timesteps, device=self.device)
        timestep = torch.randint(0, self.scheduler.num_train_timesteps, (B,), device=self.device).long()
        noise = torch.randn_like(y)
        noisy_target = self.scheduler.add_noise(y, noise, timestep).squeeze(1)
        scaled_noisy_target = self.scheduler.scale_model_input(noisy_target, timestep)

        model_input = torch.cat([x_input, scaled_noisy_target], dim=1)
        noise_pred = self.model(model_input, timecode, timestep).sample

        loss = F.mse_loss(noise_pred, noise)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        X, TIMECODE = batch[0], batch[1]

        # Also use single-step prediction during validation
        x = X[:, 0:2] / 0.18215
        y = X[:, 2] / 0.18215
        timecode = TIMECODE[:, 0, 0] * 365

        # Single step
        B, T, C, H, W = X.shape
        x_input = x.view(B, -1, x.shape[3], x.shape[4])
        self.scheduler.set_timesteps(self.scheduler.num_train_timesteps, device=self.device)
        timestep = torch.randint(0, self.scheduler.num_train_timesteps, (B,), device=self.device).long()
        noise = torch.randn_like(y)
        noisy_target = self.scheduler.add_noise(y, noise, timestep).squeeze(1)
        scaled_noisy_target = self.scheduler.scale_model_input(noisy_target, timestep)
        model_input = torch.cat([x_input, scaled_noisy_target], dim=1)
        noise_pred = self.model(model_input, timecode, timestep).sample
        loss_single = F.mse_loss(noise_pred, noise)
        print(loss_single.item())
        self.log("val_loss_single", loss_single, on_step=True, on_epoch=True, prog_bar=True)

        # Denoised
        self.scheduler.set_timesteps(self.dpm_steps, device=self.device)
        pred = self.unipc_sample(x, timecode)
        val_loss = F.mse_loss(pred, y)
        self.log("val_loss", val_loss, on_step=True, on_epoch=True, prog_bar=True)
        return val_loss
    

    @torch.no_grad()
    def unipc_sample(self, x, timecode):
        """DPMSolver multi-step sampling"""
        self.scheduler.set_timesteps(self.dpm_steps, device=self.device)
        
        B, _, _, H, W = x.shape
        noise_channels = x.shape[2]

        noise = torch.randn((B, noise_channels, H, W), device=self.device)
        noise *= self.scheduler.init_noise_sigma

        x_reshaped = x.reshape(B, -1, H, W)
        timecode = timecode.to(self.device)
        timestep_batch = torch.zeros(B, dtype=torch.long, device=self.device)
        
        # DPMSolver sampling loop
        for i, timestep in enumerate(self.scheduler.timesteps):
            # Prepare model input
            scaled_noisy = self.scheduler.scale_model_input(noise, timestep.item())
            model_input = torch.cat([x_reshaped, scaled_noisy], dim=1)
            timestep_batch.fill_(timestep.item())
            noise_pred = self.model(model_input, timecode, timestep_batch).sample
            step_output = self.scheduler.step(model_output=noise_pred, timestep=timestep, sample=noise)
            noise = step_output.prev_sample
        
        return noise
    
    def configure_optimizers(self):
        decay, no_decay = [], []
        for n, p in self.model.named_parameters():
            if p.ndim == 1:
                no_decay.append(p)
            else:
                decay.append(p)

        optimizer = torch.optim.AdamW([
            {"params": decay, "weight_decay": 4e-2},
            {"params": no_decay, "weight_decay": 0},
        ], lr=self.lr, betas=(0.9, 0.95), eps=1e-8)

        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = int(1500)

        def lr_lambda(current_step: int):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            min_lr_factor = 4e-6 
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return min_lr_factor + 0.5 * (1.0 - min_lr_factor) * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda)

        return { "optimizer": optimizer, "lr_scheduler": { "scheduler": scheduler, "interval": "step", "frequency": 1 } }

    def load_pretrained_weights(self, ckpt_path):
        """Load pretrained weights"""
        ckpt = torch.load(ckpt_path, map_location="cpu")["state_dict"]
        clean_ckpt = {k[6:]: v for k, v in ckpt.items()}
        model_state = self.model.state_dict()
        filtered_ckpt = {}
        shape_mismatch = []

        for k, v in clean_ckpt.items():
            if k in model_state and v.shape == model_state[k].shape:
                filtered_ckpt[k] = v
            else:
                shape_mismatch.append(k)

        missing_keys, unexpected_keys = self.model.load_state_dict(filtered_ckpt, strict=False)
        print(f"✓ Successfully loaded weights: {len(filtered_ckpt)}")
        if shape_mismatch:
            print(f"✗ Ignored weights due to shape mismatch: {len(shape_mismatch)} → {shape_mismatch[:10]} ...")



def main():
    cfg_name = 'diffusion_unipc'
    cfg = config.get_config(cfg_name)
    # Load dataloader
    train_loader = get_dataloader_Autoregressive_wddiff_ALLVAR("train", batch_size=cfg["batch_size"])
    val_loader = get_dataloader_Autoregressive_wddiff_ALLVAR("valid", batch_size=cfg["batch_size"])

    cfg["ckpt_path"] = glob.glob(glob.escape('/public/home/qinbo/diffutionModel/lightning_logs_storm_unipc_p/lightning_logs/version_2284724/checkpoints/storm_unipc-epoch=07-val_loss=0.03942') + '*.ckpt')[0]
    print(cfg["ckpt_path"])

    model = DiffusionModule(cfg)

    # Define sampling result visualization callback
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        filename=f"{cfg_name}-{{epoch:02d}}-{{val_loss:.6f}}",
        save_top_k=15,
        mode="min"
    )
    # Trainer
    trainer = pl.Trainer(
        max_epochs=cfg["max_epochs"],
        accumulate_grad_batches=cfg["accumulate_grad_batches"],
        accelerator="cuda",
        precision="bf16-mixed",
        devices=cfg["devices"],
        strategy=DDPStrategy(process_group_backend="nccl", find_unused_parameters=False),
        callbacks=[checkpoint_callback],
        log_every_n_steps=10,
        default_root_dir=cfg["log_dir"],
    )
    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()