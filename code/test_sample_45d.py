import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy 
from model.diffusion_model import Diffusion_Model
from diffusers import UniPCMultistepScheduler
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from dataset import get_dataloader_Autoregressive_wddiff_ALLVAR_sampling
from utils import load_all_decoders, var_list
import config
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


class DiffusionModule(pl.LightningModule):
    def __init__(self, cfg):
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

        self.scheduler = UniPCMultistepScheduler(
            num_train_timesteps=cfg["num_train_timesteps"],
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
            solver_order=2,
            solver_type="bh2",
            prediction_type="epsilon",
            thresholding=False,
            lower_order_final=True,
            predict_x0=True,
            use_karras_sigmas=False,
            timestep_spacing="linspace",
        )
        
        self.max_epochs = cfg["max_epochs"]
        self.unipc_steps = cfg["unipc_steps"]
        self.forecast_days = cfg["forecast_days"]
        self.lr = cfg["lr"]
        self.model = diffusion_model
        
        self.pred_results = []
        self.true_results = []
        self.test_save_path = cfg["test_save_path"]
        os.makedirs(self.test_save_path, exist_ok=True)
        self.exp_name = cfg["exp_name"]
        self.sample_id = cfg["sample_id_start"]
        
        self._load_pretrained_weights(cfg["ckpt_path"])

    def _load_pretrained_weights(self, ckpt_path):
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
            print(f"✗ Ignored due to shape mismatch: {len(shape_mismatch)} → {shape_mismatch[:10]} ...")
        if missing_keys:
            print(f"⚠ Missing keys in checkpoint: {len(missing_keys)}")
        if unexpected_keys:
            print(f"⚠ Unexpected keys in checkpoint: {len(unexpected_keys)}")

    def forward(self, x, timecode, timestep):
        return self.model(x, timecode, timestep)

    @torch.no_grad()
    def unipc_sample(self, x, timecode):
        """UniPC sampling
        Args:
            x:  (B, 2, C, H, W)
            timecode: (B,)
        Returns:
            pred: (B, C, H, W)
        """
        self.scheduler.set_timesteps(self.unipc_steps, device=self.device)
        
        B, _, C, H, W = x.shape
        noise_channels = C  

        # noise initial
        noise = torch.randn((B, noise_channels, H, W), device=self.device)
        noise *= self.scheduler.init_noise_sigma

        # flatten
        x_reshaped = x.reshape(B, -1, H, W)  # (B, 2*C, H, W)
        timecode = timecode.to(self.device)
        timestep_batch = torch.zeros(B, dtype=torch.long, device=self.device)
        
        # UniPC sampling
        for i, timestep in enumerate(self.scheduler.timesteps):
            scaled_noisy = self.scheduler.scale_model_input(noise, timestep.item())
            model_input = torch.cat([x_reshaped, scaled_noisy], dim=1)  # (B, 2*C+C, H, W)
            timestep_batch.fill_(timestep.item())
            
            noise_pred = self.model(model_input, timecode, timestep_batch).sample
            
            step_output = self.scheduler.step(
                model_output=noise_pred, 
                timestep=timestep, 
                sample=noise
            )
            noise = step_output.prev_sample
        
        return noise

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        """rolling out forecast"""
        X, TIMECODE = batch[0], batch[1]
        # X: (B, window_length, C, H, W) = (B, 48, 64, 30, 60)
        # TIMECODE: (B, window_length, 2) = (B, 48, 2)

        # start x
        x = X[:, 0:2] / 0.18215  # (B, 2, C, H, W)
        
        predictions = []
        
        # rolling out
        for lead_day in range(self.forecast_days):
            # current timecode
            timecode = TIMECODE[:, lead_day + 2, 0] * 365  # (B,) 目标帧的timecode
            
            # next_frame prediction
            next_frame = self.unipc_sample(x, timecode)  # (B, C, H, W)
            next_frame = next_frame.unsqueeze(1)  # (B, 1, C, H, W)
            predictions.append(next_frame)
            
            # sliding window
            x = torch.cat([x[:, 1:2], next_frame], dim=1)  # (B, 2, C, H, W)
            
            if (lead_day + 1) % 10 == 0:
                print(f"complete {lead_day + 1}/{self.forecast_days} days")

        # concat all preds
        pred_tensor = torch.cat(predictions, dim=1)  # (B, forecast_days, C, H, W)
        pred_sequence = (pred_tensor * 0.18215).cpu().numpy()

        # truth
        true_sequence = X[:, 2:2+self.forecast_days].cpu().numpy()
        
        # save results
        self.pred_results.append(pred_sequence)
        self.true_results.append(true_sequence)
        
        print(f"Batch {batch_idx}: Pred shape {pred_sequence.shape}, Truth shape {true_sequence.shape}")

    @torch.no_grad()
    def on_test_epoch_end(self):
        """save results after test epoch"""
        # save preds
        all_preds = np.concatenate(self.pred_results, axis=0)  # (N, forecast_days, C, H, W)
        pred_save_path = os.path.join(self.test_save_path, f"{self.exp_name}_sample_{self.sample_id}.memmap")
        memmap_pred = np.memmap(pred_save_path, mode='w+', dtype=np.float32, shape=all_preds.shape)
        memmap_pred[:] = all_preds
        memmap_pred.flush()
        print(f"preds saved to {pred_save_path}, shape {all_preds.shape}")

        # save truth
        all_trues = np.concatenate(self.true_results, axis=0)
        true_save_path = os.path.join(self.test_save_path, f"{self.exp_name}_trues.memmap")
        memmap_true = np.memmap(true_save_path, mode='w+', dtype=np.float32, shape=all_trues.shape)
        memmap_true[:] = all_trues
        memmap_true.flush()
        print(f"truth saved to {true_save_path}, shape {all_trues.shape}")
        
        return pred_save_path, all_preds.shape


# ===================== Decodes =====================

class LatentDataset(Dataset):
    """loading latent forecast data"""
    def __init__(self, file_path, data_shape):
        self.data = np.memmap(file_path, dtype=np.float32, mode='r', shape=data_shape)
        print(f"loading: {file_path}, shape: {self.data.shape}")
    
    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


def latent_dataloader(batch_size, file_path, data_shape):
    dataset = LatentDataset(file_path, data_shape)
    return DataLoader(dataset, batch_size, shuffle=False, num_workers=4, pin_memory=True)


class DecodePLModule(pl.LightningModule):
    """Decode"""
    def __init__(self, decoder_dict, save_path):
        super().__init__()
        self.decoder_dict = decoder_dict
        self.save_path = save_path
        os.makedirs(self.save_path, exist_ok=True)
        
        # atm vars channel mapping
        self.var_mapping = {
            'q': (0, 8),
            't': (8, 16),
            'u': (16, 24),
            'v': (24, 32),
            'z': (32, 40),
            'sfc_atm': (40, 44),
            'sfc_olr': (44, 46),
            'sfc_tp': (46, 48),
        }
        
        self.decoded_results = []
    
    @torch.no_grad()
    def predict_step(self, batch, batch_idx):
        """
        Args:
            batch: (B, forecast_days, C, H, W)
        """
        batch_data = batch
        batch_size = batch_data.shape[0]
        time_steps = batch_data.shape[1]
        
        batch_decoded = []
        
        for var_name, (start_idx, end_idx) in self.var_mapping.items():
            var_decoder = self.decoder_dict[var_name]
            var_decoder = var_decoder.eval().to(self.device)
            
            data_reshaped = batch_data.reshape(batch_size * time_steps, *batch_data.shape[2:])
            latent = data_reshaped[:, start_idx:end_idx]  # (B*T, c, 30, 60)

            decoded = []
            mini_batch_size = 5
            for t in range(0, batch_size * time_steps, mini_batch_size):
                mini_batch = latent[t:t+mini_batch_size]
                with torch.no_grad():
                    mini_decoded, _ = var_decoder.decode(mini_batch, return_dict=False)
                decoded.append(mini_decoded)
            
            decoded = torch.cat(decoded, dim=0)  # (B*T, c, 120, 240)
            decoded = decoded.reshape(batch_size, time_steps, *decoded.shape[1:])
            batch_decoded.append(decoded)

        batch_decoded = torch.cat(batch_decoded, dim=2)  # (B, T, total_channels, 120, 240)
        print(f"decoded shape: {batch_decoded.shape}")
        self.decoded_results.append(batch_decoded.to(torch.float32).cpu().numpy())
    
    def on_predict_epoch_end(self):
        """save decoded results"""
        self.decoded_results = np.concatenate(self.decoded_results, axis=0)

        for i in range(self.decoded_results.shape[2]):
            var_data = self.decoded_results[:, :, i]
            save_path = os.path.join(self.save_path, f"{var_list[i]}.memmap")
            memmap_file = np.memmap(save_path, mode='w+', dtype=np.float32, shape=var_data.shape)
            memmap_file[:] = var_data[:]
            memmap_file.flush()
            print(f"var {var_list[i]} saved to {save_path}, shape {var_data.shape}")
        
        print(f"decode complete, saved to {self.save_path}")


def decode_latent(file_path, data_shape, save_path):
    batch_size = 2 # smaller than sampling size due to memory limitations
    val_loader = latent_dataloader(batch_size=batch_size, file_path=file_path, data_shape=data_shape)
    decoders_dict = load_all_decoders()

    pl_model = DecodePLModule(decoder_dict=decoders_dict, save_path=save_path)

    trainer = pl.Trainer(
        accelerator="cuda",
        precision="bf16-mixed",
        devices=-1,
        strategy=DDPStrategy(process_group_backend="nccl", find_unused_parameters=False),
        default_root_dir="/public/home/qinbo/LatentDM/test_log",
    )
    trainer.predict(pl_model, dataloaders=val_loader)
    print(f"file {file_path} decode complete")


# ===================== main =====================

def sample_and_decode():
    cfg_name = 'test_sampling'
    cfg = config.get_config(cfg_name)
    
    val_loader = get_dataloader_Autoregressive_wddiff_ALLVAR_sampling(
        batch_size=cfg["batch_size"],
        history=cfg["history_days"]
    )
    
    print(f"loading checkpoints: {cfg['ckpt_path']}")
    
    decode_root_dir = cfg["decode_save_path"]
    os.makedirs(decode_root_dir, exist_ok=True)
    
    # Trainer
    sample_trainer = pl.Trainer(
        accelerator="cuda",
        devices=cfg["devices"],
        precision="bf16-mixed",
        strategy=DDPStrategy(process_group_backend="nccl", find_unused_parameters=False),
        log_every_n_steps=10,
        default_root_dir=cfg["log_dir"],
    )
    
    # sampling all ensemble members
    for sample_id in range(cfg["sample_id_start"], cfg["sample_id_end"], 1):
        print(f"\n{'='*50}")
        print(f"Starting ID: {sample_id}")
        print(f"{'='*50}")
        
        # 1. sampling
        print(f"\n--- step 1: sampling in latent space ---")
        model = DiffusionModule(cfg)
        model.sample_id = sample_id
        model.pred_results = []
        model.true_results = []
        
        sample_trainer.test(model, val_loader)
        
        latent_file_path = os.path.join(
            model.test_save_path, 
            f"{cfg['exp_name']}_sample_{sample_id}.memmap"
        )
        data_shape = np.concatenate(model.pred_results, axis=0).shape
        
        # 2. decode
        print(f"\n--- step 2: decode ---")
        decode_save_path = os.path.join(decode_root_dir, f"{cfg['exp_name']}_sample_{sample_id}")
        
        torch.cuda.empty_cache()
        
        decode_latent(
            file_path=latent_file_path,
            data_shape=data_shape,
            save_path=decode_save_path
        )

        torch.cuda.empty_cache()
        
        print(f"\nEnsemble member {sample_id} sampling and decoding completed!")

    print(f"\nAll ensemble members processed!")


if __name__ == "__main__":
    sample_and_decode()