import torch
import torch.nn.functional as F
import glob
import os
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy
from diffusers import VQModel
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import CosineAnnealingLR
import config
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
from dataset import get_dataloader_kindvar
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy 
from utils import compute_weighted_rmse

def create_dataloaders_kindvar(batch_size, name):
    train_loader = get_dataloader_kindvar(type='train', batch_size=batch_size, kind=name)  
    val_loader   = get_dataloader_kindvar(type='valid', batch_size=batch_size,  kind=name)   
    return train_loader, val_loader

class LitVQModel(pl.LightningModule):
    def __init__(self, cfg):
        """
        cfg: dict of hyperparams
        """
        super().__init__()
        self.save_hyperparameters(cfg)

        self.vqvae = VQModel(
            in_channels=cfg["in_channels"],
            out_channels=cfg["out_channels"],
            down_block_types=tuple(cfg["down_block_types"]),
            up_block_types=tuple(cfg["up_block_types"]),
            block_out_channels=tuple(cfg["block_out_channels"]),
            latent_channels=cfg["latent_channels"],
            num_vq_embeddings=cfg["num_vq_embeddings"],
            norm_num_groups=cfg["norm_num_groups"],
            vq_embed_dim=cfg["vq_embed_dim"],
            layers_per_block=cfg["layers_per_block"],
        )
        self.lr = cfg["lr"]
        self.max_epochs = cfg['max_epochs']

        # pretrained_state_dict = torch.load(cfg['ckpt_path'], map_location="cpu")['state_dict']
        # pretrained_state_dict_rm_vqvae = {}
        # for k, v in pretrained_state_dict.items():
        #     pretrained_state_dict_rm_vqvae[k[6:]] = v
        # miss_keys, unexpect_keys = self.vqvae.load_state_dict(pretrained_state_dict_rm_vqvae, strict=True)

    def forward(self, x):
        outputs = self.vqvae(x)
        if isinstance(outputs, dict):
            return outputs["sample"]
        else:
            return outputs[0]

    def training_step(self, batch, batch_idx):
        outputs = self.vqvae(batch, return_dict=False)
        recon, codebook_loss = outputs[0], outputs[1]
        # recon_loss = F.mse_loss(recon, batch)
        recon_loss = compute_weighted_rmse(recon, batch)
        total_loss = recon_loss + codebook_loss
        self.log("train_loss", total_loss, prog_bar=True)
        self.log("train_recon_loss", recon_loss, prog_bar=True)
        self.log("train_codebook_loss", codebook_loss, prog_bar=True)
        return total_loss

    def validation_step(self, batch, batch_idx):
        outputs = self.vqvae(batch, return_dict=False)
        recon, codebook_loss = outputs[0], outputs[1]
        # recon_loss = F.mse_loss(recon, batch)
        recon_loss = compute_weighted_rmse(recon, batch)
        val_loss = recon_loss + codebook_loss
        self.log("val_loss", val_loss, prog_bar=True)
        self.log("val_recon_loss", recon_loss, prog_bar=True)
        self.log("val_codebook_loss", codebook_loss, prog_bar=True)
        return val_loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-2)
        scheduler = CosineAnnealingLR(optimizer, T_max=int(self.max_epochs), eta_min=5e-6)
        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler
        }

# visualization callback
class ReconstructionCallback(Callback):
    def __init__(self, train_loader, val_loader, category="t", model_name="default", save_dir="./recon_vis"):
        super().__init__()
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.category     = category
        self.model_name   = model_name
        self.save_dir     = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.vis_channels = [-1]

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        device = pl_module.device
        train_batch = next(iter(self.train_loader)).to(device)
        val_batch   = next(iter(self.val_loader)).to(device)

        with torch.no_grad():
            train_outputs = pl_module.vqvae(train_batch, return_dict=False)
            train_recon   = train_outputs[0]
            val_outputs   = pl_module.vqvae(val_batch, return_dict=False)
            val_recon     = val_outputs[0]

        epoch_idx = trainer.current_epoch
        self._plot_and_save(train_batch[0], train_recon[0], epoch_idx, "train")
        self._plot_and_save(val_batch[0],   val_recon[0],   epoch_idx, "val")

    def _plot_and_save(self, ori, rec, epoch_idx, tag="train"):
        for ch in self.vis_channels:
            ori_np = ori[ch].detach().cpu().numpy()
            rec_np = rec[ch].detach().cpu().numpy()

            plt.figure(figsize=(10,4))
            plt.subplot(1,2,1)
            plt.title(f"{tag}_epoch{epoch_idx}_ch{ch}_ori")
            plt.imshow(ori_np, cmap="Spectral_r", vmax=1, vmin=0)
            plt.axis("off")

            plt.subplot(1,2,2)
            plt.title(f"{tag}_epoch{epoch_idx}_ch{ch}_recon")
            plt.imshow(rec_np, cmap="Spectral_r", vmax=1, vmin=0)
            plt.axis("off")

            filename = f"{self.category}_{self.model_name}_{tag}_epoch{epoch_idx}_ch{ch}_hh.png"
            plt.savefig(os.path.join(self.save_dir, filename), dpi=300, bbox_inches="tight")
            plt.close()


def main():
    selected_category = "t" # Here take 13 levels temperature as an example

    cfg = config.get_config('vqvae_kindvar')  # config dict
    cfg["category"] = (f'kindvar_{selected_category}')
    cfg["save_dir"] = (f"/public/home/qinbo/VQModel2/plot/kindvar/{selected_category}")
    # cfg["ckpt_path"] = glob.glob(glob.escape('/public/home/qinbo/VQModel2/lightning_logs_kindvar/lightning_logs/version_2149268/checkpoints/t_str[256, 256, 512]_lat8_emb1887436-epoch=98-val_l') + '*.ckpt')[0]
    # print(cfg["ckpt_path"])

    train_loader, val_loader = create_dataloaders_kindvar(cfg["batch_size"], selected_category)

    # construct model_name
    model_name = (f"{selected_category}_str{cfg['block_out_channels']}_lat{cfg['latent_channels']}"
                f"_emb{cfg['num_vq_embeddings']}")
    model = LitVQModel(cfg)

    # callbacks
    recon_callback = ReconstructionCallback(
        train_loader,
        val_loader,
        category=f"{cfg['category']}",
        model_name=model_name,
        save_dir=cfg["save_dir"]
    )

    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        filename=f"{model_name}-{{epoch:02d}}-{{val_loss:.6f}}",
        save_top_k=5,
        mode="min"
    )

    # Trainer
    trainer = pl.Trainer(
        max_epochs=cfg["max_epochs"],
        accumulate_grad_batches=cfg["accumulate_grad_batches"],
        accelerator="cuda",
        # precision=16,  # fp16
        devices=cfg["devices"],
        strategy=DDPStrategy(process_group_backend="nccl"),
        callbacks=[checkpoint_callback, recon_callback],
        log_every_n_steps=10,
        default_root_dir=cfg["log_dir"],
    )

    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()
