# vq-vae training
vqvae_config = { 
    "category": "kindvar",
    "batch_size": 4,
    "max_epochs": 200,
    "accumulate_grad_batches": 1,
    "lr": 1e-4,
    "in_channels": 13,
    "out_channels": 13,

    # VQModel
    "down_block_types":["DownEncoderBlock2D", "AttnDownEncoderBlock2D", "AttnDownEncoderBlock2D"],
    "up_block_types":["AttnUpDecoderBlock2D", 'AttnUpDecoderBlock2D', "UpDecoderBlock2D"],
    "block_out_channels": [256, 512, 512],
    "latent_channels": 8,
    "num_vq_embeddings": int(1.5*2**20),
    "norm_num_groups": 8,
    "vq_embed_dim": 8,
    "layers_per_block": 4,

    "devices": -1,
    "log_dir": "",
    "save_dir": "",

}


# diffusion model training
diffusion_unipc = {
    "batch_size": 8,
    "max_epochs": 150,
    "accumulate_grad_batches": 1,
    "lr": 1e-4,
    'num_train_timesteps': 1000,
    'unipc_steps': 15,

    # config
    "in_channels_atm": 3*48,
    "in_channels_bound": 3*16,
    "out_channels": 48 + 16,
    
    "num_attention_heads": 8,
    "attention_head_dim": 128,
    "num_layers": 20,
    "num_layers_encoder": 6,
    "num_layers_decoder": 10,
    
    "sample_size": (30, 60),
    "patch_size": (1, 1),

    "devices": -1,
    "log_dir": "",
    "save_dir": "",
}


# test sampling
test_config = {
    "batch_size": 9,
    "max_epochs": 1,
    "lr": 1e-4,
    
    "num_train_timesteps": 1000,
    "unipc_steps": 15,
    
    "in_channels_atm": 3 * 48,      # 144
    "in_channels_bound": 3 * 16,    # 48
    "out_channels": 48 + 16,        # 64
    
    "num_attention_heads": 8,
    "attention_head_dim": 128,
    "num_layers": 20,
    "num_layers_encoder": 6,
    "num_layers_decoder": 10,
    
    "sample_size": (30, 60),
    "patch_size": (1, 1),
    
    "history_days": 2,              # history days
    "forecast_days": 45,            # forecast days
    "sample_id_start": 1,           # member ID start
    "sample_id_end": 51,            # member ID end (not included)
    
    # paths
    "ckpt_path": "checkpoints/xxx.ckpt",
    "test_save_path": "",
    "decode_save_path": "",
    "log_dir": "test_log",
    "exp_name": "exp_sample_45d",
    
    # device
    "devices": -1,
}



# get_config fuction
def get_config(cfg_name: str):
    """
    return: config dict according to cfg_name
    """
    if cfg_name == "diffusion_unipc":
        return diffusion_unipc
    elif cfg_name == "vqvae_kindvar":
        return vqvae_config
    elif cfg_name == "test_sampling":
        return test_config
    else:
        raise ValueError(f"Unknown category: {cfg_name}")