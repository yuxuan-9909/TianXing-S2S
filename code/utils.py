import config
import glob
import torch
from diffusers import VQModel 

var_list = [
    # q 0–12
    "q_0",  "q_1",  "q_2",  "q_3",  "q_4",  "q_5",  "q_6", "q_7",  "q_8",  "q_9",  "q_10", "q_11", "q_12",
    # t 0–12
    "t_0",  "t_1",  "t_2",  "t_3",  "t_4",  "t_5",  "t_6", "t_7",  "t_8",  "t_9",  "t_10", "t_11", "t_12",
    # u 0–12
    "u_0",  "u_1",  "u_2",  "u_3",  "u_4",  "u_5",  "u_6", "u_7",  "u_8",  "u_9",  "u_10", "u_11", "u_12",
    # v 0–12
    "v_0",  "v_1",  "v_2",  "v_3",  "v_4",  "v_5",  "v_6", "v_7",  "v_8",  "v_9",  "v_10", "v_11", "v_12",
    # z 0–12
    "z_0",  "z_1",  "z_2",  "z_3",  "z_4",  "z_5",  "z_6", "z_7",  "z_8",  "z_9",  "z_10", "z_11", "z_12",
    # surface variables
    "sfc_t2m", "sfc_u10", "sfc_v10", "sfc_mslp", "sfc_olr", "sfc_tp",

]


def load_vae_decoder(cfg, ckpt_bury_path):
    cfg_vae = cfg
    vae = VQModel(
        in_channels=cfg_vae["in_channels"],
        out_channels=cfg_vae["out_channels"],
        down_block_types=cfg_vae["down_block_types"],
        up_block_types=cfg_vae["up_block_types"],
        block_out_channels=cfg_vae["block_out_channels"],
        latent_channels=cfg_vae["latent_channels"],
        num_vq_embeddings=cfg_vae["num_vq_embeddings"],
        norm_num_groups=cfg_vae["norm_num_groups"],
        layers_per_block=cfg_vae["layers_per_block"],
    )
    
    ckpt_path = glob.glob(glob.escape(ckpt_bury_path) + '*.ckpt')[0]
    pretrained_state_dict = torch.load(ckpt_path, map_location="cpu")['state_dict']
    
    pretrained_state_dict_rm_vqvae = {}
    for k, v in pretrained_state_dict.items():
        pretrained_state_dict_rm_vqvae[k[6:]] = v
    
    miss_keys, unexpect_keys = vae.load_state_dict(pretrained_state_dict_rm_vqvae, strict=True)
    return vae

def load_all_decoders():
    decoder_dict = {}
    # pl vars
    pl_var_kinds = ['q', 't', 'u', 'v', 'z']
    for var_kind in pl_var_kinds:
        cfg = config.get_config('kindvar')
        decoder_dict[var_kind] = load_vae_decoder(cfg, f"/public/home/qinbo/VQModel2/trained_models/{var_kind}_str[256, 256, 512]_lat8_emb1887436-epoch=")
    
    # sfc vars
    channel_mapping = {
        'sfc_ocean': ['sic', 'sst'],
        'sfc_land_sm': ['swl1', 'swl2', 'swl3'],
        'sfc_land_st': ['st1', 'st2', 'st3'],
        'sfc_atm': ['t2m', 'u10', 'v10', 'mslp'],
        'sfc_flux': ['lhf', 'shf'],
        'sfc_olr': ['olr'],
        'sfc_tp': ['tp']
    }
    sfc_var_kinds = ['sfc_ocean', 'sfc_land', 'sfc_atm', 'sfc_flux', 'sfc_olr', 'sfc_tp']
    for var_kind in sfc_var_kinds:
        cfg_name = 'kindvar_sfc_ot' if var_kind in ['sfc_olr', 'sfc_tp'] else 'kindvar_sfc_aolh'
        cfg = config.get_config(cfg_name)
        cfg["in_channels"] = len(channel_mapping[var_kind])
        cfg["out_channels"] = len(channel_mapping[var_kind])
        decoder_dict[var_kind] = load_vae_decoder(cfg, f"/public/home/qinbo/VQModel2/trained_models/{var_kind}_str")

    return decoder_dict


def compute_weighted_rmse(pred, true):
    """
    Args:
        pred: torch.Tensor, shape (B, C, H, W)
        true: torch.Tensor, shape (B, C, H, W)
    Return:
        rmse: torch.Tensor 
    """
    error = pred - true  # (B, C, H, W)
    latitudes = torch.linspace(-90, 90, pred.shape[-2])

    lat_weights = torch.cos(torch.deg2rad(latitudes)).to(error.device)  # (H,)
    lat_weights = lat_weights / lat_weights.mean() 

    lat_weights = lat_weights.view(1, 1, -1, 1)

    mse_weighted = (error ** 2) * lat_weights  # (B, C, H, W)
    mse_mean = mse_weighted.mean()

    return torch.sqrt(mse_mean)
