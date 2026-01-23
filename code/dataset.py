import os
import torch
import numpy as np
from datetime import datetime, timedelta
from torch.utils.data import DataLoader, Dataset

# dataset and dataloader for stage1 VQVAE model training
class Dataset_MINMAX_kindvar(Dataset):
    def __init__(self, type, kind):
        kindvar_mapping = {
            'q': 'specific_humidity', 't': 'temperature', 'u': 'u_component_of_wind', 'v': 'v_component_of_wind', 'z': 'geopotential'
        }
        data_shape = (13514, 13, 121, 240) if type == 'train' else (731, 13, 121, 240)
        self.data = np.memmap(f"/public/home/qinbo/VQModel/data/processed_minmax99_varlevel/{kindvar_mapping[kind]}_{type}.memmap", dtype='float32', mode='r', shape=data_shape)

        self.length = len(self.data)
        print(self.length)
        print(self.data.shape)
        
    def __len__(self):
        return self.length
        
    def __getitem__(self, idx):
        # x = self.data[idx]
        x = torch.from_numpy(self.data[idx][:, :120].copy()).float() # shape torch.Size([1, 120, 240])
        return x

def get_dataloader_kindvar(type, batch_size, kind='t', num_workers=4, **kwargs):
    dataset = Dataset_MINMAX_kindvar(type, kind)
    suffle = True if type == 'train' else False
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=suffle, num_workers=num_workers)
    return dataloader



## dataset and dataloader for stage2 diffusion model training
class Dataset_Autoregressive_wddiff_ALLVAR(Dataset):
    def __init__(self, type, history=2):
        super(Dataset_Autoregressive_wddiff_ALLVAR, self).__init__()
        self.type = type
        self.history_days = history  # Historical days to include
        self.future_days = 2   # Future days to include
        self.window_length = self.history_days + self.future_days
        
        # Base data shape for main atmospheric variables
        base_data_shape = (13514, 8, 30, 60) if self.type == 'train' else (731, 8, 30, 60)  # train 1979-2015, valid 2016-2017    
        self.data = {}
        
        # Load atmospheric variables (same shape as before)
        self.variables = ['q', 't', 'u', 'v', 'z']
        for var in self.variables:
            memmap_array = np.memmap( f"/public/home/qinbo/VQModel2/vqvae_latents/{var}_latent_{self.type}.memmap", dtype=np.float32, mode='r', shape=base_data_shape )
            self.data[var] = memmap_array
        
        # Load surface variables with different shapes
        self.variables_sfc = ['sfc_ocean', 'sfc_land_st', 'sfc_land_sm', 'sfc_atm', 'sfc_flux', 'sfc_olr', 'sfc_tp']
        
        # Group variables by their shapes
        sfc_shape_4ch = ['sfc_ocean', 'sfc_land_st', 'sfc_land_sm', 'sfc_atm', 'sfc_flux']  # 4-channel variables
        sfc_shape_2ch = ['sfc_olr', 'sfc_tp']  # 2-channel variables
        
        # Load 4-channel surface variables
        shape_4ch = (base_data_shape[0], 4, base_data_shape[2], base_data_shape[3])
        for var in sfc_shape_4ch:
            memmap_array = np.memmap( f"/public/home/qinbo/VQModel2/vqvae_latents/{var}_latent_{self.type}.memmap", dtype=np.float32, mode='r', shape=shape_4ch )
            self.data[var] = memmap_array
        
        # Load 2-channel surface variables
        shape_2ch = (base_data_shape[0], 2, base_data_shape[2], base_data_shape[3])
        for var in sfc_shape_2ch:
            memmap_array = np.memmap(f"/public/home/qinbo/VQModel2/vqvae_latents/{var}_latent_{self.type}.memmap", dtype=np.float32, mode='r', shape=shape_2ch)
            self.data[var] = memmap_array
        
        # Load timecode data
        timecode_shape = shape_2ch  # Same shape as 2-channel variables
        memmap_array = np.memmap( f"/public/home/qinbo/VQModel/vqvae_latents/timecode_latent_{self.type}.memmap", dtype=np.float32, mode='r', shape=timecode_shape )
        self.data['timecode'] = memmap_array

        # for k, v in self.data.items():
        #     print(f'{k}: {v.shape}')

        # Update length to account for historical and future data
        self.length = base_data_shape[0] - self.window_length  # Ensure there's enough data for both history and future
        print(self.length)

    def __len__(self):
        return self.length
        
    def __getitem__(self, idx):
        sample_list = []
        # Add atmospheric variables
        for var in self.variables:
            slice_data = self.data[var][idx:idx+self.window_length] # (his, future)
            sample_list.append(slice_data)
        # Add specific surface and timecode variables for sample
        for var in ['sfc_atm', 'sfc_olr', 'sfc_tp']:
            slice_data = self.data[var][idx:idx+self.window_length]
            sample_list.append(slice_data)
        for var in ['sfc_ocean', 'sfc_land_st', 'sfc_land_sm', 'sfc_flux']:
            slice_data = self.data[var][idx:idx+self.window_length]
            sample_list.append(slice_data)
        sample = np.concatenate(sample_list, axis=1)

        timecode = self.data['timecode'][idx:idx+self.window_length, :, 0, 0]
        
        return sample, timecode

def get_dataloader_Autoregressive_wddiff_ALLVAR(type, batch_size, num_workers=4, history=2):
    dataset = Dataset_Autoregressive_wddiff_ALLVAR(type, history=history)
    shuffle = True if type == 'train' else False
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return dataloader





## dataset and dataloader for sampling
class Dataset_Autoregressive_wddiff_ALLVAR_sampling(Dataset):
    def __init__(self, history=2):
        super(Dataset_Autoregressive_wddiff_ALLVAR_sampling, self).__init__()
        self.history_days = history  # Historical days to include
        self.future_days = 46   # Future days to include
        self.window_length = self.history_days + self.future_days
        
        # Base data shape for main atmospheric variables
        base_data_shape = (1461, 8, 30, 60) # test sampling 2018-2021    
        self.data = {}
        
        # Load atmospheric variables (same shape as before)
        self.variables = ['q', 't', 'u', 'v', 'z']
        for var in self.variables:
            memmap_array = np.memmap( f"/public/home/qinbo/VQModel2/vqvae_latents/{var}_latent_test.memmap", dtype=np.float32, mode='r', shape=base_data_shape )
            self.data[var] = memmap_array
        
        # Load surface variables with different shapes
        self.variables_sfc = ['sfc_ocean', 'sfc_land_st', 'sfc_land_sm', 'sfc_atm', 'sfc_flux', 'sfc_olr', 'sfc_tp']
        
        # Group variables by their shapes
        sfc_shape_4ch = ['sfc_ocean', 'sfc_land_st', 'sfc_land_sm', 'sfc_atm', 'sfc_flux']  # 4-channel variables
        sfc_shape_2ch = ['sfc_olr', 'sfc_tp']  # 2-channel variables
        
        # Load 4-channel surface variables
        shape_4ch = (base_data_shape[0], 4, base_data_shape[2], base_data_shape[3])
        for var in sfc_shape_4ch:
            memmap_array = np.memmap( f"/public/home/qinbo/VQModel2/vqvae_latents/{var}_latent_test.memmap", dtype=np.float32, mode='r', shape=shape_4ch )
            self.data[var] = memmap_array
        
        # Load 2-channel surface variables
        shape_2ch = (base_data_shape[0], 2, base_data_shape[2], base_data_shape[3])
        for var in sfc_shape_2ch:
            memmap_array = np.memmap(f"/public/home/qinbo/VQModel2/vqvae_latents/{var}_latent_test.memmap", dtype=np.float32, mode='r', shape=shape_2ch)
            self.data[var] = memmap_array
        
        # Load timecode data
        timecode_shape = shape_2ch  # Same shape as 2-channel variables
        memmap_array = np.memmap( f"/public/home/qinbo/VQModel/vqvae_latents/timecode_latent_test.memmap", dtype=np.float32, mode='r', shape=timecode_shape )
        self.data['timecode'] = memmap_array

        # for k, v in self.data.items():
        #     print(f'{k}: {v.shape}')

        # Update length to account for historical and future data
        self.length = base_data_shape[0] - self.window_length  # Ensure there's enough data for both history and future
        print(self.length)

    def __len__(self):
        return self.length
        
    def __getitem__(self, idx):
        sample_list = []
        # Add atmospheric variables
        for var in self.variables:
            slice_data = self.data[var][idx:idx+self.window_length] # (his, future)
            sample_list.append(slice_data)
        # Add specific surface and timecode variables for sample
        for var in ['sfc_atm', 'sfc_olr', 'sfc_tp']:
            slice_data = self.data[var][idx:idx+self.window_length]
            sample_list.append(slice_data)
        for var in ['sfc_ocean', 'sfc_land_st', 'sfc_land_sm', 'sfc_flux']:
            slice_data = self.data[var][idx:idx+self.window_length]
            sample_list.append(slice_data)
        sample = np.concatenate(sample_list, axis=1)

        timecode = self.data['timecode'][idx:idx+self.window_length, :, 0, 0]
        
        return sample, timecode

def get_dataloader_Autoregressive_wddiff_ALLVAR_sampling(batch_size, num_workers=4, history=2):
    dataset = Dataset_Autoregressive_wddiff_ALLVAR_sampling(history=history)
    shuffle = False
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return dataloader