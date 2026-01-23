# TianXing-S2S 🌍

The official implementation of TianXing-S2S.

- 📄 arXiv paper: [https://doi.org/10.48550/arXiv.2512.12545](https://doi.org/10.48550/arXiv.2512.12545)
- 💻 source code: [https://github.com/yuxuan-9909/TianXing-S2S](https://github.com/yuxuan-9909/TianXing-S2S/tree/main)
- 📦 data archive: [https://huggingface.co/datasets/yuxuan9909/Forecast_TianXing-S2S_samples_2018_2021](https://huggingface.co/datasets/yuxuan9909/Forecast_TianXing-S2S_samples_2018_2021/tree/main)

---

## 🔬 Abstract

Accurate subseasonal-to-seasonal (S2S) prediction of extreme events is critical for resource planning and disaster mitigation under accelerating climate change. However, such predictions remain challenging due to complex multi-sphere interactions and intrinsic atmospheric uncertainty. Here we present TianXing-S2S, a multi-sphere coupled probabilistic model for global S2S daily ensemble forecast. TianXing-S2S first encodes diverse multi-sphere predictors into a compact latent space, then employs a diffusion model to generate daily ensemble forecasts. A novel coupling module based on optimal transport (OT) is incorporated in the denoiser to optimize the interactions between atmospheric and multi-sphere boundary conditions. Across key atmospheric variables, TianXing-S2S outperforms both the European Centre for Medium-Range Weather Forecasts (ECMWF) S2S system and FuXi-S2S in 45-day daily-mean ensemble forecasts at 1.5°×1.5° resolution. Our model achieves skillful subseasonal prediction of extreme events including heat waves and anomalous precipitation, identifying soil moisture as a critical precursor signal. Furthermore, we demonstrate that TianXing-S2S can generate stable rollout forecasts up to 180 days, establishing a robust framework for S2S research in a warming world.

---

## 🗂️ Repository Structure

```
.
├── code/                                    # Core model and training scripts
│   └── model/
│       ├── diffusion_model.py               # Diffusion model architecture
│       ├── config.py                        # Hyperparameter configurations
│       ├── dataset.py                       # Data loading and preprocessing
│       ├── test_sample_45d.py               # Inference script for 45-day ensemble forecasts
│       ├── train_diffusion.py               # Stage 2: Diffusion model training
│       ├── train_vqvae.py                   # Stage 1: VQVAE training
│       └── utils.py                         # Utility functions
├── data/                                    # Figures and sample data
│   ├── extreme_events/                      # Extreme event case study visualizations
│   ├── long_term_forecast/                  # 180-day extended forecast animations
│   ├── statistical_metrics/                 # CRPS scorecard figures
│   └── test_samples/                        # Sample forecast outputs
├── environment/                             # Environment configuration
│   └── requirements.txt                     # Python dependencies
└── README.md
```

---

## 🚀 Usage

**Stage 1: VQVAE Training**
```bash
python code/train_vqvae.py
```

**Stage 2: Diffusion Model Training**
```bash
python code/train_diffusion.py
```

**Inference:** After training, run the following script to generate 45-day ensemble forecasts:
```bash
python code/test_sample_45d.py
```


---

## ✨ Highlights

**1. Superior Statistical Performance**

TianXing-S2S outperforms the ECMWF S2S ensemble across key atmospheric variables. The CRPS scorecards below show relative improvements (blue) as a function of lead time (days 11–45) for specific humidity (Q), temperature (T), zonal wind (U), meridional wind (V), geopotential height (Z), and surface variables (T2M, U10, V10, MSLP, OLR, TP).

<p align="center">
  <img src="data/statistical_metrics/crps_scorecard.png" width="95%">
</p>

**2. Skillful Extreme Event Prediction**

TianXing-S2S demonstrates exceptional skill in predicting the East Asian heat wave over the Sichuan Basin (August 29 – September 4, 2018) at 4-week lead time. 

<p align="center">
  <img src="data/extreme_events/heatwave_20180829.png" width="95%">
</p>

The diverse ensemble members effectively capture the inherent uncertainty in subseasonal heat wave prediction.

<p align="center">
  <img src="data/extreme_events/heatwave_20180829_ens.png" width="82%">
</p>

**3. Stable 180-Day Forecasts**

TianXing-S2S demonstrates long-term stability in autoregressive rollout forecasts up to 180 days, overcoming the common issue of climatological drift and pattern collapse in data-driven models. The animation below shows the 2-meter temperature (T2M) forecast initialized on April 18, 2018, where the model preserves physically coherent spatial structures and accurately reproduces seasonal progression throughout the extended period.

<p align="center">
  <img src="data/long_term_forecast/180day_forecast_20180818.gif" width="95%">
</p>

---
## 🤝 Acknowledgments

We gratefully acknowledge the following data sources and research teams:

- **ECMWF** for providing access to the ERA5 reanalysis dataset and the S2S reforecast database
- **NOAA Physical Sciences Laboratory (PSL)** for making available the OMI EOF patterns data
- **FuXi-S2S research team** for making their forecast data publicly accessible
- **WeatherBench2 archive** for convenient data access

The availability and quality of these datasets are instrumental in facilitating the comprehensive analyses presented in this study.

---

## 📧 Contact

For questions or collaboration, please contact the authors.