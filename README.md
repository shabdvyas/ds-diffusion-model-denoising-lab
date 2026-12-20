# Ds Diffusion Model Denoising Lab

![Python](https://img.shields.io/badge/Python-3.x-blue)

DDPM diffusion from scratch: beta schedule, forward noising q(x_t|x_0), a learned denoiser, and reverse sampling back to data-like points.

## Features

- Linear beta schedule with precomputed alphas, cumulative products and SNR table
- Closed-form forward noising q(x_t|x_0) on two Gaussian blobs
- Tiny linear denoiser trained by SGD on the noise-prediction objective
- Full DDPM reverse sampling chain from pure Gaussian noise
- Reconstruction MSE at several timesteps, untrained vs trained

## How to run

```bash
python3 ds_diffusion_model_denoising_lab.py
```

## Author

Shabd Vyas — AI Engineer
Website: https://shabdvyas.in
LinkedIn: https://www.linkedin.com/in/shabdvyas
