#!/usr/bin/env python3
"""Standalone denoiser training script for overnight runs.

Trains the physics-aware U-Net denoiser on ground-truth velocity fields
using the built-in DenoiserTrainer API.

Usage:
    python scripts/train_denoiser_overnight.py --device mps --epochs 200
    python scripts/train_denoiser_overnight.py --device cpu --epochs 200
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from videopde.config import DataConfig, DenoiserConfig, PipelineConfig, load_config
from videopde.denoiser import DenoiserTrainer


def main():
    parser = argparse.ArgumentParser(description="Train physics-aware denoiser")
    parser.add_argument("--device", type=str, default="mps",
                        help="Device: mps, cuda, or cpu")
    parser.add_argument("--epochs", type=int, default=200,
                        help="Number of training epochs")
    parser.add_argument("--config", type=str, default="configs/synthetic_re100.yaml",
                        help="Config file to use as base")
    parser.add_argument("--data-dir", type=str, default="data/synthetic",
                        help="Path to synthetic data directory")
    parser.add_argument("--re", type=int, default=100,
                        help="Reynolds number to train on")
    parser.add_argument("--output-dir", type=str, default="outputs/denoiser",
                        help="Directory to save model and results")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Test device
    device = args.device
    if device == "mps":
        if not torch.backends.mps.is_available():
            print("MPS not available, falling back to CPU")
            device = "cpu"
        else:
            try:
                x = torch.randn(2, 2, 16, 16, 10, device="mps")
                y = torch.nn.functional.conv3d(
                    x, torch.randn(2, 2, 3, 3, 3, device="mps"), padding=1
                )
                _ = y.sum().backward()
                print("MPS Conv3d forward+backward: OK")
            except Exception as e:
                print(f"MPS Conv3d failed: {e}")
                print("Falling back to CPU")
                device = "cpu"

    # Load config and override settings
    cfg = load_config(args.config)
    cfg.device = device
    cfg.denoiser.num_epochs = args.epochs
    cfg.denoiser.noise_levels = (0.05, 0.1, 0.15, 0.2)

    # Load ground truth velocity
    from videopde.utils.synthetic_renderer import load_ground_truth

    data_path = Path(args.data_dir) / f"re{args.re}" / "ground_truth.npz"
    data = load_ground_truth(data_path)
    vel_comps = data["velocity_components"]
    velocity = np.stack(vel_comps, axis=-1)  # (*spatial, T, D)

    dt = float(data["time"][1] - data["time"][0])
    domain_size = data["domain_size"]
    N = vel_comps[0].shape[0]
    T = vel_comps[0].shape[-1]

    # Update config to match actual data
    cfg.data.grid_resolution = (N, N)
    cfg.data.time_steps = T
    cfg.data.dt = dt
    cfg.data.domain_size = (domain_size, domain_size)

    print(f"\n{'='*60}")
    print(f"  Denoiser Training")
    print(f"  Device:       {device}")
    print(f"  Epochs:       {args.epochs}")
    print(f"  Re:           {args.re}")
    print(f"  Data shape:   {velocity.shape}")
    print(f"  Noise levels: {cfg.denoiser.noise_levels}")
    print(f"  Output:       {output_dir}")
    print(f"{'='*60}\n")

    # Create trainer
    trainer = DenoiserTrainer(cfg, model_type="unet", device=device)
    total_params = sum(p.numel() for p in trainer.model.parameters())
    print(f"  Model: PhysicsDenoiserUNet ({total_params:,} parameters)")

    # Estimate memory
    batch_size = len(cfg.denoiser.noise_levels)
    mem_mb = batch_size * 2 * N * N * T * 4 / 1e6  # float32
    print(f"  Batch memory estimate: {mem_mb:.0f} MB ({batch_size} noise levels)")
    print()

    # Train using the built-in trainer
    t_start = time.time()
    best_loss = float("inf")

    try:
        noise_levels = cfg.denoiser.noise_levels
        trainer.model.train()

        for epoch in range(args.epochs):
            epoch_start = time.time()

            # Fresh noise each epoch
            noisy, clean = trainer.prepare_training_data(
                velocity, noise_levels, seed=42 + epoch
            )

            trainer.optimizer.zero_grad()
            denoised = trainer.model(noisy)
            total, components = trainer.loss_fn(denoised, clean, return_components=True)
            total.backward()
            trainer.optimizer.step()
            trainer.scheduler.step(components["recon"])

            loss_val = total.item()
            epoch_time = time.time() - epoch_start
            elapsed = time.time() - t_start

            if loss_val < best_loss:
                best_loss = loss_val
                trainer.save_checkpoint(str(output_dir / "best_model.pt"))

            if (epoch + 1) % 10 == 0 or epoch == 0:
                lr = trainer.optimizer.param_groups[0]["lr"]
                print(
                    f"  Epoch {epoch+1:4d}/{args.epochs} | "
                    f"total={loss_val:.6f} | "
                    f"recon={components['recon']:.6f} | "
                    f"div={components['div']:.6f} | "
                    f"lr={lr:.2e} | "
                    f"{epoch_time:.1f}s/ep | "
                    f"elapsed={elapsed:.0f}s"
                )

            # Free tensors to reduce memory pressure
            del noisy, clean, denoised, total
            if device == "mps":
                torch.mps.empty_cache()

    except KeyboardInterrupt:
        print("\n  Training interrupted.")
    except RuntimeError as e:
        if "MPS" in str(e) or "mps" in str(e) or "out of memory" in str(e).lower():
            print(f"\n  Device error: {e}")
            print("  Restart with: --device cpu")
            return
        raise

    # Save final
    trainer.save_checkpoint(str(output_dir / "final_model.pt"))
    total_time = time.time() - t_start

    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Total time:   {total_time:.0f}s ({total_time/3600:.1f}h)")
    print(f"  Best loss:    {best_loss:.6f}")
    print(f"  Saved:        {output_dir}/best_model.pt")
    print(f"{'='*60}")

    # Quick evaluation
    print("\n  Evaluating denoiser quality...")
    trainer.model.eval()
    rng = np.random.RandomState(999)

    for noise_pct in [0.05, 0.10, 0.20]:
        noise = noise_pct * velocity.std() * rng.randn(*velocity.shape)
        noisy_vel = velocity + noise
        with torch.no_grad():
            denoised_vel = trainer.denoise(noisy_vel)

        mse_noisy = np.mean((noisy_vel - velocity) ** 2)
        mse_denoised = np.mean((denoised_vel - velocity) ** 2)
        snr_improvement = 10 * np.log10(mse_noisy / (mse_denoised + 1e-30))
        print(
            f"    Noise={noise_pct*100:.0f}%: "
            f"MSE(noisy)={mse_noisy:.6f}, "
            f"MSE(denoised)={mse_denoised:.6f}, "
            f"SNR improvement={snr_improvement:.1f} dB"
        )


if __name__ == "__main__":
    main()
