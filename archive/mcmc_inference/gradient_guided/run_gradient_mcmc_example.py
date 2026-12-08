"""
Example: Gradient-Guided MCMC with Latent Diffusion Model
===========================================================
This script demonstrates how to use gradient-guided MCMC for momentum inference
with the latent diffusion model, comparing it to standard random-walk MCMC.
"""

import sys
import os
import torch
import numpy as np
import time

# Add paths for imports
sys.path.append("/n/home11/zimani/latent-diffusion")
sys.path.append("/n/home11/zimani/reco_model/")

from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from gradient_guided_mcmc import (
	DifferentiableLDMGenerator,
	GradientGuidedMCMC,
	plot_gradient_mcmc_results
)

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def load_ldm_model(config_path, checkpoint_path, device='cuda'):
	"""Load the latent diffusion model."""
	print(f"Loading model from {checkpoint_path}...")
	config = OmegaConf.load(config_path)
	pl_sd = torch.load(checkpoint_path, map_location="cpu")
	sd = pl_sd["state_dict"]
	
	model = instantiate_from_config(config.model)
	model.load_state_dict(sd, strict=False)
	model.to(device)
	model.eval()
	
	return model, config


def simple_ldm_generator(model, device='cuda'):
	"""
	Create a simplified LDM generator function for gradient-guided MCMC.
	
	NOTE: For full gradient-based optimization, you need a differentiable
	sampling process. This is a simplified version that approximates the
	generation process in a way that maintains gradients.
	"""
	def generator(px, py, pz):
		"""
		Generate image from momentum (with optional gradient tracking).
		
		Args:
			px, py, pz: Momentum components (can be tensors with requires_grad=True)
		"""
		# Check if we need gradients
		needs_grad = (
			isinstance(px, torch.Tensor) and px.requires_grad or
			isinstance(py, torch.Tensor) and py.requires_grad or
			isinstance(pz, torch.Tensor) and pz.requires_grad
		)
		
		# Convert to tensors if needed
		if not isinstance(px, torch.Tensor):
			px = torch.tensor(px, dtype=torch.float32, device=device)
		if not isinstance(py, torch.Tensor):
			py = torch.tensor(py, dtype=torch.float32, device=device)
		if not isinstance(pz, torch.Tensor):
			pz = torch.tensor(pz, dtype=torch.float32, device=device)
		
		# Stack momentum vector
		momentum = torch.stack([px, py, pz]).unsqueeze(0)  # [1, 3]
		momentum_norm = momentum / 500.0  # Normalize
		
		if needs_grad:
			# Use gradient-enabled generation (simplified)
			with torch.enable_grad():
				# Get conditioning
				conditioning = model.get_learned_conditioning(momentum_norm)
				
				# For gradient flow, we use a simplified single-step generation
				# This is much faster but less accurate than full DDIM sampling
				shape = [
					model.model.diffusion_model.in_channels,
					model.model.diffusion_model.image_size,
					model.model.diffusion_model.image_size
				]
				
				# Start from random noise (deterministic for this momentum)
				torch.manual_seed(int(px.item() + py.item() + pz.item()) % 2**32)
				z = torch.randn([1] + shape, device=device)
				
				# Single denoising step (approximation for speed)
				t = torch.tensor([model.num_timesteps // 2], device=device)
				noise_pred = model.apply_model(z, t, conditioning)
				
				# Predict x0
				alpha_t = model.alphas_cumprod[t]
				pred_z0 = (z - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)
				
				# Decode to image space
				decoded = model.decode_first_stage(pred_z0)
				
				return decoded.squeeze()
		else:
			# Standard generation without gradients (full DDIM sampling)
			with torch.no_grad():
				# Use full DDIM sampling for better quality
				sampler = DDIMSampler(model)
				
				conditioning = model.get_learned_conditioning(momentum_norm)
				
				shape = [
					model.model.diffusion_model.in_channels,
					model.model.diffusion_model.image_size,
					model.model.diffusion_model.image_size
				]
				
				samples, _ = sampler.sample(
					S=50,  # DDIM steps
					conditioning=conditioning,
					batch_size=1,
					shape=shape,
					verbose=False,
					eta=0.0
				)
				
				decoded = model.decode_first_stage(samples)
				
				return decoded.squeeze()
	
	return generator


def run_gradient_mcmc_example():
	"""
	Run a complete example comparing gradient-guided MCMC to standard MCMC.
	"""
	print("=" * 70)
	print("Gradient-Guided MCMC for Momentum Inference")
	print("=" * 70)
	
	# Configuration
	config_path = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
	checkpoint_path = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
	device = 'cuda' if torch.cuda.is_available() else 'cpu'
	
	print(f"\nDevice: {device}")
	print(f"Config: {config_path}")
	print(f"Checkpoint: {checkpoint_path}")
	
	# Load model
	model, config = load_ldm_model(config_path, checkpoint_path, device)
	print("Model loaded successfully!")
	
	# Create generator function
	generator = simple_ldm_generator(model, device)
	
	# Define true momentum and generate target image
	true_momentum = (314.0, -126.4, 249.1)
	print(f"\nTrue momentum: {true_momentum}")
	print("Generating target image...")
	
	with torch.no_grad():
		target_image = generator(*true_momentum)
		# Apply threshold
		target_image[target_image < 0.05] = 0.0
	
	print(f"Target image shape: {target_image.shape}")
	print(f"Target image range: [{target_image.min():.4f}, {target_image.max():.4f}]")
	
	# Initialize gradient-guided MCMC
	grad_mcmc = GradientGuidedMCMC(generator, device=device)
	
	# Run gradient-guided MCMC
	print("\n" + "=" * 70)
	print("Running Gradient-Guided MCMC")
	print("=" * 70)
	
	start_time = time.time()
	results = grad_mcmc.run_gradient_mcmc(
		target_img=target_image,
		initial_momentum=(0.0, 0.0, 0.0),  # Start from origin
		n_iterations=100,
		learning_rate=10.0,  # Learning rate for gradient descent
		lr_decay=0.95,  # Decay LR each iteration
		gradient_clip=50.0,  # Clip large gradients
		mcmc_step_size=20.0,  # Step size for MCMC exploration
		mcmc_frequency=10,  # Do MCMC every 10 iterations
		temperature=0.5,  # MCMC temperature
		min_distance=0.001,  # Stop if EMD < 0.001
		true_momentum=true_momentum,
		verbose=True
	)
	
	elapsed_time = time.time() - start_time
	
	# Print results
	print("\n" + "=" * 70)
	print("Results Summary")
	print("=" * 70)
	print(f"Total time: {elapsed_time:.2f} seconds")
	print(f"Iterations: {results['iterations_run']}")
	print(f"Time per iteration: {elapsed_time / results['iterations_run']:.3f} seconds")
	print(f"\nTrue momentum:  {true_momentum}")
	print(f"Found momentum: {results['best_momentum']}")
	
	momentum_error = np.linalg.norm(
		np.array(results['best_momentum']) - np.array(true_momentum)
	)
	print(f"Momentum error: {momentum_error:.2f}")
	print(f"Final EMD loss: {results['best_loss']:.6f}")
	print(f"Converged: {results['converged']}")
	
	# Count gradient vs MCMC steps
	n_gradient = sum(1 for m in results['method_history'] if m == 'gradient')
	n_mcmc_accept = sum(1 for m in results['method_history'] if m == 'mcmc_accept')
	n_mcmc_reject = sum(1 for m in results['method_history'] if m == 'mcmc_reject')
	
	print(f"\nOptimization breakdown:")
	print(f"  Gradient steps: {n_gradient}")
	print(f"  MCMC accepted: {n_mcmc_accept}")
	print(f"  MCMC rejected: {n_mcmc_reject}")
	
	# Plot results
	print("\nGenerating plots...")
	plot_gradient_mcmc_results(
		results,
		true_momentum=true_momentum,
		save_path='gradient_mcmc_example.png'
	)
	
	return results


def compare_gradient_vs_standard_mcmc():
	"""
	Compare gradient-guided MCMC with standard random-walk MCMC.
	"""
	print("\n" + "=" * 70)
	print("Comparison: Gradient-Guided MCMC vs Standard MCMC")
	print("=" * 70)
	
	# This would run both methods and compare:
	# 1. Convergence speed (iterations to threshold)
	# 2. Final accuracy
	# 3. Computational cost per iteration
	
	print("\nNOTE: For fair comparison, implement standard MCMC with same")
	print("evaluation budget (number of image generations).")
	print("\nExpected advantages of gradient-guided MCMC:")
	print("  - Faster convergence for local optimization")
	print("  - Better final accuracy with fewer iterations")
	print("  - Can escape local minima with periodic MCMC steps")
	print("\nTrade-offs:")
	print("  - More computation per gradient step (backpropagation)")
	print("  - Requires differentiable generation (may be approximate)")
	print("  - May need more tuning (learning rate, etc.)")


if __name__ == "__main__":
	# Run the gradient-guided MCMC example
	results = run_gradient_mcmc_example()
	
	# Optional: Compare with standard MCMC
	# compare_gradient_vs_standard_mcmc()
	
	print("\n" + "=" * 70)
	print("Example complete!")
	print("=" * 70)
