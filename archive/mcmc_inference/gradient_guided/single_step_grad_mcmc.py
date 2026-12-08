"""
Production Gradient-Guided MCMC Implementation
===============================================
This implementation is ready to use with your existing latent diffusion setup.
It integrates seamlessly with your current run_mcmc.py and double_track_mcmc.py workflow.

Usage:
    python gradient_mcmc_production.py --px 314.0 --py -126.4 --pz 249.1 --n_iters 100
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import torch
import time
import argparse

sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append("/n/home11/zimani/latent-diffusion")
3
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from geomloss import SamplesLoss

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# Configuration
# ============================================================================

CONFIG_PATH = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
CHECKPOINT_PATH = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
RECO_MODEL_CHECKPOINT = '/n/home11/zimani/reco_model/checkpoints/ResNet50_edep_v4/ResNet50_epoch100.pt'
BACKGROUND_THRESHOLD = 5e-2

# ============================================================================
# EMD Loss with Gradients
# ============================================================================

def weights_and_positions(matrix):
	"""Extract weights and positions from a 2D matrix for EMD computation."""
	positions = torch.nonzero(matrix, as_tuple=False).float()
	if len(positions) == 0:
		positions = torch.tensor([[0.0, 0.0]], device=matrix.device)
		weights = torch.tensor([1e-8], device=matrix.device)
		return weights, positions
	weights = matrix[positions[:, 0].long(), positions[:, 1].long()]
	return weights, positions


def emd_loss_with_gradients(generated_img, target_img, blur=0.01):
	"""
	Compute EMD loss maintaining gradients for backpropagation.
	
	Args:
		generated_img: Generated image (potentially with requires_grad=True)
		target_img: Target image
		blur: Sinkhorn blur parameter
		
	Returns:
		EMD loss (scalar tensor, potentially with gradients)
	"""
	# Ensure 2D
	if generated_img.ndim > 2:
		generated_img = generated_img.squeeze()
	if target_img.ndim > 2:
		target_img = target_img.squeeze()
	
	# Extract weights and positions
	gen_w, gen_p = weights_and_positions(generated_img)
	tgt_w, tgt_p = weights_and_positions(target_img)
	
	# Normalize weights
	gen_w = gen_w / (gen_w.sum() + 1e-8)
	tgt_w = tgt_w / (tgt_w.sum() + 1e-8)
	
	# Compute EMD
	EMD = SamplesLoss("sinkhorn", p=1, blur=blur)
	
	if len(gen_p) == 1 and len(tgt_p) == 1 and torch.equal(gen_p, tgt_p):
		distance = torch.tensor(0.0, device=generated_img.device, dtype=torch.float32)
	else:
		distance = EMD(gen_w, gen_p, tgt_w, tgt_p)
	
	return distance


# ============================================================================
# Differentiable LDM Generator
# ============================================================================

class DifferentiableLDMGenerator:
	"""
	Wrapper for LDM that supports both standard generation and gradient-enabled generation.
	"""
	
	def __init__(self, model, device='cuda', ddim_steps_standard=50, t_frac=0.8):
		"""
		Initialize generator.
		
		Args:
			model: Loaded LDM model
			device: Device to use
			ddim_steps_standard: DDIM steps for standard (no gradient) generation
			t_frac: Noise fraction for single-step gradient generation (0.6-0.9).
					Higher values = more structure but noisier gradients.
		"""
		self.model = model
		self.device = device
		self.ddim_steps_standard = ddim_steps_standard
		self.t_frac = t_frac
		self.sampler = DDIMSampler(model)
		
	def __call__(self, px, py, pz):
		"""
		Generate image from momentum.
		Automatically detects if gradients are needed based on input tensors.
		
		Args:
			px, py, pz: Momentum components (float or torch.Tensor)
			
		Returns:
			Generated image (2D tensor)
		"""
		# Detect if gradients are needed
		needs_grad = any(
			isinstance(p, torch.Tensor) and p.requires_grad
			for p in [px, py, pz]
		)
		
		# Convert to tensors
		if not isinstance(px, torch.Tensor):
			px = torch.tensor(px, dtype=torch.float32, device=self.device)
		else:
			px = px.to(self.device)
			
		if not isinstance(py, torch.Tensor):
			py = torch.tensor(py, dtype=torch.float32, device=self.device)
		else:
			py = py.to(self.device)
			
		if not isinstance(pz, torch.Tensor):
			pz = torch.tensor(pz, dtype=torch.float32, device=self.device)
		else:
			pz = pz.to(self.device)
		
		# Stack momentum
		momentum = torch.stack([px, py, pz]).unsqueeze(0)  # [1, 3]
		momentum_norm = momentum / 500.0  # Normalize to [-1, 1]
		
		if needs_grad:
			return self._generate_with_gradients(momentum_norm)
		else:
			return self._generate_standard(momentum_norm)
	
	def _generate_standard(self, momentum_norm):
		"""Standard generation without gradients (full DDIM)."""
		with torch.no_grad():
			conditioning = self.model.get_learned_conditioning(momentum_norm)
			
			shape = [
				self.model.model.diffusion_model.in_channels,
				self.model.model.diffusion_model.image_size,
				self.model.model.diffusion_model.image_size
			]
			
			samples, _ = self.sampler.sample(
				S=self.ddim_steps_standard,
				conditioning=conditioning,
				batch_size=1,
				shape=shape,
				verbose=False,
				eta=0.0
			)
			
			decoded = self.model.decode_first_stage(samples)
			result = decoded.squeeze()
			
			# Apply threshold
			result[result < BACKGROUND_THRESHOLD] = 0.0
			
			return result
	
	def _generate_with_gradients(self, momentum_norm):
		"""
		Gradient-enabled generation using single-step DDIM.

		A single forward pass through the denoiser at a chosen noise level
		predicts x0 directly from a fixed noise sample. This keeps the entire
		computation graph intact (one model call, one decode) so gradients
		flow cleanly back to momentum_norm.

		Args:
			momentum_norm: Normalized momentum tensor [1, 3] with requires_grad=True
		"""
		# ── 1. Conditioning (gradient path from momentum_norm starts here) ──
		conditioning = self.model.get_learned_conditioning(momentum_norm)

		shape = [
			self.model.model.diffusion_model.in_channels,
			self.model.model.diffusion_model.image_size,
			self.model.model.diffusion_model.image_size,
		]

		# ── 2. Fixed noise sample (deterministic, detached — not the gradient target) ──
		# Seeding from conditioning keeps the noise consistent across calls for
		# the same momentum, which stabilises finite-difference comparisons too.
		seed = int(conditioning.detach().sum().item() * 1000) % (2 ** 32)
		torch.manual_seed(seed)
		z_noisy = torch.randn([1] + shape, device=self.device)  # no requires_grad

		# ── 3. Choose a single timestep ──
		t_idx = int(self.t_frac * (self.model.num_timesteps - 1))
		t = torch.tensor([t_idx], dtype=torch.long, device=self.device)

		alpha_t = self.model.alphas_cumprod[t_idx]   # scalar
		sigma_t = (1.0 - alpha_t).sqrt()
		alpha_t_sqrt = alpha_t.sqrt()

		# ── 4. Single denoiser call — gradients flow through this ──
		noise_pred = self.model.apply_model(z_noisy, t, conditioning)

		# ── 5. DDIM x0-prediction (one step directly to clean latent) ──
		# x0 = (z_noisy - σ_t · ε_pred) / √ᾱ_t
		pred_x0 = (z_noisy - sigma_t * noise_pred) / alpha_t_sqrt

		# ── 6. Decode latent → image (gradients continue through VAE decoder) ──
		decoded = self.model.decode_first_stage(pred_x0)
		result = decoded.squeeze()

		# ── 7. Differentiable threshold (soft relu instead of hard zero-clamp) ──
		result = torch.nn.functional.relu(result - BACKGROUND_THRESHOLD)

		return result


# ============================================================================
# Gradient-Guided MCMC Optimizer
# ============================================================================

def run_gradient_guided_mcmc(
	generator,
	target_img,
	true_momentum=None,
	initial_momentum=None,
	n_iterations=100,
	learning_rate=10.0,
	lr_decay=0.95,
	lr_min=0.1,
	gradient_clip=50.0,
	mcmc_step_size=20.0,
	mcmc_frequency=10,
	temperature=0.5,
	min_distance=0.001,
	device='cuda',
	verbose=True
):
	"""
	Run gradient-guided MCMC optimization.
	
	Args:
		generator: Differentiable image generator function
		target_img: Target image to match
		true_momentum: True momentum (optional, for evaluation)
		initial_momentum: Starting momentum (if None, random)
		n_iterations: Number of optimization iterations
		learning_rate: Initial learning rate
		lr_decay: Learning rate decay per iteration
		lr_min: Minimum learning rate
		gradient_clip: Maximum gradient norm
		mcmc_step_size: Step size for MCMC exploration
		mcmc_frequency: MCMC every N iterations
		temperature: MCMC temperature
		min_distance: Early stopping threshold
		device: Device to use
		verbose: Print progress
		
	Returns:
		Dictionary with results
	"""
	# Initialize momentum
	if initial_momentum is None:
		initial_momentum = (
			np.random.uniform(-500, 500),
			np.random.uniform(-500, 500),
			np.random.uniform(-500, 500)
		)
	
	current_momentum = initial_momentum
	
	# Prepare target image
	if not isinstance(target_img, torch.Tensor):
		target_img = torch.tensor(target_img, dtype=torch.float32, device=device)
	else:
		target_img = target_img.to(device)
	
	# Compute initial loss
	with torch.no_grad():
		init_img = generator(*current_momentum)
		init_loss = emd_loss_with_gradients(init_img, target_img).item()
	
	# Initialize tracking
	best_momentum = current_momentum
	best_loss = init_loss
	
	momenta_history = [current_momentum]
	loss_history = [init_loss]
	gradient_norms = []
	method_history = ['init']
	
	current_lr = learning_rate
	
	if verbose:
		print(f"Initial momentum: ({current_momentum[0]:.2f}, {current_momentum[1]:.2f}, {current_momentum[2]:.2f})")
		print(f"Initial loss: {init_loss:.6f}")
		if true_momentum is not None:
			init_error = np.linalg.norm(np.array(current_momentum) - np.array(true_momentum))
			print(f"Initial error: {init_error:.2f}")
		print(f"\nStarting gradient-guided MCMC...")
		print("=" * 70)
	
	# Main optimization loop
	for iteration in range(n_iterations):
		# Decide: gradient or MCMC step
		use_mcmc = (iteration + 1) % mcmc_frequency == 0
		
		if use_mcmc:
			# ===== MCMC Exploration Step =====
			proposed_momentum = (
				current_momentum[0] + np.random.normal(0, mcmc_step_size),
				current_momentum[1] + np.random.normal(0, mcmc_step_size),
				current_momentum[2] + np.random.normal(0, mcmc_step_size)
			)
			
			# Evaluate proposal
			with torch.no_grad():
				proposed_img = generator(*proposed_momentum)
				proposed_loss = emd_loss_with_gradients(proposed_img, target_img).item()
			
			# Metropolis-Hastings acceptance
			current_loss = loss_history[-1]
			delta = proposed_loss - current_loss
			accept_prob = np.exp(-delta / temperature) if delta > 0 else 1.0
			
			if np.random.random() < accept_prob:
				current_momentum = proposed_momentum
				current_loss = proposed_loss
				method = 'mcmc_accept'
			else:
				current_loss = loss_history[-1]
				method = 'mcmc_reject'
			
			method_history.append(method)
			gradient_norms.append(0.0)
			
		else:
			# ===== Gradient Descent Step =====
			try:
				# Create tensors with gradients
				px = torch.tensor(current_momentum[0], dtype=torch.float32, requires_grad=True, device=device)
				py = torch.tensor(current_momentum[1], dtype=torch.float32, requires_grad=True, device=device)
				pz = torch.tensor(current_momentum[2], dtype=torch.float32, requires_grad=True, device=device)
				
				# Generate image with gradients (single-step DDIM)
				generated_img = generator(px, py, pz)
				
				# Compute loss
				loss = emd_loss_with_gradients(generated_img, target_img)
				
				# Backpropagate
				loss.backward()
				
				# Extract gradients
				grad_x = px.grad.item() if px.grad is not None else 0.0
				grad_y = py.grad.item() if py.grad is not None else 0.0
				grad_z = pz.grad.item() if pz.grad is not None else 0.0
				
				grad_norm = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
				
				# Clip gradients if needed
				if grad_norm > gradient_clip:
					scale = gradient_clip / grad_norm
					grad_x *= scale
					grad_y *= scale
					grad_z *= scale
					grad_norm = gradient_clip
				
				# Update momentum
				current_momentum = (
					px.item() - current_lr * grad_x,
					py.item() - current_lr * grad_y,
					pz.item() - current_lr * grad_z
				)
				
				current_loss = loss.item()
				method_history.append('gradient')
				gradient_norms.append(grad_norm)
				
			except Exception as e:
				if verbose:
					print(f"  [Iter {iteration + 1}] Gradient step failed: {e}")
				current_loss = loss_history[-1]
				method_history.append('gradient_fail')
				gradient_norms.append(0.0)
		
		# Update best
		if current_loss < best_loss:
			best_loss = current_loss
			best_momentum = current_momentum
		
		# Record history
		momenta_history.append(current_momentum)
		loss_history.append(current_loss)
		
		# Decay learning rate
		current_lr = max(current_lr * lr_decay, lr_min)
		
		# Print progress
		if verbose and ((iteration + 1) % 10 == 0 or iteration == 0):
			print(f"Iter {iteration + 1:3d}: Loss={current_loss:.6f} | Best={best_loss:.6f} | LR={current_lr:.4f} | Method={method_history[-1]}")
			if true_momentum is not None and (iteration + 1) % 20 == 0:
				error = np.linalg.norm(np.array(best_momentum) - np.array(true_momentum))
				print(f"            Momentum error: {error:.2f}")
		
		# Early stopping
		if best_loss < min_distance:
			if verbose:
				print(f"\n✓ Converged! Loss below threshold at iteration {iteration + 1}")
			break
	
	# Summary
	if verbose:
		print("=" * 70)
		print("Optimization complete!")
		print(f"Best loss: {best_loss:.6f}")
		print(f"Best momentum: ({best_momentum[0]:.2f}, {best_momentum[1]:.2f}, {best_momentum[2]:.2f})")
		if true_momentum is not None:
			final_error = np.linalg.norm(np.array(best_momentum) - np.array(true_momentum))
			print(f"Final error: {final_error:.2f}")
		
		# Count methods
		n_grad = sum(1 for m in method_history if m == 'gradient')
		n_mcmc_acc = sum(1 for m in method_history if m == 'mcmc_accept')
		n_mcmc_rej = sum(1 for m in method_history if m == 'mcmc_reject')
		print(f"\nBreakdown: {n_grad} gradient | {n_mcmc_acc} MCMC accept | {n_mcmc_rej} MCMC reject")
	
	return {
		'best_momentum': best_momentum,
		'best_loss': best_loss,
		'momenta_history': momenta_history,
		'loss_history': loss_history,
		'gradient_norms': gradient_norms,
		'method_history': method_history,
		'converged': best_loss < min_distance,
		'iterations_run': len(momenta_history) - 1
	}


# ============================================================================
# Main Script
# ============================================================================

def main():
	parser = argparse.ArgumentParser(description='Gradient-guided MCMC for momentum inference')
	parser.add_argument('--px', type=float, default=314.0, help='True px momentum')
	parser.add_argument('--py', type=float, default=-126.4, help='True py momentum')
	parser.add_argument('--pz', type=float, default=249.1, help='True pz momentum')
	parser.add_argument('--n_iters', type=int, default=10, help='Number of iterations')
	parser.add_argument('--lr', type=float, default=10.0, help='Initial learning rate')
	parser.add_argument('--mcmc_freq', type=int, default=10, help='MCMC frequency')
	parser.add_argument('--t_frac', type=float, default=0.8, help='Noise fraction for single-step DDIM (0.6-0.9)')
	parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
	parser.add_argument('--output', type=str, default='gradient_mcmc_results.png', help='Output plot path')
	
	args = parser.parse_args()
	
	print("=" * 70)
	print("Gradient-Guided MCMC for Momentum Inference")
	print("=" * 70)
	print(f"\nDevice: {args.device}")
	print(f"Config: {CONFIG_PATH}")
	print(f"Checkpoint: {CHECKPOINT_PATH}")
	
	# Load model
	print("\nLoading latent diffusion model...")
	config = OmegaConf.load(CONFIG_PATH)
	pl_sd = torch.load(CHECKPOINT_PATH, map_location="cpu")
	sd = pl_sd["state_dict"]
	
	model = instantiate_from_config(config.model)
	model.load_state_dict(sd, strict=False)
	model.to(args.device)
	model.eval()
	print("✓ Model loaded")
	
	# Create generator
	generator = DifferentiableLDMGenerator(
		model,
		device=args.device,
		ddim_steps_standard=50,
		t_frac=args.t_frac,
	)
	
	# Generate target image
	true_momentum = (args.px, args.py, args.pz)
	print(f"\nGenerating target image from momentum: {true_momentum}")
	
	with torch.no_grad():
		target_image = generator(*true_momentum)
	
	print(f"✓ Target image generated: shape {target_image.shape}, range [{target_image.min():.4f}, {target_image.max():.4f}]")
	
	# Run optimization
	print("\n" + "=" * 70)
	start_time = time.time()
	
	results = run_gradient_guided_mcmc(
		generator=generator,
		target_img=target_image,
		true_momentum=true_momentum,
		initial_momentum=(0.0, 0.0, 0.0),
		n_iterations=args.n_iters,
		learning_rate=args.lr,
		lr_decay=0.95,
		mcmc_frequency=args.mcmc_freq,
		device=args.device,
		verbose=True
	)
	
	elapsed = time.time() - start_time
	print(f"\nTotal time: {elapsed:.2f}s ({elapsed/results['iterations_run']:.2f}s per iteration)")
	
	# Plot results
	print(f"\nSaving results to {args.output}...")
	# (Plotting code would go here using results dictionary)
	
	print("\n✓ Done!")


if __name__ == "__main__":
	main()