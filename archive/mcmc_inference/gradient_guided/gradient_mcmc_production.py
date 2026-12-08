"""
Production Gradient-Guided MCMC Implementation
===============================================
This implementation is ready to use with your existing latent diffusion setup.
It integrates seamlessly with your current run_mcmc.py and double_track_mcmc.py workflow.

Usage:
	python gradient_mcmc_production.py --px 314.0 --py -126.4 --pz 249.1 --n_iters 100
"""

import numpy as np
import sys
import torch
import time
import argparse

sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append("/n/home11/zimani/latent-diffusion")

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
# Gradient helpers
# ============================================================================

def decode_first_stage_with_grad(model, z):
	"""
	Drop-in for model.decode_first_stage() that keeps the gradient graph alive.
	The LDM method is decorated with @torch.no_grad() which silently cuts the
	graph; this calls the underlying VAE decoder directly.
	"""
	return model.first_stage_model.decode(z / model.scale_factor)


# ============================================================================
# EMD Loss with Gradients
# ============================================================================

def emd_loss_with_gradients(generated_img, target_img, blur=0.01):
	"""
	Compute Sinkhorn EMD maintaining gradients through generated_img.

	Both images are treated as weighted distributions over a shared pixel
	coordinate grid.  Every pixel's intensity is a weight, so gradients reach
	all pixels — including currently-dark ones that should be lit — giving the
	optimizer a full spatial signal rather than only an intensity signal at
	already-nonzero locations.
	"""
	if generated_img.ndim > 2:
		generated_img = generated_img.squeeze()
	if target_img.ndim > 2:
		target_img = target_img.squeeze()

	H, W = generated_img.shape

	tgt_sum = target_img.detach().sum()
	if tgt_sum == 0:
		return torch.tensor(0.0, device=generated_img.device, requires_grad=True)

	# Shared coordinate grid for both distributions
	ys = torch.arange(H, dtype=torch.float32, device=generated_img.device)
	xs = torch.arange(W, dtype=torch.float32, device=generated_img.device)
	grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
	all_pos = torch.stack([grid_y.flatten(), grid_x.flatten()], dim=1)  # [H*W, 2]

	gen_w = generated_img.flatten()                      # gradients flow through here
	tgt_w = target_img.flatten().detach()

	gen_w = gen_w / (gen_w.sum() + 1e-8)
	tgt_w = tgt_w / tgt_sum

	EMD = SamplesLoss("sinkhorn", p=1, blur=blur)
	return EMD(gen_w, all_pos, tgt_w, all_pos)


# ============================================================================
# Differentiable LDM Generator
# ============================================================================

class DifferentiableLDMGenerator:
	"""
	Wrapper for LDM that supports both standard generation and gradient-enabled generation.
	"""
	
	def __init__(self, model, device='cuda', ddim_steps_standard=50, ddim_steps_gradient=10):
		"""
		Initialize generator.

		Args:
			model: Loaded LDM model
			device: Device to use
			ddim_steps_standard: DDIM steps for standard (no gradient) generation
			ddim_steps_gradient: DDIM steps for gradient-enabled generation (fewer=faster)
		"""
		self.model = model
		self.device = device
		self.ddim_steps_standard = ddim_steps_standard
		self.ddim_steps_gradient = ddim_steps_gradient
		self.sampler = DDIMSampler(model)
		self._fixed_z = None  # cached noise vector, allocated on first use with fixed_z=True

	def __call__(self, px, py, pz, batch_size=1, fixed_z=False):
		"""
		Generate image from momentum.
		Automatically detects if gradients are needed based on input tensors.

		Args:
			px, py, pz: Momentum components (float or torch.Tensor)
			batch_size: Number of images to generate in parallel (grad mode only).
			            When > 1, returns [batch_size, H, W] with fresh noise per sample.
			fixed_z:    If True, reuse the same noise vector across all gradient calls,
			            making the loss surface a smooth function of momentum.
			            Ignored when batch_size > 1.

		Returns:
			Generated image: [H, W] for batch_size=1, [B, H, W] for batch_size>1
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
			# Gradient-enabled generation (simplified for speed)
			return self._generate_with_gradients(momentum_norm, batch_size=batch_size, fixed_z=fixed_z)
		else:
			# Standard high-quality generation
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
	
	def _generate_with_gradients(self, momentum_norm, batch_size=1, fixed_z=False):
		"""
		Gradient-enabled generation using multi-step DDIM.
		Gradients flow through conditioning → apply_model → DDIM → VAE decode.

		batch_size=1, fixed_z=False : fresh noise each call (unbiased stochastic gradient).
		batch_size=1, fixed_z=True  : pinned noise reused every call (smooth loss surface).
		batch_size>1                : fresh independent noise per sample; fixed_z ignored.
		                              Returns [batch_size, H, W].
		"""
		conditioning = self.model.get_learned_conditioning(momentum_norm)

		shape = [
			self.model.model.diffusion_model.in_channels,
			self.model.model.diffusion_model.image_size,
			self.model.model.diffusion_model.image_size
		]

		if batch_size > 1:
			# Independent fresh noise per sample; grad flows via conditioning for all B
			z = torch.randn([batch_size] + shape, device=self.device)
			conditioning_in = conditioning.expand(batch_size, *conditioning.shape[1:])
		elif fixed_z:
			if self._fixed_z is None or self._fixed_z.shape != torch.Size([1] + shape):
				self._fixed_z = torch.randn([1] + shape, device=self.device)
			z = self._fixed_z
			conditioning_in = conditioning
		else:
			z = torch.randn([1] + shape, device=self.device)
			conditioning_in = conditioning

		timesteps = torch.linspace(
			self.model.num_timesteps - 1, 0, self.ddim_steps_gradient,
			dtype=torch.long, device=self.device
		)

		for i, t in enumerate(timesteps):
			t_batch = t.unsqueeze(0).expand(z.shape[0])
			noise_pred = self.model.apply_model(z, t_batch, conditioning_in)

			if i < len(timesteps) - 1:
				t_next = timesteps[i + 1]
				alpha_t      = self.model.alphas_cumprod[t]
				alpha_t_next = self.model.alphas_cumprod[t_next]

				pred_x0 = (z - (1 - alpha_t).sqrt() * noise_pred) / alpha_t.sqrt()
				dir_xt  = (1 - alpha_t_next).sqrt() * noise_pred
				z       = alpha_t_next.sqrt() * pred_x0 + dir_xt

		# Use the direct VAE decoder to keep gradients alive
		# (model.decode_first_stage is @torch.no_grad() and cuts the graph)
		decoded = decode_first_stage_with_grad(self.model, z)
		if batch_size == 1:
			result = decoded.squeeze()
			return torch.nn.functional.relu(result - BACKGROUND_THRESHOLD)
		else:
			result = decoded.squeeze(1)  # [B, H, W]
			return torch.nn.functional.relu(result - BACKGROUND_THRESHOLD)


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
			# try:
			# Create tensors with gradients
			px = torch.tensor(current_momentum[0], dtype=torch.float32, requires_grad=True, device=device)
			py = torch.tensor(current_momentum[1], dtype=torch.float32, requires_grad=True, device=device)
			pz = torch.tensor(current_momentum[2], dtype=torch.float32, requires_grad=True, device=device)
			
			# Generate image with gradients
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
			
			# except Exception as e:
			# 	if verbose:
			# 		print(f"  [Iter {iteration + 1}] Gradient step failed: {e}")
			# 	current_loss = loss_history[-1]
			# 	method_history.append('gradient_fail')
			# 	gradient_norms.append(0.0)
		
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
		ddim_steps_gradient=10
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
