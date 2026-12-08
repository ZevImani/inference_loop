"""
Gradient-Guided MCMC Inference Loop
====================================
This module implements a gradient-based optimization approach for momentum inference
using the latent diffusion model. Instead of pure random walk MCMC, this approach:

1. Enables gradients through the latent diffusion generation process
2. Computes EMD loss gradients with respect to momentum parameters
3. Uses gradient descent to guide momentum updates
4. Combines gradient steps with MCMC exploration for robust optimization

Key differences from standard MCMC:
- Momentum updates use gradient information (not just random walk)
- Requires differentiable image generation pipeline
- Much faster convergence for local optimization
- Can combine with MCMC for global exploration
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import torch
import time
from tqdm import tqdm

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from geomloss import SamplesLoss


def decode_first_stage_with_grad(model, z):
	"""
	Drop-in for model.decode_first_stage() that keeps the gradient graph alive.
	The LDM method is decorated with @torch.no_grad() which silently cuts the
	graph; this calls the underlying VAE decoder directly.
	"""
	return model.first_stage_model.decode(z / model.scale_factor)


def differentiable_emd_loss(generated_img, target_img, blur=0.01):
	"""
	Compute Sinkhorn EMD maintaining gradients through generated_img.

	Key design: positions are taken from the FIXED target image (via detached
	nonzero), then used to index into generated_img.  This avoids calling
	torch.nonzero() on the gradient-carrying tensor, which is non-differentiable.
	"""
	if generated_img.ndim > 2:
		generated_img = generated_img.squeeze()
	if target_img.ndim > 2:
		target_img = target_img.squeeze()

	tgt_pos = torch.nonzero(target_img.detach(), as_tuple=False).float()

	if len(tgt_pos) == 0:
		return torch.tensor(0.0, device=generated_img.device, requires_grad=True)

	gen_w = generated_img[tgt_pos[:, 0].long(), tgt_pos[:, 1].long()]
	tgt_w = target_img[tgt_pos[:, 0].long(), tgt_pos[:, 1].long()].detach()

	gen_w = gen_w / (gen_w.sum() + 1e-8)
	tgt_w = tgt_w / (tgt_w.sum() + 1e-8)

	return SamplesLoss("sinkhorn", p=1, blur=blur)(gen_w, tgt_pos, tgt_w, tgt_pos)


class DifferentiableLDMGenerator:
	"""
	Wrapper around the latent diffusion model to enable gradient flow.
	This requires modifying the generation process to maintain gradients.
	"""
	
	def __init__(self, model, sampler, device='cuda'):
		"""
		Initialize differentiable LDM generator.
		
		Args:
			model: Loaded latent diffusion model
			sampler: DDIM or PLMS sampler
			device: Device to run on
		"""
		self.model = model
		self.sampler = sampler
		self.device = device
		
	def generate_with_gradients(self, px, py, pz, ddim_steps=50, ddim_eta=0.0):
		"""
		Generate image from momentum with gradient tracking enabled.
		
		Args:
			px, py, pz: Momentum components (tensors with requires_grad=True)
			ddim_steps: Number of DDIM sampling steps
			ddim_eta: DDIM eta parameter
			
		Returns:
			Generated image tensor (with gradients)
		"""
		# Construct momentum vector (maintaining gradients)
		momentum = torch.stack([px, py, pz]).unsqueeze(0)  # [1, 3]
		
		# Normalize momentum for conditioning
		momentum_norm = momentum / 500.0  # Normalize to [-1, 1] range
		
		# Get conditioning from momentum
		with torch.enable_grad():
			conditioning = self.model.get_learned_conditioning(momentum_norm)
			
			# Sample from latent diffusion (with gradients)
			# Note: Standard sampling is not differentiable, so we need a simplified version
			# For gradient-based optimization, we use a single-step approximation
			shape = [
				self.model.model.diffusion_model.in_channels,
				self.model.model.diffusion_model.image_size,
				self.model.model.diffusion_model.image_size
			]
			
			# Use the model's forward pass in a differentiable way
			# This is a simplified generation that maintains gradients
			samples = self._differentiable_sample(conditioning, shape, ddim_steps, ddim_eta)
			
			# Use direct VAE decoder to keep gradients alive
			# (model.decode_first_stage is @torch.no_grad() and cuts the graph)
			decoded = decode_first_stage_with_grad(self.model, samples)

		return decoded.squeeze()
	
	def _differentiable_sample(self, cond, shape, steps, eta):
		"""
		Simplified differentiable sampling process.
		
		For full gradient flow, we use a reduced number of sampling steps
		and maintain gradients through the denoising process.
		"""
		device = self.device
		batch_size = cond.shape[0]
		
		# Start from random noise
		x_T = torch.randn([batch_size] + shape, device=device)
		
		# Run simplified DDIM sampling with gradients
		# For efficiency, we use fewer steps when computing gradients
		timesteps = torch.linspace(0, self.model.num_timesteps - 1, steps, dtype=torch.long, device=device)
		timesteps = torch.flip(timesteps, [0])
		
		x = x_T
		for t in timesteps:
			t_batch = t.repeat(batch_size)
			
			# Predict noise
			noise_pred = self.model.apply_model(x, t_batch, cond)
			
			# DDIM update step (simplified for gradient flow)
			alpha_t = self.model.alphas_cumprod[t]
			alpha_t_prev = self.model.alphas_cumprod[max(0, t - 1)]
			
			# Predict x0
			pred_x0 = (x - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)
			
			# Direction pointing to x_t
			dir_xt = torch.sqrt(1 - alpha_t_prev) * noise_pred
			
			# Update x
			x = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt
		
		return x


class GradientGuidedMCMC:
	"""
	Gradient-guided MCMC for momentum inference.
	Combines gradient descent with MCMC exploration.
	"""
	
	def __init__(self, ldm_generator_func, device='cuda'):
		"""
		Initialize gradient-guided MCMC.
		
		Args:
			ldm_generator_func: Function to generate images from momentum
			device: Device to run on
		"""
		self.generator = ldm_generator_func
		self.device = device
		
	def compute_gradient_step(self, momentum, target_img, learning_rate=1.0, gradient_clip=100.0):
		"""
		Compute gradient-based update for momentum.

		Args:
			momentum: Current momentum tuple (x, y, z)
			target_img: Target image to match
			learning_rate: Step size for gradient descent
			gradient_clip: Maximum gradient norm (clips raw gradients before update)

		Returns:
			Updated momentum, loss value, gradient norm (pre-clip)
		"""
		px = torch.tensor(momentum[0], dtype=torch.float32, requires_grad=True, device=self.device)
		py = torch.tensor(momentum[1], dtype=torch.float32, requires_grad=True, device=self.device)
		pz = torch.tensor(momentum[2], dtype=torch.float32, requires_grad=True, device=self.device)

		generated_img = self.generator(px, py, pz)

		if not isinstance(target_img, torch.Tensor):
			target_img = torch.tensor(target_img, dtype=torch.float32, device=self.device)
		else:
			target_img = target_img.to(self.device)

		loss = differentiable_emd_loss(generated_img, target_img)
		loss.backward()

		grad_x = px.grad.item() if px.grad is not None else 0.0
		grad_y = py.grad.item() if py.grad is not None else 0.0
		grad_z = pz.grad.item() if pz.grad is not None else 0.0

		grad_norm = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)

		# Clip gradient norm before applying update
		if grad_norm > gradient_clip:
			scale  = gradient_clip / grad_norm
			grad_x *= scale
			grad_y *= scale
			grad_z *= scale

		new_px = px.item() - learning_rate * grad_x
		new_py = py.item() - learning_rate * grad_y
		new_pz = pz.item() - learning_rate * grad_z

		return (new_px, new_py, new_pz), loss.item(), grad_norm
	
	def run_gradient_mcmc(
		self,
		target_img,
		initial_momentum=None,
		n_iterations=100,
		learning_rate=5.0,
		lr_decay=0.99,
		gradient_clip=100.0,
		mcmc_step_size=10.0,
		mcmc_frequency=5,
		temperature=0.1,
		min_distance=0.0001,
		true_momentum=None,
		verbose=True
	):
		"""
		Run gradient-guided MCMC optimization.
		
		This combines:
		1. Gradient descent steps (most iterations)
		2. MCMC exploration steps (periodic, for escaping local minima)
		
		Args:
			target_img: Target image to match
			initial_momentum: Starting momentum (if None, uses random)
			n_iterations: Number of optimization iterations
			learning_rate: Initial learning rate for gradient descent
			lr_decay: Learning rate decay factor per iteration
			gradient_clip: Maximum gradient norm (for stability)
			mcmc_step_size: Step size for MCMC random walk
			mcmc_frequency: How often to do MCMC steps (e.g., every 5 iters)
			temperature: Temperature for MCMC acceptance
			min_distance: Stop early if distance below this threshold
			true_momentum: True momentum (for evaluation only)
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
		
		# Compute initial loss (without gradients for evaluation)
		with torch.no_grad():
			init_img = self.generator(*current_momentum)
			init_loss = differentiable_emd_loss(
				init_img,
				torch.tensor(target_img, device=self.device) if not isinstance(target_img, torch.Tensor) else target_img
			).item()
		
		# Track best solution
		best_momentum = current_momentum
		best_loss = init_loss
		
		# Track progress
		momenta_history = [current_momentum]
		loss_history = [init_loss]
		gradient_norms = []
		method_history = ['init']  # Track whether step was gradient or mcmc
		
		current_lr = learning_rate
		
		if verbose:
			print(f"Initial momentum: {current_momentum}")
			print(f"Initial loss: {init_loss:.6f}")
			if true_momentum is not None:
				init_error = np.linalg.norm(np.array(current_momentum) - np.array(true_momentum))
				print(f"Initial momentum error: {init_error:.2f}")
			print(f"\nStarting gradient-guided MCMC...")
		
		# Main optimization loop
		for iteration in range(n_iterations):
			# Decide whether to do gradient step or MCMC step
			use_mcmc = (iteration + 1) % mcmc_frequency == 0
			
			if use_mcmc:
				# MCMC exploration step
				proposed_momentum = (
					current_momentum[0] + np.random.normal(0, mcmc_step_size),
					current_momentum[1] + np.random.normal(0, mcmc_step_size),
					current_momentum[2] + np.random.normal(0, mcmc_step_size)
				)
				
				# Evaluate proposed momentum
				with torch.no_grad():
					proposed_img = self.generator(*proposed_momentum)
					proposed_loss = differentiable_emd_loss(
						proposed_img,
						torch.tensor(target_img, device=self.device) if not isinstance(target_img, torch.Tensor) else target_img
					).item()
				
				# Metropolis-Hastings acceptance
				current_loss = loss_history[-1]
				delta = proposed_loss - current_loss
				accept_prob = np.exp(-delta / temperature) if delta > 0 else 1.0
				
				if np.random.random() < accept_prob:
					current_momentum = proposed_momentum
					current_loss = proposed_loss
					accepted = True
				else:
					current_loss = loss_history[-1]
					accepted = False
				
				method_history.append('mcmc_accept' if accepted else 'mcmc_reject')
				gradient_norms.append(0.0)
				
			else:
				# Gradient descent step
				try:
					current_momentum, current_loss, grad_norm = self.compute_gradient_step(
						current_momentum,
						target_img,
						learning_rate=current_lr,
						gradient_clip=gradient_clip
					)
					
					method_history.append('gradient')
					gradient_norms.append(grad_norm)
					
				except Exception as e:
					if verbose:
						print(f"Gradient step failed at iteration {iteration}: {e}")
					# Fall back to previous momentum
					current_loss = loss_history[-1]
					method_history.append('gradient_fail')
					gradient_norms.append(0.0)
			
			# Update best solution
			if current_loss < best_loss:
				best_loss = current_loss
				best_momentum = current_momentum
			
			# Record history
			momenta_history.append(current_momentum)
			loss_history.append(current_loss)
			
			# Decay learning rate
			current_lr *= lr_decay
			
			# Print progress
			if verbose and (iteration + 1) % 10 == 0:
				print(f"Iter {iteration + 1}/{n_iterations}: Loss = {current_loss:.6f}, Best = {best_loss:.6f}, LR = {current_lr:.4f}")
				if true_momentum is not None:
					error = np.linalg.norm(np.array(best_momentum) - np.array(true_momentum))
					print(f"  Momentum error: {error:.2f}")
			
			# Early stopping
			if best_loss < min_distance:
				if verbose:
					print(f"\nMinimum distance threshold reached at iteration {iteration + 1}!")
				break
		
		# Final results
		if verbose:
			print(f"\nOptimization complete!")
			print(f"Best loss: {best_loss:.6f}")
			print(f"Best momentum: {best_momentum}")
			if true_momentum is not None:
				final_error = np.linalg.norm(np.array(best_momentum) - np.array(true_momentum))
				print(f"Final momentum error: {final_error:.2f}")
		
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


def plot_gradient_mcmc_results(results, true_momentum=None, save_path='gradient_mcmc_results.png'):
	"""
	Plot results from gradient-guided MCMC.
	
	Args:
		results: Results dictionary from run_gradient_mcmc
		true_momentum: True momentum for reference
		save_path: Path to save plot
	"""
	fig, axes = plt.subplots(2, 2, figsize=(14, 10))
	
	momenta = np.array(results['momenta_history'])
	losses = np.array(results['loss_history'])
	grad_norms = np.array(results['gradient_norms'])
	methods = results['method_history']
	
	# Plot 1: Loss over time
	ax = axes[0, 0]
	ax.plot(losses, 'b-', linewidth=2, label='Loss')
	ax.axhline(y=results['best_loss'], color='r', linestyle='--', label=f'Best: {results["best_loss"]:.6f}')
	
	# Color MCMC steps differently
	mcmc_indices = [i for i, m in enumerate(methods) if 'mcmc' in m]
	if mcmc_indices:
		ax.scatter(mcmc_indices, losses[mcmc_indices], c='orange', s=50, alpha=0.5, label='MCMC steps', zorder=5)
	
	ax.set_xlabel('Iteration', fontsize=11)
	ax.set_ylabel('EMD Loss', fontsize=11)
	ax.set_title('Loss Evolution', fontsize=12, fontweight='bold')
	ax.legend(fontsize=9)
	ax.grid(True, alpha=0.3)
	ax.set_yscale('log')
	
	# Plot 2: Gradient norms
	ax = axes[0, 1]
	grad_indices = [i for i, g in enumerate(grad_norms) if g > 0]
	if grad_indices:
		ax.plot(grad_indices, [grad_norms[i] for i in grad_indices], 'g-', linewidth=2)
		ax.set_xlabel('Iteration', fontsize=11)
		ax.set_ylabel('Gradient Norm', fontsize=11)
		ax.set_title('Gradient Magnitude', fontsize=12, fontweight='bold')
		ax.grid(True, alpha=0.3)
		ax.set_yscale('log')
	
	# Plot 3: Momentum trajectory (x-y)
	ax = axes[1, 0]
	ax.plot(momenta[:, 0], momenta[:, 1], 'o-', color='blue', alpha=0.6, markersize=4, linewidth=1.5, label='Trajectory')
	ax.plot(momenta[0, 0], momenta[0, 1], 'go', markersize=10, label='Start')
	ax.plot(momenta[-1, 0], momenta[-1, 1], 'ro', markersize=10, label='End')
	
	if true_momentum is not None:
		ax.plot(true_momentum[0], true_momentum[1], 'k*', markersize=15, label='Truth')
	
	ax.set_xlabel('px', fontsize=11)
	ax.set_ylabel('py', fontsize=11)
	ax.set_title('Momentum Trajectory (x-y)', fontsize=12, fontweight='bold')
	ax.legend(fontsize=9)
	ax.grid(True, alpha=0.3)
	
	# Plot 4: Momentum components over time
	ax = axes[1, 1]
	ax.plot(momenta[:, 0], 'r-', label='px', linewidth=2, alpha=0.7)
	ax.plot(momenta[:, 1], 'g-', label='py', linewidth=2, alpha=0.7)
	ax.plot(momenta[:, 2], 'b-', label='pz', linewidth=2, alpha=0.7)
	
	if true_momentum is not None:
		ax.axhline(y=true_momentum[0], color='r', linestyle='--', alpha=0.5)
		ax.axhline(y=true_momentum[1], color='g', linestyle='--', alpha=0.5)
		ax.axhline(y=true_momentum[2], color='b', linestyle='--', alpha=0.5)
	
	ax.set_xlabel('Iteration', fontsize=11)
	ax.set_ylabel('Momentum', fontsize=11)
	ax.set_title('Momentum Components', fontsize=12, fontweight='bold')
	ax.legend(fontsize=9)
	ax.grid(True, alpha=0.3)
	
	plt.tight_layout()
	plt.savefig(save_path, dpi=150, bbox_inches='tight')
	print(f"Plot saved to {save_path}")
	plt.close()


if __name__ == "__main__":
	print("Gradient-Guided MCMC Module")
	print("=" * 60)
	print("\nThis module provides gradient-based optimization for momentum inference.")
	print("\nTo use this module:")
	print("1. Load your latent diffusion model")
	print("2. Wrap it with DifferentiableLDMGenerator")
	print("3. Initialize GradientGuidedMCMC with the generator")
	print("4. Call run_gradient_mcmc() with your target image")
	print("\nExample usage is provided in run_gradient_mcmc_example.py")
