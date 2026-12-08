"""
Benchmark: Gradient-Guided MCMC vs Standard MCMC
==================================================
This script compares the performance of gradient-guided MCMC with your existing
standard batched MCMC approach.

Metrics compared:
- Convergence speed (iterations to threshold)
- Final accuracy (EMD loss)
- Computational cost (time per iteration, total time)
- Momentum error (distance from true momentum)
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import torch
import time
from datetime import datetime

sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append("/n/home11/zimani/latent-diffusion")

from gradient_mcmc_production import (
	load_ldm_model,
	DifferentiableLDMGenerator,
	run_gradient_guided_mcmc,
	CONFIG_PATH,
	CHECKPOINT_PATH,
	BACKGROUND_THRESHOLD
)

# Import your existing standard MCMC (if available)
# from run_mcmc import run_mcmc, batch_emd_loss

import warnings
warnings.filterwarnings("ignore")


def run_standard_mcmc_baseline(
	generator,
	target_img,
	true_momentum=None,
	n_iterations=100,
	batch_size=16,
	momentum_std=10.0,
	temperature=0.1,
	verbose=True
):
	"""
	Run standard random-walk MCMC for comparison.
	This is a simplified version of your existing MCMC.
	"""
	# Initialize
	current_momentum = (0.0, 0.0, 0.0)
	
	# Convert target to tensor
	if not isinstance(target_img, torch.Tensor):
		target_img = torch.tensor(target_img, dtype=torch.float32, device='cuda')
	
	# Compute initial loss
	with torch.no_grad():
		from gradient_mcmc_production import emd_loss_with_gradients
		init_img = generator(*current_momentum)
		init_loss = emd_loss_with_gradients(init_img, target_img).item()
	
	# Track best
	best_momentum = current_momentum
	best_loss = init_loss
	
	momenta_history = [current_momentum]
	loss_history = [init_loss]
	
	if verbose:
		print(f"Standard MCMC")
		print(f"Initial loss: {init_loss:.6f}")
	
	# MCMC loop
	for iteration in range(n_iterations):
		# Generate batch of proposals
		proposals = []
		for _ in range(batch_size):
			proposal = (
				current_momentum[0] + np.random.normal(0, momentum_std),
				current_momentum[1] + np.random.normal(0, momentum_std),
				current_momentum[2] + np.random.normal(0, momentum_std)
			)
			proposals.append(proposal)
		
		# Evaluate all proposals
		losses = []
		with torch.no_grad():
			from gradient_mcmc_production import emd_loss_with_gradients
			for prop in proposals:
				img = generator(*prop)
				loss = emd_loss_with_gradients(img, target_img).item()
				losses.append(loss)
		
		# Find best proposal
		best_idx = np.argmin(losses)
		proposed_momentum = proposals[best_idx]
		proposed_loss = losses[best_idx]
		
		# Metropolis-Hastings acceptance
		current_loss = loss_history[-1]
		delta = proposed_loss - current_loss
		accept_prob = np.exp(-delta / temperature) if delta > 0 else 1.0
		
		if np.random.random() < accept_prob:
			current_momentum = proposed_momentum
			current_loss = proposed_loss
		else:
			current_loss = loss_history[-1]
		
		# Update best
		if current_loss < best_loss:
			best_loss = current_loss
			best_momentum = current_momentum
		
		# Record
		momenta_history.append(current_momentum)
		loss_history.append(current_loss)
		
		if verbose and (iteration + 1) % 20 == 0:
			print(f"  Iter {iteration + 1}: Loss={current_loss:.6f} | Best={best_loss:.6f}")
	
	return {
		'best_momentum': best_momentum,
		'best_loss': best_loss,
		'momenta_history': momenta_history,
		'loss_history': loss_history,
		'iterations_run': len(momenta_history) - 1
	}


def compare_methods(
	generator,
	target_img,
	true_momentum,
	n_iterations=100,
	device='cuda'
):
	"""
	Run both methods and compare results.
	"""
	print("=" * 70)
	print("Method Comparison")
	print("=" * 70)
	print(f"\nTrue momentum: ({true_momentum[0]:.2f}, {true_momentum[1]:.2f}, {true_momentum[2]:.2f})")
	print(f"Target: {n_iterations} iterations each\n")
	
	results = {}
	
	# ==== Standard MCMC ====
	print("\n" + "-" * 70)
	print("Running STANDARD MCMC (batched random walk)")
	print("-" * 70)
	start_time = time.time()
	
	results['standard'] = run_standard_mcmc_baseline(
		generator=generator,
		target_img=target_img,
		true_momentum=true_momentum,
		n_iterations=n_iterations,
		batch_size=16,
		momentum_std=10.0,
		temperature=0.1,
		verbose=True
	)
	
	results['standard']['time'] = time.time() - start_time
	results['standard']['name'] = 'Standard MCMC'
	
	# Compute error
	error = np.linalg.norm(
		np.array(results['standard']['best_momentum']) - np.array(true_momentum)
	)
	results['standard']['error'] = error
	
	print(f"\nStandard MCMC Results:")
	print(f"  Time: {results['standard']['time']:.2f}s")
	print(f"  Final loss: {results['standard']['best_loss']:.6f}")
	print(f"  Momentum error: {error:.2f}")
	print(f"  Found: ({results['standard']['best_momentum'][0]:.2f}, {results['standard']['best_momentum'][1]:.2f}, {results['standard']['best_momentum'][2]:.2f})")
	
	# ==== Gradient-Guided MCMC ====
	print("\n" + "-" * 70)
	print("Running GRADIENT-GUIDED MCMC")
	print("-" * 70)
	start_time = time.time()
	
	results['gradient'] = run_gradient_guided_mcmc(
		generator=generator,
		target_img=target_img,
		true_momentum=true_momentum,
		initial_momentum=(0.0, 0.0, 0.0),
		n_iterations=n_iterations,
		learning_rate=10.0,
		lr_decay=0.95,
		mcmc_frequency=10,
		device=device,
		verbose=True
	)
	
	results['gradient']['time'] = time.time() - start_time
	results['gradient']['name'] = 'Gradient MCMC'
	
	# Compute error
	error = np.linalg.norm(
		np.array(results['gradient']['best_momentum']) - np.array(true_momentum)
	)
	results['gradient']['error'] = error
	
	print(f"\nGradient MCMC Results:")
	print(f"  Time: {results['gradient']['time']:.2f}s")
	print(f"  Final loss: {results['gradient']['best_loss']:.6f}")
	print(f"  Momentum error: {error:.2f}")
	print(f"  Found: ({results['gradient']['best_momentum'][0]:.2f}, {results['gradient']['best_momentum'][1]:.2f}, {results['gradient']['best_momentum'][2]:.2f})")
	
	return results


def plot_comparison(results, true_momentum, save_path='mcmc_comparison.png'):
	"""
	Create comparison plots.
	"""
	fig, axes = plt.subplots(2, 3, figsize=(18, 10))
	
	# Extract data
	standard = results['standard']
	gradient = results['gradient']
	
	standard_momenta = np.array(standard['momenta_history'])
	gradient_momenta = np.array(gradient['momenta_history'])
	
	standard_losses = np.array(standard['loss_history'])
	gradient_losses = np.array(gradient['loss_history'])
	
	# Plot 1: Loss over iterations
	ax = axes[0, 0]
	ax.plot(standard_losses, 'b-', linewidth=2, label='Standard MCMC', alpha=0.7)
	ax.plot(gradient_losses, 'r-', linewidth=2, label='Gradient MCMC', alpha=0.7)
	ax.set_xlabel('Iteration', fontsize=11)
	ax.set_ylabel('EMD Loss', fontsize=11)
	ax.set_title('Loss Evolution', fontsize=12, fontweight='bold')
	ax.legend(fontsize=10)
	ax.grid(True, alpha=0.3)
	ax.set_yscale('log')
	
	# Plot 2: Loss (linear scale, zoomed)
	ax = axes[0, 1]
	ax.plot(standard_losses, 'b-', linewidth=2, label='Standard MCMC', alpha=0.7)
	ax.plot(gradient_losses, 'r-', linewidth=2, label='Gradient MCMC', alpha=0.7)
	ax.set_xlabel('Iteration', fontsize=11)
	ax.set_ylabel('EMD Loss', fontsize=11)
	ax.set_title('Loss Evolution (Linear)', fontsize=12, fontweight='bold')
	ax.legend(fontsize=10)
	ax.grid(True, alpha=0.3)
	
	# Plot 3: Momentum error over time
	ax = axes[0, 2]
	
	standard_errors = [
		np.linalg.norm(np.array(m) - np.array(true_momentum))
		for m in standard_momenta
	]
	gradient_errors = [
		np.linalg.norm(np.array(m) - np.array(true_momentum))
		for m in gradient_momenta
	]
	
	ax.plot(standard_errors, 'b-', linewidth=2, label='Standard MCMC', alpha=0.7)
	ax.plot(gradient_errors, 'r-', linewidth=2, label='Gradient MCMC', alpha=0.7)
	ax.set_xlabel('Iteration', fontsize=11)
	ax.set_ylabel('Momentum Error (L2)', fontsize=11)
	ax.set_title('Momentum Error Evolution', fontsize=12, fontweight='bold')
	ax.legend(fontsize=10)
	ax.grid(True, alpha=0.3)
	ax.set_yscale('log')
	
	# Plot 4: Trajectory in px-py space
	ax = axes[1, 0]
	ax.plot(standard_momenta[:, 0], standard_momenta[:, 1], 'b-', linewidth=2, 
	        alpha=0.5, label='Standard MCMC')
	ax.plot(gradient_momenta[:, 0], gradient_momenta[:, 1], 'r-', linewidth=2, 
	        alpha=0.5, label='Gradient MCMC')
	ax.plot(true_momentum[0], true_momentum[1], 'k*', markersize=15, label='Truth')
	ax.plot(standard_momenta[0, 0], standard_momenta[0, 1], 'go', markersize=10, label='Start')
	ax.set_xlabel('px', fontsize=11)
	ax.set_ylabel('py', fontsize=11)
	ax.set_title('Momentum Trajectory (px-py)', fontsize=12, fontweight='bold')
	ax.legend(fontsize=9)
	ax.grid(True, alpha=0.3)
	
	# Plot 5: Trajectory in px-pz space
	ax = axes[1, 1]
	ax.plot(standard_momenta[:, 0], standard_momenta[:, 2], 'b-', linewidth=2, 
	        alpha=0.5, label='Standard MCMC')
	ax.plot(gradient_momenta[:, 0], gradient_momenta[:, 2], 'r-', linewidth=2, 
	        alpha=0.5, label='Gradient MCMC')
	ax.plot(true_momentum[0], true_momentum[2], 'k*', markersize=15, label='Truth')
	ax.set_xlabel('px', fontsize=11)
	ax.set_ylabel('pz', fontsize=11)
	ax.set_title('Momentum Trajectory (px-pz)', fontsize=12, fontweight='bold')
	ax.legend(fontsize=9)
	ax.grid(True, alpha=0.3)
	
	# Plot 6: Summary statistics
	ax = axes[1, 2]
	ax.axis('off')
	
	summary_text = f"""
COMPARISON SUMMARY

Standard MCMC:
  • Final Loss: {standard['best_loss']:.6f}
  • Final Error: {standard['error']:.2f}
  • Total Time: {standard['time']:.2f}s
  • Time/Iter: {standard['time']/standard['iterations_run']:.2f}s

Gradient MCMC:
  • Final Loss: {gradient['best_loss']:.6f}
  • Final Error: {gradient['error']:.2f}
  • Total Time: {gradient['time']:.2f}s
  • Time/Iter: {gradient['time']/gradient['iterations_run']:.2f}s

IMPROVEMENTS:
  • Loss: {standard['best_loss']/gradient['best_loss']:.2f}x better
  • Error: {standard['error']/max(gradient['error'], 0.01):.2f}x better
  • Time: {standard['time']/gradient['time']:.2f}x {'faster' if standard['time'] < gradient['time'] else 'slower'}
"""
	
	ax.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
	        verticalalignment='center', transform=ax.transAxes)
	
	plt.tight_layout()
	plt.savefig(save_path, dpi=150, bbox_inches='tight')
	print(f"\nComparison plot saved to: {save_path}")
	plt.close()


def main():
	"""
	Run full comparison benchmark.
	"""
	print("=" * 70)
	print("MCMC Methods Comparison Benchmark")
	print("=" * 70)
	print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
	
	device = 'cuda' if torch.cuda.is_available() else 'cpu'
	print(f"Device: {device}")
	
	# Load model
	print("\nLoading latent diffusion model...")
	from omegaconf import OmegaConf
	from ldm.util import instantiate_from_config
	
	config = OmegaConf.load(CONFIG_PATH)
	pl_sd = torch.load(CHECKPOINT_PATH, map_location="cpu")
	sd = pl_sd["state_dict"]
	
	model = instantiate_from_config(config.model)
	model.load_state_dict(sd, strict=False)
	model.to(device)
	model.eval()
	print("✓ Model loaded")
	
	# Create generator
	generator = DifferentiableLDMGenerator(
		model,
		device=device,
		ddim_steps_standard=50,
		ddim_steps_gradient=10
	)
	
	# Test cases
	test_cases = [
		(314.0, -126.4, 249.1),  # Sample 1
		(292.5, 130.7, 70.8),    # Sample 2
		(-382.6, 2.8, -16.3),    # Sample 3
	]
	
	print(f"\nRunning {len(test_cases)} test cases...")
	
	all_results = []
	
	for i, true_momentum in enumerate(test_cases):
		print("\n" + "=" * 70)
		print(f"TEST CASE {i+1}/{len(test_cases)}")
		print("=" * 70)
		
		# Generate target
		print(f"Generating target from momentum: {true_momentum}")
		with torch.no_grad():
			target_img = generator(*true_momentum)
		
		# Run comparison
		results = compare_methods(
			generator=generator,
			target_img=target_img,
			true_momentum=true_momentum,
			n_iterations=100,
			device=device
		)
		
		# Plot
		plot_comparison(
			results,
			true_momentum,
			save_path=f'comparison_case_{i+1}.png'
		)
		
		all_results.append(results)
	
	# Overall summary
	print("\n" + "=" * 70)
	print("OVERALL SUMMARY")
	print("=" * 70)
	
	standard_avg_loss = np.mean([r['standard']['best_loss'] for r in all_results])
	gradient_avg_loss = np.mean([r['gradient']['best_loss'] for r in all_results])
	
	standard_avg_error = np.mean([r['standard']['error'] for r in all_results])
	gradient_avg_error = np.mean([r['gradient']['error'] for r in all_results])
	
	standard_avg_time = np.mean([r['standard']['time'] for r in all_results])
	gradient_avg_time = np.mean([r['gradient']['time'] for r in all_results])
	
	print(f"\nAverage over {len(test_cases)} test cases:")
	print(f"\nStandard MCMC:")
	print(f"  Loss: {standard_avg_loss:.6f}")
	print(f"  Error: {standard_avg_error:.2f}")
	print(f"  Time: {standard_avg_time:.2f}s")
	
	print(f"\nGradient MCMC:")
	print(f"  Loss: {gradient_avg_loss:.6f}")
	print(f"  Error: {gradient_avg_error:.2f}")
	print(f"  Time: {gradient_avg_time:.2f}s")
	
	print(f"\nImprovement factors:")
	print(f"  Loss: {standard_avg_loss/gradient_avg_loss:.2f}x better")
	print(f"  Error: {standard_avg_error/max(gradient_avg_error, 0.01):.2f}x better")
	print(f"  Speed: {standard_avg_time/gradient_avg_time:.2f}x {'faster' if gradient_avg_time > standard_avg_time else 'slower'}")
	
	print("\n✓ Benchmark complete!")


if __name__ == "__main__":
	main()
