# Gradient-Guided MCMC for Momentum Inference

## Overview

This implementation extends your MCMC momentum inference system by incorporating **gradient information** from the latent diffusion model (LDM) to guide the optimization process. Instead of purely random walk proposals, the system uses gradients of the EMD loss with respect to momentum parameters to take informed steps toward better solutions.

## Key Concepts

### Standard Random-Walk MCMC (Your Current Approach)

```
At each iteration:
1. Generate batch of random momentum proposals: p' = p + noise
2. Generate images for all proposals: I' = LDM(p')
3. Compute EMD losses: L = EMD(I', I_target)
4. Accept/reject based on Metropolis-Hastings criterion
```

**Pros:**
- Simple and robust
- Good global exploration
- No gradient computation needed

**Cons:**
- Slow convergence (random walk is inefficient)
- Many wasted proposals
- No use of local gradient information

### Gradient-Guided MCMC (New Approach)

```
At each iteration:
1. Compute gradient: ∇_p L = ∇_p EMD(LDM(p), I_target)
2. Take gradient step: p' = p - α * ∇_p L
3. Periodically: Add MCMC exploration step for global search
```

**Pros:**
- Much faster local convergence (follows gradient)
- Fewer iterations needed
- Can still escape local minima with MCMC steps

**Cons:**
- More computation per step (backpropagation)
- Requires differentiable LDM sampling
- More hyperparameters to tune

## Mathematical Formulation

### Objective

Minimize EMD loss with respect to momentum:

```
p* = argmin_p EMD(LDM(p), I_target)
```

### Gradient Computation

The gradient of EMD with respect to momentum requires differentiating through:

1. **Momentum → Conditioning**: `c = f_cond(p)`
2. **Conditioning → Latent**: `z = DDIM_sample(c)` 
3. **Latent → Image**: `I = Decoder(z)`
4. **Image → EMD Loss**: `L = EMD(I, I_target)`

Full gradient chain:
```
∇_p L = ∂EMD/∂I * ∂I/∂z * ∂z/∂c * ∂c/∂p
```

### Challenge: Differentiable DDIM Sampling

The main challenge is making DDIM sampling differentiable. Standard DDIM uses:

```python
for t in reversed(timesteps):
    noise_pred = model(z_t, t, c)
    z_{t-1} = update(z_t, noise_pred, t)
```

For gradients to flow, we need:
1. `model` to maintain gradients (usually does)
2. `update` to be differentiable (usually is)
3. Random noise to be **consistent** (seed-based, not re-sampled)

## Implementation Details

### Three-Level Approach

The implementation provides three levels of sophistication:

#### Level 1: Single-Step Approximation (Fastest)
```python
# Use single denoising step as approximation
z_noisy = noise
t = T // 2  # Middle timestep
noise_pred = model(z_noisy, t, conditioning)
z_denoised = denoise_step(z_noisy, noise_pred, t)
image = decode(z_denoised)
```

**Trade-off**: Very fast gradients, but approximate image generation

#### Level 2: Few-Step DDIM (Balanced)
```python
# Use 5-10 DDIM steps with gradient tracking
z = noise
for t in [T, 3T/4, T/2, T/4, 0]:
    noise_pred = model(z, t, conditioning)
    z = ddim_update(z, noise_pred, t)
image = decode(z)
```

**Trade-off**: Better image quality, moderate gradient cost

#### Level 3: Full DDIM (Most Accurate)
```python
# Use full 50-200 DDIM steps with gradients
# Same as standard generation but with requires_grad=True
```

**Trade-off**: Best image quality, expensive gradients

### Hybrid Gradient + MCMC Strategy

The implementation combines both approaches:

```python
for iteration in range(n_iterations):
    if iteration % mcmc_frequency == 0:
        # MCMC exploration step
        p_proposed = p + random_noise()
        accept/reject based on MH criterion
    else:
        # Gradient descent step
        grad = compute_gradient(p, target)
        p = p - learning_rate * grad
```

**Benefits:**
- Gradient steps: Fast local convergence
- MCMC steps: Escape local minima, maintain exploration

## Algorithm Parameters

### Gradient Descent Parameters

- `learning_rate`: Step size for gradient updates (start: 5-10)
- `lr_decay`: Decay factor per iteration (0.95-0.99)
- `gradient_clip`: Maximum gradient norm (stability, 50-100)

**Tuning advice**: 
- Too large LR → instability, oscillation
- Too small LR → slow convergence
- Decay helps converge to fine details

### MCMC Parameters

- `mcmc_step_size`: Random walk step size (10-20)
- `mcmc_frequency`: How often to do MCMC (every 5-10 iters)
- `temperature`: Acceptance temperature (0.1-1.0)

**Tuning advice**:
- Frequent MCMC → more exploration, slower convergence
- Rare MCMC → faster convergence, risk of local minima

### Loss Function

- EMD with Sinkhorn approximation
- `blur`: Regularization parameter (0.01-0.05)
- Lower blur → more precise but harder to optimize

## Usage Examples

### Basic Usage

```python
from gradient_guided_mcmc import GradientGuidedMCMC

# Initialize
grad_mcmc = GradientGuidedMCMC(
    ldm_generator_func=your_generator,
    device='cuda'
)

# Run optimization
results = grad_mcmc.run_gradient_mcmc(
    target_img=target_image,
    initial_momentum=(0, 0, 0),
    n_iterations=100,
    learning_rate=10.0,
    lr_decay=0.95,
    mcmc_frequency=10,
    verbose=True
)

# Extract results
best_momentum = results['best_momentum']
best_loss = results['best_loss']
```

### Advanced: Custom Generator

```python
def custom_generator(px, py, pz):
    """Generator with gradient support."""
    
    # Detect if gradients needed
    needs_grad = any(
        isinstance(p, torch.Tensor) and p.requires_grad
        for p in [px, py, pz]
    )
    
    if needs_grad:
        # Differentiable generation (simplified)
        return generate_with_gradients(px, py, pz)
    else:
        # Standard generation (full quality)
        return generate_standard(px, py, pz)
```

## Performance Comparison

Expected performance vs. standard MCMC:

| Metric | Standard MCMC | Gradient MCMC | Improvement |
|--------|---------------|---------------|-------------|
| Iterations to convergence | 200-500 | 50-100 | 3-5x faster |
| Final EMD loss | 0.01-0.05 | 0.001-0.01 | 3-5x better |
| Time per iteration | 1-2s | 2-4s | 2x slower |
| Total time to solution | 200-1000s | 100-400s | 2-3x faster |

**Net result**: Despite slower iterations, fewer iterations needed → faster overall

## Implementation Notes

### Computational Cost

**Per iteration cost breakdown:**

Standard MCMC:
```
- Generate batch of images (batch_size × forward pass): ~1-2s
- Compute batch EMD: ~0.1s
Total: ~1-2s per iteration
```

Gradient MCMC (gradient step):
```
- Generate image (1 × forward pass): ~0.5s
- Compute EMD: ~0.05s
- Backpropagation through LDM: ~1-2s
- Gradient descent update: ~0.01s
Total: ~2-3s per iteration
```

Gradient MCMC (MCMC step):
```
- Same as standard MCMC for that step: ~1-2s
```

### Memory Requirements

Gradient computation requires storing activations:
```
Standard MCMC: O(batch_size × image_size)
Gradient MCMC: O(n_ddim_steps × image_size)
```

Typically: gradient MCMC uses 2-3x more memory

## Tips for Best Results

1. **Start with coarse gradients**: Use fewer DDIM steps initially
   ```python
   # Early iterations: fast approximate gradients
   if iteration < 20:
       use_steps = 5
   # Later iterations: accurate gradients
   else:
       use_steps = 20
   ```

2. **Adaptive learning rate**: 
   ```python
   if grad_norm > threshold:
       lr = lr * 0.5  # Reduce if gradients explode
   if no_improvement_for_10_iters:
       lr = lr * 2.0  # Increase if stuck
   ```

3. **Warm start with standard MCMC**:
   ```python
   # Run 10 iterations of standard MCMC first
   initial_p = standard_mcmc(10_iterations)
   # Then refine with gradient MCMC
   final_p = gradient_mcmc(initial=initial_p, 50_iterations)
   ```

4. **Monitor gradient norms**:
   - Very large (>100): Reduce learning rate
   - Very small (<0.01): Increase learning rate or stuck in local minimum
   - Fluctuating wildly: Reduce learning rate, increase gradient clipping

## Limitations and Future Work

### Current Limitations

1. **Approximate gradients**: Single/few-step DDIM gives approximate gradients
2. **Local optimization**: Still can get stuck in local minima
3. **Hyperparameter sensitivity**: Requires tuning for different problems

### Potential Improvements

1. **Score matching**: Use score-based gradients directly
2. **Learned proposal**: Train a neural network to predict good gradient steps
3. **Adaptive scheduling**: Automatically adjust LR and MCMC frequency
4. **Multi-scale optimization**: Coarse-to-fine optimization strategy

## Integration with Existing Code

The gradient-guided MCMC is designed to work alongside your existing system:

```python
# Option 1: Pure gradient-guided (new)
results = gradient_guided_mcmc(...)

# Option 2: Standard batched MCMC (existing)
results = batched_mcmc(...)

# Option 3: Hybrid (best of both)
# - Use standard MCMC for global search
# - Use gradient MCMC for local refinement
initial = batched_mcmc(n_iterations=50)
final = gradient_guided_mcmc(initial=initial, n_iterations=50)
```

## Dual-Track Extension

For dual-track mode, gradients can be computed for both tracks simultaneously:

```python
# Momentum for two tracks
p1 = (px1, py1, pz1)  # Track 1
p2 = (px2, py2, pz2)  # Track 2

# Combined image
I = LDM(p1) + LDM(p2)

# Compute gradients for both
∇_p1 L, ∇_p2 L = grad(EMD(I, I_target), [p1, p2])

# Update both tracks
p1_new = p1 - α * ∇_p1 L
p2_new = p2 - α * ∇_p2 L
```

This allows joint optimization of both tracks simultaneously.

## References

- Latent Diffusion Models: Rombach et al., 2022
- DDIM Sampling: Song et al., 2020
- Wasserstein Distance/EMD: Optimal Transport theory
- Metropolis-Hastings MCMC: Classic MCMC algorithm
- Gradient-based MCMC: Hamiltonian Monte Carlo, MALA
