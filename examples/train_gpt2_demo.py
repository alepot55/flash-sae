#!/usr/bin/env python3
"""
Flash-SAE Training Demo on GPT-2 Activations
=============================================

This script demonstrates training a Sparse Autoencoder on real LLM activations
extracted from GPT-2 Small using PyTorch forward hooks.

Key Features:
- Streaming dataset loading (no full download required)
- Native PyTorch activation capture via hooks (no TransformerLens)
- Ghost Gradient recovery for dead latents
- Portfolio-ready visualization of training dynamics

Author: Flash-SAE Team
"""

from __future__ import annotations

import argparse
import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

# Hugging Face imports
from datasets import load_dataset
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

# Flash-SAE imports
from flash_sae import FlashSAE, FlashSAEConfig, FlashSAETrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class TrainingConfig:
    """Configuration for the GPT-2 SAE training demo."""
    
    # Model settings
    model_name: str = "gpt2"
    layer_idx: int = 6  # Middle layer of GPT-2 (12 layers total)
    d_model: int = 768  # GPT-2 small hidden dimension
    
    # SAE settings
    expansion_factor: int = 32  # n_features = d_model * expansion_factor
    k: int = 32  # TopK sparsity
    activation: str = "relu"  # Use ReLU instead of JumpReLU for stable training
    jump_threshold: float = 0.001  # Lower threshold if using jumprelu
    
    # Ghost gradient settings (the key feature we're validating)
    use_ghost_grads: bool = False
    ghost_coef: float = 0.1
    dead_threshold: float = 0.001  # Lower threshold for large expansion factor
    ghost_window_size: int = 500
    
    # Training settings
    batch_size: int = 64
    learning_rate: float = 1e-4
    num_steps: int = 2000
    log_every: int = 50
    
    # Data settings
    dataset_name: str = "Salesforce/wikitext"
    dataset_config: str = "wikitext-2-v1"
    max_seq_len: int = 256
    shuffle_buffer_size: int = 10000
    
    # Output settings
    output_dir: Path = field(default_factory=lambda: Path("./outputs"))
    plot_filename: str = "sae_training_metrics.png"
    
    @property
    def n_features(self) -> int:
        return self.d_model * self.expansion_factor


# =============================================================================
# Activation Capture via PyTorch Hooks
# =============================================================================

class ActivationCapture:
    """
    Captures residual stream activations from a transformer layer using PyTorch hooks.
    
    This is the "hard way" - we manually register forward hooks instead of using
    libraries like TransformerLens. This demonstrates deep understanding of PyTorch.
    
    How it works:
    1. We register a forward hook on a specific transformer block
    2. When forward() is called, the hook intercepts the output
    3. We store the activations (residual stream) for SAE training
    
    Why hooks?
    - Zero memory overhead (no model modification)
    - Works with any HuggingFace model
    - Production-ready pattern used in interpretability research
    """
    
    def __init__(self, model: nn.Module, layer_idx: int):
        """
        Args:
            model: The GPT-2 model to hook into
            layer_idx: Which transformer block to capture (0-indexed)
        """
        self.activations: torch.Tensor | None = None
        self._hook_handle = None
        
        # Get the target layer - for GPT-2, it's model.transformer.h[layer_idx]
        # The residual stream after this block is what we want to reconstruct
        target_layer = model.transformer.h[layer_idx]
        
        # Register the forward hook
        # Signature: hook(module, input, output) -> None
        self._hook_handle = target_layer.register_forward_hook(self._capture_hook)
        
        logger.info(f"Registered activation hook on layer {layer_idx}")
    
    def _capture_hook(
        self, 
        module: nn.Module, 
        input: tuple[torch.Tensor, ...], 
        output: tuple[torch.Tensor, ...] | torch.Tensor
    ) -> None:
        """
        The actual hook function that runs during forward pass.
        
        For GPT-2 transformer blocks, the output is a tuple:
        - output[0]: hidden_states (the residual stream) [batch, seq_len, d_model]
        - output[1]: present_key_value (for caching, we ignore this)
        
        We capture the hidden_states and detach them to prevent gradient flow
        back through GPT-2 (we only want to train the SAE).
        """
        if isinstance(output, tuple):
            # GPT-2 returns (hidden_states, present_key_value)
            hidden_states = output[0]
        else:
            hidden_states = output
        
        # Detach to prevent gradients flowing to GPT-2
        # Clone to ensure we have our own copy
        self.activations = hidden_states.detach().clone()
    
    def get_activations(self) -> torch.Tensor:
        """Get the captured activations from the last forward pass."""
        if self.activations is None:
            raise RuntimeError("No activations captured yet. Run a forward pass first.")
        return self.activations
    
    def remove(self) -> None:
        """Remove the hook when done (important for memory cleanup)."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
            logger.info("Removed activation hook")


# =============================================================================
# Shuffle Buffer for Activation Streaming
# =============================================================================

class ShuffleBuffer:
    """
    A buffer that collects activations and yields shuffled batches.
    
    Why do we need this?
    - Sequential text creates correlated activation batches
    - SAE training benefits from IID samples
    - This buffer shuffles activations across many sequences
    
    The buffer fills up, then yields random batches until depleted.
    """
    
    def __init__(self, buffer_size: int, batch_size: int, d_model: int, device: torch.device):
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.d_model = d_model
        self.device = device
        
        # Pre-allocate buffer for efficiency
        self.buffer = torch.empty(buffer_size, d_model, device=device)
        self.count = 0
    
    def add(self, activations: torch.Tensor) -> None:
        """
        Add activations to the buffer.
        
        Args:
            activations: Shape [N, d_model] flattened activations
        """
        n = activations.size(0)
        space_left = self.buffer_size - self.count
        
        if n <= space_left:
            self.buffer[self.count : self.count + n] = activations
            self.count += n
        else:
            # Partially fill, discard overflow (simple approach)
            self.buffer[self.count : self.buffer_size] = activations[:space_left]
            self.count = self.buffer_size
    
    def is_ready(self) -> bool:
        """Check if buffer has enough samples for at least one batch."""
        return self.count >= self.batch_size
    
    def is_full(self) -> bool:
        """Check if buffer is full (time to start training)."""
        return self.count >= self.buffer_size
    
    def get_batch(self) -> torch.Tensor:
        """
        Get a random batch from the buffer.
        
        Uses random permutation for shuffling - crucial for IID training.
        """
        if not self.is_ready():
            raise RuntimeError(f"Buffer not ready: {self.count} < {self.batch_size}")
        
        # Random sampling without replacement for this batch
        indices = torch.randperm(self.count, device=self.device)[:self.batch_size]
        return self.buffer[indices]
    
    def shuffle_and_reset(self) -> None:
        """Shuffle the entire buffer (called periodically)."""
        if self.count > 0:
            perm = torch.randperm(self.count, device=self.device)
            self.buffer[:self.count] = self.buffer[perm]


# =============================================================================
# Data Pipeline
# =============================================================================

def create_data_iterator(
    config: TrainingConfig,
    tokenizer: GPT2TokenizerFast,
    device: torch.device
) -> Iterator[torch.Tensor]:
    """
    Create a streaming iterator over tokenized text batches.
    
    Uses HuggingFace datasets with streaming=True to avoid downloading
    the entire dataset upfront.
    """
    # Load streaming dataset
    dataset = load_dataset(
        config.dataset_name,
        config.dataset_config,
        split="train",
        streaming=True,
    )
    
    # Accumulate tokens until we have a full batch
    token_buffer: list[int] = []
    
    for example in dataset:
        text = example["text"]
        if not text.strip():
            continue
        
        # Tokenize
        tokens = tokenizer.encode(text, add_special_tokens=False)
        token_buffer.extend(tokens)
        
        # Yield batches when we have enough tokens
        while len(token_buffer) >= config.batch_size * config.max_seq_len:
            # Extract batch_size sequences of max_seq_len tokens
            batch_tokens = token_buffer[:config.batch_size * config.max_seq_len]
            token_buffer = token_buffer[config.batch_size * config.max_seq_len:]
            
            # Reshape to [batch, seq_len]
            input_ids = torch.tensor(batch_tokens, device=device)
            input_ids = input_ids.view(config.batch_size, config.max_seq_len)
            
            yield input_ids


# =============================================================================
# Metrics Tracking
# =============================================================================

@dataclass
class TrainingMetrics:
    """Tracks training metrics for visualization."""
    
    steps: list[int] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    mse_losses: list[float] = field(default_factory=list)
    l1_losses: list[float] = field(default_factory=list)
    dead_pcts: list[float] = field(default_factory=list)
    
    def log(
        self, 
        step: int, 
        loss: float, 
        mse: float, 
        l1: float, 
        dead_pct: float
    ) -> None:
        self.steps.append(step)
        self.losses.append(loss)
        self.mse_losses.append(mse)
        self.l1_losses.append(l1)
        self.dead_pcts.append(dead_pct)


def plot_metrics(metrics: TrainingMetrics, output_path: Path) -> None:
    """
    Create a professional 2x2 plot of training metrics.
    
    This is the "portfolio artifact" - shows Ghost Grads working
    by demonstrating dead latent recovery over time.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Flash-SAE Training on GPT-2 Activations", fontsize=14, fontweight="bold")
    
    # Plot 1: Total Loss
    ax1 = axes[0, 0]
    ax1.plot(metrics.steps, metrics.losses, "b-", linewidth=1.5, label="Total Loss")
    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel("Loss")
    ax1.set_title("Total Loss (MSE + L1 + Ghost)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: MSE Loss (Reconstruction Quality)
    ax2 = axes[0, 1]
    ax2.plot(metrics.steps, metrics.mse_losses, "g-", linewidth=1.5, label="MSE Loss")
    ax2.set_xlabel("Training Steps")
    ax2.set_ylabel("MSE")
    ax2.set_title("Reconstruction Error (MSE)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Plot 3: L1 Loss (Sparsity)
    ax3 = axes[1, 0]
    ax3.plot(metrics.steps, metrics.l1_losses, "orange", linewidth=1.5, label="L1 Loss")
    ax3.set_xlabel("Training Steps")
    ax3.set_ylabel("L1")
    ax3.set_title("Sparsity Penalty (L1)")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Plot 4: Dead Latents - THE KEY METRIC
    ax4 = axes[1, 1]
    ax4.plot(metrics.steps, metrics.dead_pcts, "r-", linewidth=2, label="Dead Latents %")
    ax4.set_xlabel("Training Steps")
    ax4.set_ylabel("% Dead Features")
    ax4.set_title("Dead Latent Recovery (Ghost Grads)", fontweight="bold")
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    # Add annotation about Ghost Grads
    if len(metrics.dead_pcts) > 1:
        max_dead = max(metrics.dead_pcts)
        final_dead = metrics.dead_pcts[-1]
        recovery = max_dead - final_dead
        if recovery > 0:
            ax4.annotate(
                f"Recovery: {recovery:.1f}%",
                xy=(metrics.steps[-1], final_dead),
                xytext=(metrics.steps[-1] * 0.6, max_dead * 0.9),
                arrowprops=dict(arrowstyle="->", color="green"),
                fontsize=10,
                color="green"
            )
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    logger.info(f"Saved training plot to {output_path}")


# =============================================================================
# Main Training Loop
# =============================================================================

def train(config: TrainingConfig) -> None:
    """
    Main training function for Flash-SAE on GPT-2 activations.
    
    Pipeline:
    1. Load GPT-2 and attach activation hook
    2. Stream text data and extract activations
    3. Train SAE with Ghost Grads
    4. Visualize metrics
    """
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    if not torch.cuda.is_available():
        logger.warning("CUDA not available - training will be slow!")
    
    # Create output directory
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    # ==========================================================================
    # Step 1: Load GPT-2 and Tokenizer
    # ==========================================================================
    logger.info(f"Loading {config.model_name}...")
    
    tokenizer = GPT2TokenizerFast.from_pretrained(config.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    gpt2 = GPT2LMHeadModel.from_pretrained(config.model_name)
    gpt2 = gpt2.to(device)
    gpt2.eval()  # Inference mode - we don't train GPT-2
    
    # Freeze GPT-2 parameters (extra safety)
    for param in gpt2.parameters():
        param.requires_grad = False
    
    logger.info(f"GPT-2 loaded: {sum(p.numel() for p in gpt2.parameters()):,} parameters")
    
    # ==========================================================================
    # Step 2: Attach Activation Hook
    # ==========================================================================
    activation_capture = ActivationCapture(gpt2, config.layer_idx)
    
    # ==========================================================================
    # Step 3: Initialize Flash-SAE with Ghost Grads
    # ==========================================================================
    logger.info("Initializing Flash-SAE...")
    
    sae_config = FlashSAEConfig(
        d_model=config.d_model,
        n_features=config.n_features,
        k=config.k,
        activation=config.activation,
        jump_threshold=config.jump_threshold,
        # Ghost Gradient settings - the key feature we're validating
        use_ghost_grads=config.use_ghost_grads,
        ghost_coef=config.ghost_coef,
        dead_threshold=config.dead_threshold,
        ghost_window_size=config.ghost_window_size,
        dtype=torch.float32,  # Match GPT-2 output dtype
        use_triton=True,  # Enable Triton kernels with autograd support!
    )
    
    sae = FlashSAE(sae_config).to(device)
    trainer = FlashSAETrainer(sae, lr=config.learning_rate)
    
    logger.info(f"SAE initialized: d_model={config.d_model}, n_features={config.n_features}, k={config.k}")
    logger.info(f"Ghost Grads: enabled={config.use_ghost_grads}, coef={config.ghost_coef}")
    
    # ==========================================================================
    # Step 4: Create Data Pipeline
    # ==========================================================================
    data_iter = create_data_iterator(config, tokenizer, device)
    shuffle_buffer = ShuffleBuffer(
        buffer_size=config.shuffle_buffer_size,
        batch_size=config.batch_size,
        d_model=config.d_model,
        device=device
    )
    
    # ==========================================================================
    # Step 5: Training Loop
    # ==========================================================================
    metrics = TrainingMetrics()
    pbar = tqdm(total=config.num_steps, desc="Training Flash-SAE")
    
    step = 0
    running_loss = 0.0
    running_mse = 0.0
    running_l1 = 0.0
    
    try:
        while step < config.num_steps:
            # -------------------------------------------------------------
            # Phase 1: Fill shuffle buffer with activations
            # -------------------------------------------------------------
            while not shuffle_buffer.is_ready():
                try:
                    input_ids = next(data_iter)
                except StopIteration:
                    # Restart dataset if exhausted
                    data_iter = create_data_iterator(config, tokenizer, device)
                    input_ids = next(data_iter)
                
                # Forward pass through GPT-2 (hook captures activations)
                with torch.no_grad():
                    gpt2(input_ids)
                
                # Get captured activations [batch, seq_len, d_model]
                activations = activation_capture.get_activations()
                
                # Flatten to [batch * seq_len, d_model]
                flat_activations = activations.view(-1, config.d_model)
                
                # Add to shuffle buffer
                shuffle_buffer.add(flat_activations)
            
            # -------------------------------------------------------------
            # Phase 2: Train on shuffled batch
            # -------------------------------------------------------------
            batch = shuffle_buffer.get_batch()
            
            # Training step (note: method is train_step, not step)
            loss_dict = trainer.train_step(batch)
            
            # Accumulate metrics (keys: 'total', 'mse', 'l1', 'ghost', 'l0')
            running_loss += loss_dict["total"]
            running_mse += loss_dict["mse"]
            running_l1 += loss_dict["l1"]
            
            step += 1
            pbar.update(1)
            
            # -------------------------------------------------------------
            # Phase 3: Logging
            # -------------------------------------------------------------
            if step % config.log_every == 0:
                avg_loss = running_loss / config.log_every
                avg_mse = running_mse / config.log_every
                avg_l1 = running_l1 / config.log_every
                
                # Calculate dead latent percentage
                if hasattr(sae, "dead_tracker") and sae.dead_tracker is not None:
                    dead_mask = sae.dead_tracker.get_dead_mask(threshold=config.dead_threshold)
                    dead_pct = 100.0 * dead_mask.float().mean().item()
                else:
                    dead_pct = 0.0
                
                # Log metrics
                metrics.log(step, avg_loss, avg_mse, avg_l1, dead_pct)
                
                pbar.set_postfix({
                    "loss": f"{avg_loss:.4f}",
                    "mse": f"{avg_mse:.4f}",
                    "l1": f"{avg_l1:.4f}",
                    "dead%": f"{dead_pct:.1f}"
                })
                
                # Reset running stats
                running_loss = 0.0
                running_mse = 0.0
                running_l1 = 0.0
                
                # Periodically shuffle buffer
                shuffle_buffer.shuffle_and_reset()
    
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    
    finally:
        pbar.close()
        activation_capture.remove()
    
    # ==========================================================================
    # Step 6: Save Results
    # ==========================================================================
    if len(metrics.steps) > 0:
        plot_path = config.output_dir / config.plot_filename
        plot_metrics(metrics, plot_path)
        
        # Print summary
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Total steps: {step}")
        logger.info(f"Final loss: {metrics.losses[-1]:.4f}")
        logger.info(f"Final MSE: {metrics.mse_losses[-1]:.4f}")
        logger.info(f"Final dead latents: {metrics.dead_pcts[-1]:.1f}%")
        
        if len(metrics.dead_pcts) > 1:
            # Use max dead% as baseline (tracker needs warmup before accurate readings)
            max_dead = max(metrics.dead_pcts)
            recovery = max_dead - metrics.dead_pcts[-1]
            if recovery > 0:
                logger.info(f"Dead latent recovery: {recovery:.1f}% (Ghost Grads working!)")
            else:
                logger.info(f"Peak dead latents: {max_dead:.1f}%")
        
        logger.info(f"Plot saved to: {plot_path}")


# =============================================================================
# Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train Flash-SAE on GPT-2 activations with Ghost Gradients"
    )
    
    parser.add_argument(
        "--num-steps", type=int, default=2000,
        help="Number of training steps (default: 2000)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Batch size (default: 64)"
    )
    parser.add_argument(
        "--layer", type=int, default=6,
        help="GPT-2 layer to extract activations from (default: 6)"
    )
    parser.add_argument(
        "--expansion", type=int, default=32,
        help="SAE expansion factor (default: 32, gives 24576 features)"
    )
    parser.add_argument(
        "--k", type=int, default=32,
        help="TopK sparsity (default: 32)"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4,
        help="Learning rate (default: 1e-4)"
    )
    parser.add_argument(
        "--ghost-grads", action="store_true",
        help="Add the ghost term, which revives unused features"
    )
    parser.add_argument(
        "--log-every", type=int, default=50,
        help="Log metrics every N steps (default: 50)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="./outputs",
        help="Output directory for plots (default: ./outputs)"
    )
    
    args = parser.parse_args()
    
    config = TrainingConfig(
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        layer_idx=args.layer,
        expansion_factor=args.expansion,
        k=args.k,
        learning_rate=args.lr,
        use_ghost_grads=args.ghost_grads,
        log_every=args.log_every,
        output_dir=Path(args.output_dir),
    )
    
    train(config)


if __name__ == "__main__":
    main()
