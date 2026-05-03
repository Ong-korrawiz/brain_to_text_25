"""
Training loop and trainer class for brain-to-text neural decoding.
Handles model initialization, training, validation, and checkpointing.
"""

import os
import json
import pickle
import logging
import pathlib
import sys
import time
import random
import math

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
import torchaudio.functional as F  # For edit distance
from omegaconf import OmegaConf

from ..data.dataset import BrainToTextDataset, train_test_split_indicies
from ..data.augmentations import apply_augmentations
from ..models.gru_decoder import GRUDecoder

# Optimize CUDA operations
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.deterministic = True
torch._dynamo.config.cache_size_limit = 64


class BrainToTextTrainer:
    """
    Trainer for brain-to-text phoneme decoding models.
    
    Handles:
    - Model initialization with GRUDecoder
    - Dataset loading (HDF5-based neural data)
    - Training loop with CTC loss and gradient clipping
    - Validation with phoneme error rate (PER) calculation
    - Checkpointing and early stopping
    """
    
    def __init__(self, config):
        """
        Initialize the trainer.
        
        Args:
            config (dict): OmegaConf config with training hyperparameters
        """
        self.config = config
        
        # Create output directories first (before logging setup)
        if config['mode'] == 'train':
            os.makedirs(config['output_dir'], exist_ok=True)
        
        if any([config.get('save_best_checkpoint', True),
                config.get('save_all_val_steps', False),
                config.get('save_final_model', False)]):
            os.makedirs(config['checkpoint_dir'], exist_ok=True)
        
        self.logger = self._setup_logging()
        self.device = self._setup_device()
        
        # Training state
        self.best_val_per = float('inf')
        self.best_val_loss = float('inf')
        self.model = None
        self.optimizer = None
        self.lr_scheduler = None
        self.ctc_loss = None
        self.train_loader = None
        self.val_loader = None
        
        # Set random seed
        if config['seed'] != -1:
            np.random.seed(config['seed'])
            random.seed(config['seed'])
            torch.manual_seed(config['seed'])
        
        self.logger.info("Initializing trainer...")
        
        # Initialize model, optimizer, and dataloaders
        self._init_model()
        self._init_optimizer_and_scheduler()
        self._init_dataloaders()
        
        self.logger.info("Trainer initialization complete")
    
    def _setup_logging(self):
        """Setup logging to file and stdout."""
        logger = logging.getLogger(__name__)
        
        # Clear existing handlers
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(fmt='%(asctime)s: %(message)s')
        
        # File handler (if in training mode)
        if self.config['mode'] == 'train':
            fh = logging.FileHandler(os.path.join(self.config['output_dir'], 'training_log'))
            fh.setFormatter(formatter)
            logger.addHandler(fh)
        
        # Stdout handler
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        logger.addHandler(sh)
        
        return logger
    
    def _setup_device(self):
        """Setup GPU or CPU device."""
        if not torch.cuda.is_available():
            self.logger.info("CUDA not available, using CPU")
            return torch.device('cpu')
        
        gpu_num = self.config.get('gpu_number', '0')
        try:
            gpu_num = int(gpu_num)
        except (ValueError, TypeError):
            self.logger.warning(f"Invalid gpu_number: {gpu_num}. Using GPU 0")
            gpu_num = 0
        
        max_gpu = torch.cuda.device_count() - 1
        if gpu_num > max_gpu:
            self.logger.warning(f"GPU {gpu_num} not available. Using GPU 0")
            gpu_num = 0
        
        try:
            device = torch.device(f'cuda:{gpu_num}')
            # Test device
            test_tensor = torch.tensor([1.0]).to(device)
            _ = test_tensor * 2
            self.logger.info(f'Using device: {device}')
            return device
        except Exception as e:
            self.logger.error(f"Error initializing GPU {gpu_num}: {e}. Falling back to CPU")
            return torch.device('cpu')
    
    def _init_model(self):
        """Initialize GRUDecoder model."""
        self.model = GRUDecoder(
            neural_dim=self.config['model']['n_input_features'],
            n_units=self.config['model']['n_units'],
            n_days=len(self.config['dataset']['sessions']),
            n_classes=self.config['dataset']['n_classes'],
            rnn_dropout=self.config['model']['rnn_dropout'],
            input_dropout=self.config['model']['input_network']['input_layer_dropout'],
            n_layers=self.config['model']['n_layers'],
            patch_size=self.config['model']['patch_size'],
            patch_stride=self.config['model']['patch_stride'],
        )
        
        # Compile model for faster training
        self.logger.info("Compiling model with torch.compile()...")
        self.model = torch.compile(self.model)
        
        # Log model info
        total_params = sum(p.numel() for p in self.model.parameters())
        self.logger.info(f"Model: {self.model}")
        self.logger.info(f"Total parameters: {total_params:,}")
        
        # Count day-specific parameters
        day_params = sum(p.numel() for name, p in self.model.named_parameters() if 'day' in name)
        pct_day = (day_params / total_params * 100) if total_params > 0 else 0
        self.logger.info(f"Day-specific parameters: {day_params:,} ({pct_day:.2f}%)")
        
        # Freeze trainable parameters if specified
        if not self.config['model']['rnn_trainable']:
            for name, param in self.model.named_parameters():
                if 'gru' in name:
                    param.requires_grad = False
        
        if not self.config['model']['input_network']['input_trainable']:
            for name, param in self.model.named_parameters():
                if 'day' in name:
                    param.requires_grad = False
        
        # Move to device
        self.model.to(self.device)
        
        # Setup CTC loss
        self.ctc_loss = torch.nn.CTCLoss(blank=0, reduction='none', zero_infinity=False)
        
        # Load from checkpoint if specified
        if self.config.get('init_from_checkpoint', False):
            self.load_checkpoint(self.config.get('init_checkpoint_path'))
    
    def _init_optimizer_and_scheduler(self):
        """Initialize optimizer with parameter groups and learning rate scheduler."""
        # Parameter groups for different learning rates
        bias_params = []
        day_params = []
        other_params = []
        
        for name, param in self.model.named_parameters():
            if 'bias' in name:
                bias_params.append(param)
            elif 'day' in name:
                day_params.append(param)
            else:
                other_params.append(param)
        
        param_groups = [
            {'params': bias_params, 'weight_decay': 0, 'name': 'bias'},
        ]
        
        if len(day_params) > 0:
            param_groups.append({
                'params': day_params,
                'lr': self.config['lr_max_day'],
                'weight_decay': self.config.get('weight_decay_day', 0),
                'name': 'day_layer'
            })
        
        param_groups.append({'params': other_params, 'name': 'other'})
        
        # Initialize optimizer
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.config['lr_max'],
            betas=(self.config['beta0'], self.config['beta1']),
            eps=self.config['epsilon'],
            weight_decay=self.config['weight_decay'],
            fused=True,
        )
        
        self.logger.info(f"Optimizer: {len(param_groups)} parameter groups")
        
        # Initialize learning rate scheduler
        if self.config['lr_scheduler_type'] == 'cosine':
            self.lr_scheduler = self._create_cosine_lr_scheduler()
        elif self.config['lr_scheduler_type'] == 'linear':
            self.lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=self.config['lr_min'] / self.config['lr_max'],
                total_iters=self.config['lr_decay_steps'],
            )
        else:
            raise ValueError(f"Unknown lr_scheduler_type: {self.config['lr_scheduler_type']}")
        
        self.logger.info(f"Learning rate scheduler: {self.config['lr_scheduler_type']}")
    
    def _create_cosine_lr_scheduler(self):
        """Create cosine annealing learning rate scheduler with warmup."""
        lr_max = self.config['lr_max']
        lr_min = self.config['lr_min']
        lr_decay_steps = self.config['lr_decay_steps']
        lr_warmup_steps = self.config['lr_warmup_steps']
        
        lr_max_day = self.config['lr_max_day']
        lr_min_day = self.config['lr_min_day']
        lr_decay_steps_day = self.config.get('lr_decay_steps_day', lr_decay_steps)
        lr_warmup_steps_day = self.config.get('lr_warmup_steps_day', lr_warmup_steps)
        
        def cosine_lr(current_step, lr_max_val, lr_min_val, decay_steps, warmup_steps):
            """Cosine annealing with warmup."""
            if current_step < warmup_steps:
                # Warmup phase
                return float(current_step) / float(max(1, warmup_steps))
            
            # Cosine decay phase
            progress = float(current_step - warmup_steps) / float(max(1, decay_steps - warmup_steps))
            progress = min(progress, 1.0)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            
            lr_range = (lr_max_val - lr_min_val) / lr_max_val
            return max(lr_min_val / lr_max_val, cosine_decay * lr_range + lr_min_val / lr_max_val)
        
        # Create lambda functions for each parameter group
        lr_lambdas = []
        for group in self.optimizer.param_groups:
            if group['name'] == 'day_layer':
                lr_lambdas.append(
                    lambda step: cosine_lr(step, lr_max_day, lr_min_day, lr_decay_steps_day, lr_warmup_steps_day)
                )
            else:
                lr_lambdas.append(
                    lambda step: cosine_lr(step, lr_max, lr_min, lr_decay_steps, lr_warmup_steps)
                )
        
        return LambdaLR(self.optimizer, lr_lambdas)
    
    def _init_dataloaders(self):
        """Initialize training and validation dataloaders."""
        self.logger.info("Initializing datasets...")
        
        # Build file paths
        train_file_paths = [
            os.path.join(
                self.config['dataset']['dataset_dir'],
                session,
                'data_train.hdf5'
            )
            for session in self.config['dataset']['sessions']
        ]
        
        val_file_paths = [
            os.path.join(
                self.config['dataset']['dataset_dir'],
                session,
                'data_val.hdf5'
            )
            for session in self.config['dataset']['sessions']
        ]
        
        # Split trials
        train_trials, _ = train_test_split_indicies(
            train_file_paths,
            test_percentage=0,
            seed=self.config['dataset']['seed'],
            bad_trials_dict=self.config['dataset'].get('bad_trials_dict'),
        )
        
        _, val_trials = train_test_split_indicies(
            val_file_paths,
            test_percentage=1,
            seed=self.config['dataset']['seed'],
            bad_trials_dict=self.config['dataset'].get('bad_trials_dict'),
        )
        
        # Save train/val split info
        with open(os.path.join(self.config['output_dir'], 'train_val_trials.json'), 'w') as f:
            json.dump({'train': train_trials, 'val': val_trials}, f)
        
        # Get feature subset if specified
        feature_subset = self.config['dataset'].get('feature_subset')
        if feature_subset is not None:
            self.logger.info(f"Using feature subset: {feature_subset}")
        
        # Create datasets
        train_dataset = BrainToTextDataset(
            trial_indicies=train_trials,
            split='train',
            batch_size=self.config['dataset']['batch_size'],
            days_per_batch=self.config['dataset']['days_per_batch'],
            n_batches=self.config['num_training_batches'],
            random_seed=self.config['dataset']['seed'],
            must_include_days=None,
            feature_subset=feature_subset,
        )
        
        val_dataset = BrainToTextDataset(
            trial_indicies=val_trials,
            split='test',
            batch_size=self.config['dataset']['batch_size'],
            days_per_batch=None,
            n_batches=None,
            random_seed=self.config['dataset']['seed'],
            must_include_days=None,
            feature_subset=feature_subset,
        )
        
        # Create dataloaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=None,  # Dataset returns full batches
            shuffle=self.config['dataset'].get('loader_shuffle', False),
            num_workers=self.config['dataset'].get('num_dataloader_workers', 4),
            pin_memory=True,
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=None,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )
        
        self.logger.info(f"Train dataset: {len(train_dataset)} batches")
        self.logger.info(f"Val dataset: {len(val_dataset)} batches")
    
    def train(self):
        """
        Main training loop.
        
        Returns:
            dict: Training statistics (losses, PERs, metrics)
        """
        self.logger.info("Starting training...")
        self.model.train()
        
        train_losses = []
        val_losses = []
        val_pers = []
        val_results = []
        
        val_steps_since_improvement = 0
        save_best = self.config.get('save_best_checkpoint', True)
        early_stopping = self.config.get('early_stopping', False)
        early_stopping_patience = self.config.get('early_stopping_val_steps', 20)
        
        train_start = time.time()
        
        for batch_idx, batch in enumerate(self.train_loader):
            self.model.train()
            self.optimizer.zero_grad()
            
            batch_start = time.time()
            
            # Move data to device
            features = batch['input_features'].to(self.device)
            labels = batch['seq_class_ids'].to(self.device)
            n_time_steps = batch['n_time_steps'].to(self.device)
            phone_seq_lens = batch['phone_seq_lens'].to(self.device)
            day_indicies = batch['day_indicies'].to(self.device)
            
            # Apply augmentations and compute loss
            with torch.autocast(device_type='cuda', enabled=self.config.get('use_amp', False)):
                features_aug, n_time_steps_aug = apply_augmentations(
                    features, n_time_steps, self.device,
                    white_noise_std=self.config['dataset']['data_transforms'].get('white_noise_std', 1.0),
                    constant_offset_std=self.config['dataset']['data_transforms'].get('constant_offset_std', 0.2),
                    random_walk_std=self.config['dataset']['data_transforms'].get('random_walk_std', 0.0),
                    static_gain_std=self.config['dataset']['data_transforms'].get('static_gain_std', 0.0),
                    random_cut=self.config['dataset']['data_transforms'].get('random_cut', 3),
                    smooth_data=self.config['dataset']['data_transforms'].get('smooth_data', True),
                    smooth_kernel_std=self.config['dataset']['data_transforms'].get('smooth_kernel_std', 2),
                    smooth_kernel_size=self.config['dataset']['data_transforms'].get('smooth_kernel_size', 100),
                    mode='train'
                )
                
                # Adjust input lengths for patching
                if self.config['model']['patch_size'] > 0:
                    adjusted_lens = (
                        (n_time_steps_aug - self.config['model']['patch_size'])
                        / self.config['model']['patch_stride'] + 1
                    ).to(torch.int32)
                else:
                    adjusted_lens = n_time_steps_aug.to(torch.int32)
                
                # Forward pass
                logits = self.model(features_aug, day_indicies)
                
                # CTC loss
                loss = self.ctc_loss(
                    logits.log_softmax(2).permute(1, 0, 2),  # [time, batch, classes]
                    labels,
                    adjusted_lens,
                    phone_seq_lens,
                )
                loss = loss.mean()
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            grad_norm = 0.0
            if self.config.get('grad_norm_clip_value', 0) > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.config['grad_norm_clip_value'],
                    error_if_nonfinite=True,
                )
            
            # Optimization step
            self.optimizer.step()
            self.lr_scheduler.step()
            
            train_losses.append(loss.detach().item())
            batch_duration = time.time() - batch_start
            
            # Log training progress
            if batch_idx % self.config.get('batches_per_train_log', 200) == 0:
                self.logger.info(
                    f"Batch {batch_idx:6d}: loss={loss.item():.4f} | "
                    f"grad_norm={grad_norm:.4f} | time={batch_duration:.3f}s"
                )
            
            # Run validation
            val_interval = self.config.get('batches_per_val_step', 2000)
            is_last_batch = batch_idx == (self.config['num_training_batches'] - 1)
            
            if batch_idx % val_interval == 0 or is_last_batch:
                self.logger.info(f"Running validation at batch {batch_idx}...")
                
                val_start = time.time()
                val_metrics = self.validate()
                val_duration = time.time() - val_start
                
                val_per = val_metrics['avg_per']
                val_loss = val_metrics['avg_loss']
                
                self.logger.info(
                    f"  Validation - PER={val_per:.4f} | Loss={val_loss:.4f} | time={val_duration:.3f}s"
                )
                
                # Log per-day metrics if enabled
                if self.config.get('log_individual_day_val_PER', True):
                    for day_idx, day_metrics in val_metrics['day_pers'].items():
                        if day_metrics['total_seq_length'] > 0:
                            day_per = day_metrics['total_edit_distance'] / day_metrics['total_seq_length']
                            session_name = self.config['dataset']['sessions'][day_idx]
                            self.logger.info(f"    {session_name}: PER={day_per:.4f}")
                
                val_pers.append(val_per)
                val_losses.append(val_loss)
                val_results.append(val_metrics)
                
                # Check for improvement
                is_new_best = False
                if val_per < self.best_val_per:
                    self.logger.info(f"  New best PER: {self.best_val_per:.4f} → {val_per:.4f}")
                    self.best_val_per = val_per
                    self.best_val_loss = val_loss
                    is_new_best = True
                elif val_per == self.best_val_per and val_loss < self.best_val_loss:
                    self.logger.info(f"  New best loss: {self.best_val_loss:.4f} → {val_loss:.4f}")
                    self.best_val_loss = val_loss
                    is_new_best = True
                
                if is_new_best:
                    if save_best:
                        self.save_checkpoint(
                            os.path.join(self.config['checkpoint_dir'], 'best_checkpoint'),
                            val_per,
                            val_loss
                        )
                    
                    if self.config.get('save_val_metrics', True):
                        with open(os.path.join(self.config['checkpoint_dir'], 'val_metrics.pkl'), 'wb') as f:
                            pickle.dump(val_metrics, f)
                    
                    val_steps_since_improvement = 0
                else:
                    val_steps_since_improvement += 1
                
                # Save all validation checkpoints if enabled
                if self.config.get('save_all_val_steps', False):
                    self.save_checkpoint(
                        os.path.join(self.config['checkpoint_dir'], f'checkpoint_batch_{batch_idx}'),
                        val_per,
                        val_loss
                    )
                
                # Early stopping
                if early_stopping and val_steps_since_improvement >= early_stopping_patience:
                    self.logger.info(
                        f"Early stopping: no improvement for {early_stopping_patience} validation steps"
                    )
                    break
        
        # Training complete
        train_duration = time.time() - train_start
        self.logger.info(f"\nTraining complete!")
        self.logger.info(f"Best validation PER: {self.best_val_per:.4f}")
        self.logger.info(f"Total training time: {train_duration / 60:.2f} minutes")
        
        # Save final model
        if self.config.get('save_final_model', False) and len(val_pers) > 0:
            self.save_checkpoint(
                os.path.join(self.config['checkpoint_dir'], f'final_checkpoint_batch_{batch_idx}'),
                val_pers[-1],
                val_losses[-1]
            )
        
        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_pers': val_pers,
            'val_metrics': val_results,
        }
    
    def validate(self):
        """
        Run validation on the validation dataset.
        
        Returns:
            dict: Validation metrics including PER and per-day results
        """
        self.model.eval()
        
        total_edit_distance = 0
        total_seq_length = 0
        
        day_pers = {
            d: {'total_edit_distance': 0, 'total_seq_length': 0}
            for d in range(len(self.config['dataset']['sessions']))
            if self.config['dataset'].get('dataset_probability_val', [1] * len(self.config['dataset']['sessions']))[d] == 1
        }
        
        all_losses = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                features = batch['input_features'].to(self.device)
                labels = batch['seq_class_ids'].to(self.device)
                n_time_steps = batch['n_time_steps'].to(self.device)
                phone_seq_lens = batch['phone_seq_lens'].to(self.device)
                day_indicies = batch['day_indicies'].to(self.device)
                
                # Skip validation on excluded days
                day = day_indicies[0].item()
                if day not in day_pers:
                    continue
                
                with torch.autocast(device_type='cuda', enabled=self.config.get('use_amp', False)):
                    # Apply augmentations (validation mode)
                    features_aug, n_time_steps_aug = apply_augmentations(
                        features, n_time_steps, self.device,
                        white_noise_std=0.0,  # No noise in validation
                        constant_offset_std=0.0,
                        random_walk_std=0.0,
                        static_gain_std=0.0,
                        random_cut=0,
                        smooth_data=self.config['dataset']['data_transforms'].get('smooth_data', True),
                        smooth_kernel_std=self.config['dataset']['data_transforms'].get('smooth_kernel_std', 2),
                        smooth_kernel_size=self.config['dataset']['data_transforms'].get('smooth_kernel_size', 100),
                        mode='val'
                    )
                    
                    # Adjust lengths for patching
                    if self.config['model']['patch_size'] > 0:
                        adjusted_lens = (
                            (n_time_steps_aug - self.config['model']['patch_size'])
                            / self.config['model']['patch_stride'] + 1
                        ).to(torch.int32)
                    else:
                        adjusted_lens = n_time_steps_aug.to(torch.int32)
                    
                    # Forward pass
                    logits = self.model(features_aug, day_indicies)
                    
                    # CTC loss
                    loss = self.ctc_loss(
                        logits.log_softmax(2).permute(1, 0, 2),
                        labels,
                        adjusted_lens,
                        phone_seq_lens,
                    )
                    loss = loss.mean()
                
                all_losses.append(loss.item())
                
                # Decode phonemes and compute PER
                batch_edit_distance = 0
                for trial_idx in range(logits.shape[0]):
                    # Argmax and remove consecutive duplicates (CTC decoding)
                    decoded = torch.argmax(
                        logits[trial_idx, :adjusted_lens[trial_idx], :],
                        dim=-1
                    )
                    decoded = torch.unique_consecutive(decoded, dim=0)
                    decoded = decoded[decoded != 0].cpu().numpy()  # Remove BLANK (0)
                    
                    # Ground truth
                    true_phonemes = labels[trial_idx, :phone_seq_lens[trial_idx]].cpu().numpy()
                    
                    # Edit distance
                    batch_edit_distance += F.edit_distance(decoded, true_phonemes)
                
                total_edit_distance += batch_edit_distance
                total_seq_length += phone_seq_lens.sum().item()
                day_pers[day]['total_edit_distance'] += batch_edit_distance
                day_pers[day]['total_seq_length'] += phone_seq_lens.sum().item()
        
        # Calculate average metrics
        avg_per = total_edit_distance / max(1, total_seq_length)
        avg_loss = np.mean(all_losses) if all_losses else 0.0
        
        return {
            'avg_per': avg_per,
            'avg_loss': avg_loss,
            'day_pers': day_pers,
        }
    
    def save_checkpoint(self, checkpoint_path, val_per, val_loss):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.lr_scheduler.state_dict(),
            'val_per': val_per,
            'val_loss': val_loss,
        }
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Saved checkpoint: {checkpoint_path}")
        
        # Save config alongside checkpoint
        config_path = os.path.join(self.config['checkpoint_dir'], 'config.yaml')
        OmegaConf.save(config=self.config, f=config_path)
    
    def load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_per = checkpoint['val_per']
        self.best_val_loss = checkpoint.get('val_loss', float('inf'))
        
        # Move optimizer states to device
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(self.device)
        
        self.logger.info(f"Loaded checkpoint: {checkpoint_path}")
