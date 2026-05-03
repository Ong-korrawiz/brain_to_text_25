"""
Entry point for brain-to-text training pipeline.
Loads configuration and runs the training loop.
"""

import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

from src.training.trainer import BrainToTextTrainer


def main(config_path='src/configs/baseline.yaml'):
    """
    Load configuration and start training.
    
    Args:
        config_path (str): Path to OmegaConf YAML config file (relative to workspace root)
    """
    # Get workspace root
    workspace_root = Path(__file__).parent
    
    # Resolve config path
    config_file = workspace_root / config_path
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    # Load configuration
    print(f"Loading config from: {config_file}")
    config = OmegaConf.load(config_file)
    
    # Make paths absolute (relative to workspace root)
    if not Path(config['output_dir']).is_absolute():
        config['output_dir'] = str(workspace_root / config['output_dir'])
    if not Path(config['checkpoint_dir']).is_absolute():
        config['checkpoint_dir'] = str(workspace_root / config['checkpoint_dir'])
    if not Path(config['dataset']['dataset_dir']).is_absolute():
        config['dataset']['dataset_dir'] = str(workspace_root / config['dataset']['dataset_dir'])
    
    # Print config
    print("\n" + "="*80)
    print("TRAINING CONFIGURATION")
    print("="*80)
    print(OmegaConf.to_yaml(config))
    print("="*80 + "\n")
    
    # Create and run trainer
    trainer = BrainToTextTrainer(config)
    train_stats = trainer.train()
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"Best validation PER: {trainer.best_val_per:.4f}")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")
    print("="*80 + "\n")
    
    return train_stats


if __name__ == '__main__':
    # Allow custom config path via command line
    config_path = sys.argv[1] if len(sys.argv) > 1 else 'src/configs/baseline.yaml'
    main(config_path)
