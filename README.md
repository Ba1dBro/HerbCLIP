## Environment

```bash
pip install -r requirements.txt
```

## Project Structure

```
├── nets/                  # Model implementation
│   ├── clip.py            # HerbCLIP model (main)
│   ├── vit.py             # Vision Transformer (ViT-B/32)
│   ├── star.py            # Local Semantic Perception Module (StarNet + TextureBlock)
│   ├── bert.py            # Text Transformer
│   └── simple_tokenizer.py
├── utils/                 # Utility functions
│   ├── dataloader.py      # Dataset and data loading
│   ├── callbacks.py       # Training callbacks and evaluation
│   ├── metrics.py         # Image-text matching metrics
│   ├── utils.py           # Config, preprocessing, LR scheduler
│   ├── utils_fit.py       # Training loop
│   └── utils_aug.py       # Data augmentation
├── model_data/            # Pretrained weights and tokenizer
│   ├── ViT-B-32-OpenAI.pth
│   └── bpe_simple_vocab_16e6.txt.gz
├── data/                  # Dataset
│   ├── train.json
│   └── val.json
├── logs/                  # Training outputs (weights, logs)
├── train.py               # Training script
├── eval.py                # Image-text retrieval evaluation
├── test.py                # Classification evaluation
└── clip.py                # Inference wrapper
```

## Dataset

The HerbMicr12 dataset is available at https://github.com/Ba1dBro/HerbMicr12

Download and extract to `data/` directory.

### Data Format

Images should be organized in class subdirectories. The JSON annotation file format:

```json
[
  {
    "image": "data/train/baiziren/baiziren001.jpg",
    "caption": [
      "This is a photo of Baiziren.",
      "The epidermal cells of Baiziren are light yellow..."
    ]
  }
]
```

Each image can have multiple captions. The class label is inferred from the parent directory name.

### Supported Categories

`baiziren`, `banxiaqu`, `chuanxiong`, `cuwuweizi`, `danggui`, `dangshen`, `fuling`, `rougui`, `suanzaoren`, `zhigancao`, `zhihuangqi`, `zhusha`

## Pretrained Weights

Download the ViT-B-32-OpenAI pretrained weights and place them in `model_data/`:

- OpenAI CLIP ViT-B-32: Refer to https://github.com/openai/CLIP

## Training

```bash
# Edit paths in train.py if needed, then run:
python train.py
```

Key hyperparameters (configurable in `train.py`):
- `batch_size`: 32
- `Init_lr`: 1e-6
- `Epoch`: 200
- `optimizer_type`: adam
- `lr_decay_type`: cos

Training outputs are saved to `logs/` including:
- `best_epoch_weights.pth` — best validation loss
- `last_epoch_weights.pth` — latest epoch
- `epXXX-lossX.XXX-val_lossX.XXX.pth` — periodic checkpoints
- `epoch_loss.txt` / `epoch_val_loss.txt` — loss records
- `epoch_loss.png` / `epoch_recall.png` — training curves

## Evaluation

### Image-Text Retrieval

```bash
# Edit model_path in clip.py, then:
python eval.py
```

Reports R@1, R@5, R@10 for both image-to-text and text-to-image retrieval.

### Classification

```bash
# Edit test_folder and weights_path in test.py, then:
python test.py
```

Reports per-class accuracy and overall accuracy.

## License

See [LICENSE](LICENSE) file.

## Citation

If you use this code or dataset in your research, please cite our paper.