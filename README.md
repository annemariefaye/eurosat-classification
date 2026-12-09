# EuroSAT RGB

Classify 64 × 64 Sentinel-2 RGB tiles into ten land-use and land-cover classes. [EuroSAT.ipynb](EuroSAT.ipynb) contains the data preparation, training, evaluation, and live demo.

## Run

1. Open the notebook in [Google Colab](https://colab.research.google.com/github/annemariefaye/eurosat-classification/blob/main/EuroSAT.ipynb) and select a GPU runtime. For local Jupyter, use a Python 3.11 or 3.12 kernel.
2. Run the notebook from the top. It installs its packages and loads EuroSAT RGB through TensorFlow Datasets. The first run downloads the dataset and the pretrained weights.
3. In the final cell, click **Next test tile** to compare the baseline CNN, DenseNet121, and ConvNeXt V2 Tiny on one held-out image. The demo uses the models loaded in the current kernel.

## Models and evaluation

- **Baseline CNN** uses three convolution and pooling blocks in TensorFlow/Keras.
- **DenseNet121** starts from ImageNet weights and fine-tunes the last dense block.
- **ConvNeXt V2 Tiny** uses Hugging Face Transformers and PyTorch to train a classifier on features from a frozen backbone.
- **CNN experiments** compare augmentation, regularization, global average pooling, residual blocks, and an optimizer switch.

All models use the same stratified 70/15/15 split with seed 42. Validation loss selects checkpoints and test accuracy and macro F1 summarize held-out performance. The split is tile-based and can place nearby images in different partitions.

## Artifacts

| Path | Contents |
|---|---|
| `.tfds/` | Dataset cache |
| `results/dataset_analysis/` | Split manifest and dataset plots |
| `results/baseline_cnn/` | Baseline run files |
| `results/transfer_densenet121/` | DenseNet121 run files |
| `results/experiments/` | CNN experiment run files |
| `results/transfer_convnextv2/` | ConvNeXt checkpoint, image processor, metrics, and logs |
| `results/comparison/` | Validation and test comparison tables |

Download `results/` before closing a temporary Colab runtime if you want to keep those artifacts.

## Suggested grading criteria

| Criterion | Weight |
|---|---:|
| Dataset analysis, reproducible partitioning, and leakage controls | 25% |
| CNN architecture and training | 25% |
| Evaluation and interpretation | 25% |
| Notebook reproducibility and clarity | 15% |
| Individual oral defense | 10% |

Use the course rubric if one is supplied.

## Dataset citation

Helber, P., Bischke, B., Dengel, A. and Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. [Paper](https://doi.org/10.1109/JSTARS.2019.2918242) · [TFDS dataset catalog](https://www.tensorflow.org/datasets/catalog/eurosat)
