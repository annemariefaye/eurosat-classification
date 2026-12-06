# EuroSAT RGB · Deep Learning Group Project

This V1 establishes a reproducible baseline for classifying Sentinel-2 image tiles into ten land-use and land-cover classes. It uses Python, TensorFlow/Keras, Jupyter and the RGB configuration of TensorFlow Datasets. The project is sized for a free Google Colab GPU and can also run on CPU.

## Objectives

- Inspect the dimensions, class balance and visual patterns of 27,000 RGB images.
- Use one stratified 70/15/15 split throughout the project and document how it was produced.
- Train and evaluate a three-block CNN with validation-based early stopping.
- Explain the model, loss, evaluation metrics and split limitations during the individual oral exam.

## Suggested grading criteria

These are proposed weights for self-assessment. Use the instructor's rubric if one is supplied.

| Criterion | Weight | Evidence |
|---|---:|---|
| Dataset understanding and leakage controls | 25% | Ten classes visualized, dimensions and counts verified, fixed split manifest |
| Baseline architecture and training | 25% | Correct convolutions, normalization, loss and best-weight restoration |
| Evaluation and interpretation | 25% | Accuracy and loss curves, confusion matrix, per-class metrics and limitations |
| Reproducibility and code clarity | 15% | Top-to-bottom execution, saved run configuration and artifacts |
| Individual oral defense | 10% | Each team member can explain preprocessing, model choices and a test error |

## Repository structure

```text
EuroSAT-V1/
├── README.md
├── requirements.txt
├── .gitignore
├── eurosat_data.py
├── notebooks/
│   ├── 01_dataset_analysis.ipynb
│   ├── 02_baseline_cnn.ipynb
│   ├── 03_transfer_learning.ipynb
│   ├── 04_additional_experiments.ipynb
│   └── 05_model_comparison.ipynb
├── splits/
│   └── eurosat_rgb_v2_seed42.csv
└── results/
    ├── .gitkeep
    ├── dataset_analysis/
    └── baseline_cnn/<run_id>/
```

Notebooks 01 and 02 are the implemented V1. Notebooks 03–05 contain plans for the next version. The TFDS cache is created on first use and needs approximately 300 MB of disk space. The helper keeps decoded images as uint8, so the complete raw image array is about 316 MiB.

## Run locally with Jupyter

Use Python 3.11 or 3.12. From the extracted `EuroSAT-V1` folder, create and activate a virtual environment.

```text
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in macOS/Linux.

```text
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open `01_dataset_analysis.ipynb` and run all cells. Then open `02_baseline_cnn.ipynb` and run all cells. Each notebook works in a fresh kernel. The first run downloads and prepares EuroSAT RGB. Both use the same local `.tfds/` cache unless the `EUROSAT_TFDS_DIR` environment variable specifies another path.

On Windows, keep the project and virtual environment near the root of a drive if pip reports a path-length error. Recent TensorFlow releases use CPU on native Windows. [TensorFlow installation guide](https://www.tensorflow.org/install/pip)

## Run in Google Colab

1. In Colab, use **File → Upload notebook** to open `01_dataset_analysis.ipynb` from the extracted project. The CPU runtime is sufficient for analysis.
2. Upload the supplied `EuroSAT-V1.zip` to `/content` using the Colab Files pane. In a temporary cell above the project cells, run the following. Colab already supplies a GPU-enabled TensorFlow build and the core scientific packages.

   ```python
   import shutil
   shutil.unpack_archive("/content/EuroSAT-V1.zip", "/content")
   %pip install tensorflow-datasets==4.9.9 "importlib-resources>=6,<8" "protobuf>=4.25.3,<7"
   ```

3. Run all project cells in notebook 01. Then open `02_baseline_cnn.ipynb` from the extracted project on your computer. Use **Runtime → Change runtime type → T4 GPU** if available, then repeat step 2 in that runtime before running all project cells. The baseline prints TensorFlow's detected device. [Colab GPU availability](https://colab.research.google.com/notebooks/pro.ipynb)
4. Download the run directory before disconnecting. For example, run the following in a final Colab cell.

   ```python
   from shutil import make_archive
   from google.colab import files

   archive = make_archive("/content/eurosat-baseline-results", "zip", str(run_dir))
   files.download(archive)
   ```

If working from a Git clone, clone the full repository to `/content/EuroSAT-V1` in each Colab runtime instead of uploading the ZIP. Keep the Colab-provided TensorFlow build so its GPU libraries stay aligned with the runtime.

## Split and leakage controls

TFDS publishes the whole RGB corpus as a source split named `train`. This project partitions it into 18,900 training, 4,050 validation and 4,050 test examples. The helper ranks stable filenames by a seed-42 hash within each class, so the split is independent of traversal order. The shared CSV records every filename, class and assignment. Each notebook verifies the manifest and prints its checksum.

The loader checks split coverage, unique filenames and byte-identical decoded images across partitions. Example images shown during inspection come from training. The CNN's fixed division by 255 fits no statistics. Only the training partition supplies gradient updates. Validation loss selects the stopping epoch and weights. Test data is evaluated after training. Keep future architecture and hyperparameter decisions tied to validation and record the same manifest checksum with each run.

The TFDS RGB records expose image, class and filename. Spatial neighbors and near-duplicates can still cross partitions because coordinates and scene groupings are unavailable in these records. Interpret the scores as performance on held-out tiles under this protocol. A geographic generalization claim would require a region-level holdout. [EuroSAT TFDS schema](https://www.tensorflow.org/datasets/catalog/eurosat)

The loader uses the standard TFDS builder and the exact archive listed in the TFDS checksums. It fetches a SHA-256-verified copy from a pinned mirror so it can prepare the dataset when the original endpoint is unreachable. [TFDS checksum registry](https://github.com/tensorflow/datasets/blob/v4.9.9/tensorflow_datasets/url_checksums/eurosat.txt)

## Results

Both implemented notebooks ran end to end on CPU with Python 3.12 and TensorFlow 2.21. The baseline stopped after 11 epochs and restored epoch 7, which had the lowest validation loss (0.4185). On the 4,050 held-out tiles, it achieved **84.57% accuracy**, **0.8383 macro F1** and **0.4222 loss**. Reloading the saved weights reproduced the confusion matrix and the selected epoch's validation loss. The Colab GPU workflow is documented and remains untested.

Highway had the lowest recall at 61.87%. The model identified 232 of 375 Highway tiles correctly and assigned 54 to River, its most frequent Highway error. The learning curves show that training loss kept falling after epoch 7 while validation loss stayed above its minimum. [Run metrics](results/baseline_cnn/20261206T012544354277Z/metrics.json) · [Confusion matrix](results/baseline_cnn/20261206T012544354277Z/confusion_matrix.png) · [Learning curves](results/baseline_cnn/20261206T012544354277Z/learning_curves.png)

- `results/dataset_analysis/` contains the observed counts and plots.
- Each `results/baseline_cnn/<run_id>/` contains epoch history, accuracy and loss curves, a confusion matrix, a classification report, run metadata and restored best weights. `metrics.json` records the seed, split hash, library versions, device and metrics.
- `.gitignore` keeps generated results, weights and the dataset cache out of version control. The split CSV is intended to be tracked. Saved weights can be loaded after rebuilding the architecture in notebook 02.

TF and Keras RNGs are seeded and deterministic TensorFlow operations are enabled. Training metrics can still vary across devices and library versions. The split manifest is device-independent.

## Individual oral defense

- Explain why validation loss can rise even when validation accuracy stays flat.
- Sketch the feature-map sizes from input through pooling and explain why the dense layer holds most of the weights.
- Pick a class from the test report. Use its recall and the confusion matrix to describe one recurring error.
- Explain what a fixed, stratified split controls and what it leaves unresolved about geographic generalization.

## Dataset citation

Helber, P., Bischke, B., Dengel, A. and Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing. [Paper](https://doi.org/10.1109/JSTARS.2019.2918242)
