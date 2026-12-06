# EuroSAT RGB · Deep Learning Group Project

[EuroSAT.ipynb](EuroSAT.ipynb) contains the entire V1. It installs its Python packages, downloads and prepares EuroSAT RGB with TensorFlow Datasets, analyzes the images, trains a CNN and evaluates it on held-out data. The notebook includes explanations and oral exam prompts in English.

## Project objectives

- Inspect examples from all ten land-use and land-cover classes and measure their class distribution and image dimensions.
- Reuse the original stratified 70/15/15 split with seed 42. The notebook generates the split manifest and checks it against the original V1 checksum.
- Train a three-block TensorFlow/Keras baseline and explain its architecture, loss and evaluation metrics.
- Keep transfer learning, additional experiments and model comparison as TODOs for future versions.

## Run in Google Colab

1. Download `EuroSAT.ipynb` and upload it with **File → Upload notebook**.
2. Select **Runtime → Change runtime type → T4 GPU** if available. A CPU runtime also works.
3. Use **Runtime → Run all**. The first cell installs packages, and TensorFlow Datasets downloads and prepares the data automatically. The notebook prints which device TensorFlow detected.
4. Download the `results/` folder from the Files panel before disconnecting. For one ZIP, add a final code cell and run:

   ```python
   from shutil import make_archive
   from google.colab import files

   files.download(make_archive("/content/eurosat-results", "zip", str(RESULTS_DIR)))
   ```

The notebook needs internet access to install missing packages and fetch the dataset on first run. A Git checkout and GitHub credentials are unnecessary for execution.

## Run in local Jupyter

Open `EuroSAT.ipynb` with a Python 3.11 or 3.12 kernel and select **Run All**. JupyterLab or another Jupyter frontend is needed to open the notebook. The notebook installs the project's runtime dependencies into the selected kernel. Use a fresh virtual environment if your existing environment has conflicting packages. On native Windows, use a short virtual environment path if pip reports a path-length error. Recent TensorFlow releases use the CPU on native Windows. [TensorFlow installation guide](https://www.tensorflow.org/install/pip)

## Reproducibility and results

The split contains 18,900 training, 4,050 validation and 4,050 test images. The notebook checks disjoint membership and exact image duplicates across partitions. Validation loss selects the best epoch, and the test evaluation runs after those weights are restored. Nearby tiles and near-duplicates can still span partitions because this TFDS configuration has no geographic grouping field. The results describe performance on held-out tiles under this protocol.

The notebook writes these files beneath its working directory:

| Location | Contents |
|---|---|
| `.tfds/` | Downloaded and prepared EuroSAT RGB cache |
| `results/dataset_analysis/` | Split manifest, class counts, distribution plot and examples from all ten classes |
| `results/baseline_cnn/<run_id>/` | Training history, learning curves, test metrics, confusion matrix, classification report and best weights |

TensorFlow and Keras use seed 42 and deterministic operations. Split membership is fixed, while numeric training results can vary across hardware and library versions.

The standalone notebook ran end to end on CPU in a fresh directory. It downloaded the dataset, regenerated the exact V1 manifest and reproduced **84.57% test accuracy** and **0.8383 macro F1**. Early stopping restored epoch 7 after 11 epochs. The Colab GPU workflow remains untested.

## Suggested grading criteria

| Criterion | Weight |
|---|---:|
| Dataset analysis, reproducible partitioning and leakage controls | 25% |
| Baseline CNN architecture and training | 25% |
| Evaluation and interpretation | 25% |
| Notebook reproducibility and clarity | 15% |
| Individual oral defense | 10% |

Use the course rubric if one is supplied.

## Dataset citation

Helber, P., Bischke, B., Dengel, A. and Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. [Paper](https://doi.org/10.1109/JSTARS.2019.2918242) · [TFDS dataset catalog](https://www.tensorflow.org/datasets/catalog/eurosat)
