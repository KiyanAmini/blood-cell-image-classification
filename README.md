# Blood Cell Image Classification — AI CA5

A PyTorch project comparing a **Fully Connected Neural Network (MLP)** and a **Convolutional Neural Network (CNN)** for five-class blood-cell image classification. The project uses the *Blood Cell Images for Cancer Detection* dataset and explores not only classification performance, but also model errors, learned feature maps, spatial robustness, and occlusion-based sensitivity maps.

> **Main notebook:** `AI-CA5-810103363.ipynb`

## Project Overview

The assignment investigates how two neural-network architectures learn visual patterns from blood-cell images:

- **MLP:** receives each image as a flattened vector of pixel values.
- **CNN:** processes the image while preserving its spatial structure, using convolution and pooling layers to learn visual features.

Both models are trained and evaluated under a shared data split and training setup to make their results comparable.

## Dataset

The notebook expects the **Blood Cell Images for Cancer Detection** dataset, containing 5,000 RGB images across five classes:

| Class | Number of images |
|---|---:|
| `basophil` | 1,000 |
| `erythroblast` | 1,000 |
| `monocyte` | 1,000 |
| `myeloblast` | 1,000 |
| `seg_neutrophil` | 1,000 |
| **Total** | **5,000** |

The images are resized to **64 × 64** pixels and normalized using a mean and standard deviation of `0.5` for each RGB channel. The dataset is split into:

- **Training:** 4,000 images (80%)
- **Testing:** 1,000 images (20%)

The split is generated with a fixed seed so that the same indices are used for both models.

### Expected dataset layout

The notebook loads the data with `torchvision.datasets.ImageFolder`. Arrange the dataset so that each class has its own subdirectory:

```text
archive/
├── basophil/
├── erythroblast/
├── monocyte/
├── myeloblast/
└── seg_neutrophil/
```

Each directory should contain the corresponding class images.

## Models

### 1. Fully Connected Neural Network (MLP)

The `BloodCellMLP` model flattens each `3 × 64 × 64` image into a vector of 12,288 input features. Its architecture is:

```text
Input (12,288)
    ↓
Linear (12,288 → 256) + ReLU + Dropout(0.3)
    ↓
Linear (256 → 128) + ReLU + Dropout(0.3)
    ↓
Linear (128 → 64) + ReLU + Dropout(0.3)
    ↓
Linear (64 → 5)
    ↓
Class logits
```

**Trainable parameters:** 3,187,461

### 2. Convolutional Neural Network (CNN)

The `BloodCellCNN` model uses three convolutional blocks. Each block contains a 3 × 3 convolution, ReLU activation, and 2 × 2 max pooling. The resulting feature representation is passed to a fully connected classifier.

```text
Input (3 × 64 × 64)
    ↓
Conv Block 1: 3 → 32 channels + ReLU + MaxPool
    ↓
Conv Block 2: 32 → 64 channels + ReLU + MaxPool
    ↓
Conv Block 3: 64 → 128 channels + ReLU + MaxPool
    ↓
Flatten (128 × 8 × 8)
    ↓
Linear (8,192 → 256) + ReLU + Dropout(0.3)
    ↓
Linear (256 → 5)
    ↓
Class logits
```

**Trainable parameters:** 2,191,941

Both models satisfy the assignment's 3.5-million-parameter limit.

## Training Configuration

The two models use the same main training configuration:

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Input size | 64 × 64 RGB |
| Batch size | 64 |
| Epochs | 80 |
| Loss function | Cross-Entropy Loss |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Dropout probability | 0.3 |
| Random seed | 42 |
| Train/test split | 80% / 20% |

The notebook automatically selects CUDA when a compatible GPU is available; otherwise, it runs on the CPU. Python, NumPy, and PyTorch random seeds are fixed, and cuDNN deterministic settings are enabled to improve reproducibility.

## Experiments and Analysis

The notebook covers the following parts of the assignment:

1. **Data preparation**
   - Dataset inspection and class-wise sample visualization.
   - Resizing, tensor conversion, and normalization.
   - Reproducible train/test split and DataLoaders.

2. **Model training and evaluation**
   - Implementation and training of the MLP and CNN.
   - Train and test loss curves across epochs.
   - Classification reports and confusion matrices.
   - Manual and programmatic parameter counting.

3. **Error analysis and Softmax**
   - Five misclassified test examples are inspected for each model.
   - Original images, true labels, predicted labels, and class-probability distributions are displayed.
   - The notebook discusses visually similar cell types and confident incorrect predictions.

4. **CNN feature-map visualization**
   - A correctly classified test image is passed through the first convolutional block.
   - All 32 feature maps produced by that block are visualized.

5. **Spatial invariance**
   - One test image per class, correctly classified by both models, is selected.
   - Each image is rotated by 25 degrees and translated by `(8, 8)` pixels.
   - The models' Softmax distributions before and after the transformation are compared.

6. **Occlusion sensitivity**
   - An 8 × 8 patch is moved across each selected image with a stride of 8 pixels.
   - Each patch is replaced with the image's mean pixel value.
   - The drop in the true-class Softmax probability is used to create an occlusion heatmap for each model.

## Results

The following are the test-set accuracies recorded in the notebook's evaluation outputs:

| Model | Test accuracy | Trainable parameters |
|---|---:|---:|
| MLP | **89%** | 3,187,461 |
| CNN | **98%** | 2,191,941 |

The CNN achieves higher test accuracy while using fewer trainable parameters than the MLP. The notebook also reports per-class precision, recall, and F1-score, and visualizes the confusion matrix for each model.

The spatial-transformation experiment indicates that the CNN generally retains its predictions more effectively than the MLP under the tested rotation and translation. The notebook includes visual comparisons and occlusion heatmaps to help interpret these differences.

*Results are from the notebook's saved outputs; rerunning training may produce slightly different values depending on the software and hardware environment.*

## Requirements

The notebook uses the following Python libraries:

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- tqdm

A CUDA-capable GPU is recommended to reduce training time, especially for the 80-epoch experiments. The notebook falls back to CPU when CUDA is unavailable.

## How to Run

1. Clone or download this repository.
2. Download and extract the Blood Cell Images for Cancer Detection dataset.
3. Place the dataset in the expected class-folder structure shown above.
4. Open `AI-CA5-810103363.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
5. In the dataset configuration cell, update `DATA_DIR` to the location of your extracted dataset:

   ```python
   DATA_DIR = "/path/to/archive"
   ```

6. Run the notebook cells in order.

The notebook includes an introductory PyTorch tutorial and warm-up material before the main blood-cell classification project. The main project begins at the **Main Project** heading.

## Notes

- The notebook currently uses a local absolute dataset path. Update `DATA_DIR` when running it on another machine or in Colab.
- The trained model weights are not required to run the notebook from the beginning; the training cells train the models in the current session.
- The notebook's visualizations are generated during execution and displayed inline.
- This is an educational image-classification project, not a clinically validated diagnostic system.
