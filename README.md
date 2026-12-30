# Breast Cancer Histopathology Image Classification Using CNN (CancerNet)

This project explores binary classification of breast histopathology image patches using a custom Convolutional Neural Network (CNN) named **CancerNet**. It uses the IDC_regular dataset classes **IDC Negative** and **IDC Positive**, with TensorFlow and Keras for model development.

The repository includes the Jupyter Notebook, project report, presentation, and an interactive Streamlit dashboard.

> **Medical-use disclaimer:** This is an academic research prototype, not a medical device. It must not be used for diagnosis, screening, treatment or other clinical decisions.

## Streamlit dashboard

The dashboard contains four sections:

- **Project overview:** dataset composition, balanced training subset and workflow.
- **CancerNet architecture:** network layers and training configuration.
- **Recorded results:** historical metrics, accuracy comparison, and confusion matrix.
- **Image explorer:** upload an image patch, view it, and inspect the 50 × 50 normalised input representation.

### Run the dashboard

~~~~bash
pip install -r requirements.txt
streamlit run app.py
~~~~

The dashboard does not require the full image dataset because it displays the recorded project results. It can preview uploaded patches, but it does not classify them.

## Dataset

The notebook uses the IDC_regular Breast Histopathology Images dataset from Kaggle. The complete dataset is not included in this repository because it contains hundreds of thousands of image patches.

The original notebook run detected:

| Dataset detail | Count |
|---|---:|
| Total image patches | 555,048 |
| IDC Negative | 397,476 |
| IDC Positive | 157,572 |
| Balanced training subset | 10,000 |
| Training images per class | 5,000 |
| Historical balanced test subset | 2,000 |

Download the dataset separately and set the IDC_DATASET_PATH environment variable to the folder containing its extracted files before running the notebook.

**Windows PowerShell:**

~~~~powershell
$env:IDC_DATASET_PATH = "D:\datasets\breast-histopathology-images"
~~~~

**Linux / macOS:**

~~~~bash
export IDC_DATASET_PATH="/data/breast-histopathology-images"
~~~~

Install the notebook dependencies separately from the lightweight Streamlit deployment, then open and run code.ipynb:

~~~~bash
pip install -r requirements-notebook.txt
~~~~

## Methodology and evaluation caution

The original run used a patch-wise random split. Histopathology datasets can contain many patches from the same patient. If patches from one patient appear in both training and test data, the evaluation may overstate performance on unseen patients.

The notebook has therefore been updated to use **StratifiedGroupKFold** with patient IDs inferred from the dataset folder structure for the training/test split and the training/validation split. The revised notebook outputs have been cleared to avoid presenting old scores as results from the new method.

The metric values currently shown in the dashboard are the **historical results from the earlier patch-wise run** and must not be interpreted as patient-independent performance. Re-run the revised notebook against the full source image collection to obtain updated metrics.

### Historical notebook results

The earlier balanced 2,000-patch test subset reported:

| Metric | Recorded score |
|---|---:|
| Accuracy | 65.95% |
| Precision | 85.37% |
| Recall | 38.50% |
| F1-score | 53.07% |

Recorded confusion matrix:

|  | Predicted IDC Negative | Predicted IDC Positive |
|---|---:|---:|
| Actual IDC Negative | 934 | 66 |
| Actual IDC Positive | 615 | 385 |

The low IDC Positive recall is a major limitation: 615 of 1,000 IDC Positive patches were classified as IDC Negative in that historical evaluation. The original run also showed signs of overfitting.

## Model architecture

CancerNet uses:

1. Input image: 50 × 50 × 3 RGB.
2. Three convolution blocks with 32, 64 and 128 filters.
3. Batch normalisation and max pooling.
4. Dropout (0.25).
5. Flatten.
6. Dense layer with 128 ReLU units.
7. Dropout (0.50).
8. Sigmoid output layer for binary classification.

Training configuration: Adam optimiser, binary cross-entropy loss, batch size 32 and 10 epochs.

## Repository files

| File | Purpose |
|---|---|
| app.py | Streamlit dashboard and image preview |
| requirements.txt | Dashboard dependencies |
| code.ipynb | Data preparation, patient-grouped splitting, CancerNet training and evaluation |
| Project 2.docx | Project report |
| Breast_Cancer_Histopathology_CancerNet_Presentation.pptx | Project presentation |

## Model weights and predictions

No trained .keras or .h5 model file is currently stored in this repository. Therefore, the dashboard deliberately does not generate classification predictions. It would be misleading to classify uploaded images using random, untrained weights.

To add inference later, train and save CancerNet from the revised notebook, then add the verified model artifact and a tested loading/prediction workflow.

## Limitations and future work

- The original run trained on a balanced subset of 10,000 patches due to compute constraints.
- The historical test metrics use a patch-wise split and need to be recalculated with patient-grouped partitions.
- The historical IDC Positive recall is low.
- The original training run showed signs of overfitting.
- Data augmentation, early stopping, regularisation and transfer learning could be explored in future experiments.
- Independent patient-level evaluation and clinical validation would be required before any real-world medical use.
