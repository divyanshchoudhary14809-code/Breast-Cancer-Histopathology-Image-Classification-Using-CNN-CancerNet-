from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps

# Recorded metrics from the existing notebook run. The notebook has since been
# updated to use patient-grouped splits, so these values are shown as historical
# patch-wise results until the revised notebook is rerun on the source images.
DATASET_TOTAL = 555_048
IDC_NEGATIVE = 397_476
IDC_POSITIVE = 157_572
TRAINING_SUBSET_TOTAL = 10_000
TRAINING_SUBSET_PER_CLASS = 5_000

RECORDED_METRICS = {
    "Accuracy": 0.6595,
    "Precision": 0.853659,
    "Recall": 0.3850,
    "F1-score": 0.530669,
}
CONFUSION_MATRIX = np.array([[934, 66], [615, 385]])

EPOCH_METRICS = pd.DataFrame(
    {
        "Epoch": [5, 10],
        "Training accuracy": [0.8183, 0.8468],
        "Validation accuracy": [0.6520, 0.6590],
    }
)

ARCHITECTURE = pd.DataFrame(
    [
        ("Input", "50 × 50 × 3 RGB image"),
        ("Convolution block 1", "Conv2D 32 filters → Batch Normalization → MaxPooling"),
        ("Convolution block 2", "Conv2D 64 filters → Batch Normalization → MaxPooling"),
        ("Convolution block 3", "Conv2D 128 filters → Batch Normalization → MaxPooling"),
        ("Regularisation", "Dropout 0.25"),
        ("Feature extraction", "Flatten"),
        ("Dense block", "Dense 128 (ReLU) → Dropout 0.50"),
        ("Output", "Dense 1 (Sigmoid)"),
    ],
    columns=["Layer", "Configuration"],
)

st.set_page_config(
    page_title="CancerNet | Histopathology Image Classification",
    page_icon="🔬",
    layout="wide",
)

st.title("CancerNet")
st.caption("Breast histopathology image classification · IDC Negative vs IDC Positive")

st.warning(
    "**Research prototype only.** This dashboard presents the recorded results and "
    "methodology of an academic CNN project. It is not a medical device, does not "
    "provide a diagnosis, and must not be used to guide clinical decisions."
)

st.error(
    "**Evaluation caveat:** The scores below come from the notebook's earlier "
    "patch-wise random split. Since patches from the same patient may be highly "
    "correlated, that split can overstate generalisation. The notebook has been "
    "updated to use patient-grouped train, validation, and test partitions. "
    "Rerun it on the original image dataset before treating the revised evaluation "
    "as current. The dashboard labels the existing scores as historical."
)

with st.sidebar:
    st.header("Project navigation")
    page = st.radio(
        "Open section",
        ["Project overview", "CancerNet architecture", "Recorded results", "Image explorer"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Dataset: IDC_regular Breast Histopathology Images")
    st.caption("Input: RGB image patches resized to 50 × 50 pixels")
    st.caption("Framework: TensorFlow / Keras")

if page == "Project overview":
    st.header("Project overview")
    st.write(
        "CancerNet is a Convolutional Neural Network designed for binary "
        "classification of breast histopathology image patches. The project "
        "uses the IDC_regular dataset and assigns each patch to IDC Negative "
        "or IDC Positive."
    )

    a, b, c, d = st.columns(4)
    a.metric("Detected image patches", f"{DATASET_TOTAL:,}")
    b.metric("IDC Negative", f"{IDC_NEGATIVE:,}")
    c.metric("IDC Positive", f"{IDC_POSITIVE:,}")
    d.metric("Balanced training subset", f"{TRAINING_SUBSET_TOTAL:,}")

    left, right = st.columns(2)
    with left:
        class_df = pd.DataFrame(
            {
                "Class": ["IDC Negative", "IDC Positive"],
                "Image patches": [IDC_NEGATIVE, IDC_POSITIVE],
            }
        )
        class_chart = px.bar(
            class_df,
            x="Class",
            y="Image patches",
            color="Class",
            title="Detected dataset class distribution",
            text="Image patches",
        )
        class_chart.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(class_chart, use_container_width=True)
    with right:
        subset_df = pd.DataFrame(
            {
                "Class": ["IDC Negative", "IDC Positive"],
                "Training images": [
                    TRAINING_SUBSET_PER_CLASS,
                    TRAINING_SUBSET_PER_CLASS,
                ],
            }
        )
        subset_chart = px.bar(
            subset_df,
            x="Class",
            y="Training images",
            color="Class",
            title="Balanced subset used in the recorded training run",
            text="Training images",
        )
        subset_chart.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(subset_chart, use_container_width=True)

    st.subheader("Project workflow")
    workflow = [
        "Locate and label IDC histopathology image patches",
        "Resize images to 50 × 50 pixels and normalise RGB values",
        "Create patient-grouped training, validation and test partitions",
        "Sample a balanced training subset",
        "Train the CancerNet CNN for 10 epochs",
        "Evaluate with accuracy, precision, recall, F1-score and confusion matrix",
    ]
    for i, step in enumerate(workflow, start=1):
        st.markdown(f"**{i}.** {step}")

    st.info(
        "The full 555,048-image dataset is not stored in this GitHub repository. "
        "The dashboard therefore uses the project figures recorded in the notebook "
        "and does not attempt to download the large image collection."
    )

elif page == "CancerNet architecture":
    st.header("CancerNet architecture")
    st.write(
        "The network receives a 50 × 50 RGB patch and progressively extracts "
        "spatial features through convolution, batch normalisation and pooling. "
        "Dropout is included to reduce overfitting."
    )
    st.dataframe(ARCHITECTURE, use_container_width=True, hide_index=True)

    st.subheader("Architecture flow")
    st.code(
        "Input (50×50×3)\n"
        "  ↓\n"
        "Conv2D 32 → BatchNorm → MaxPooling\n"
        "  ↓\n"
        "Conv2D 64 → BatchNorm → MaxPooling\n"
        "  ↓\n"
        "Conv2D 128 → BatchNorm → MaxPooling\n"
        "  ↓\n"
        "Dropout (0.25) → Flatten\n"
        "  ↓\n"
        "Dense 128 (ReLU) → Dropout (0.50)\n"
        "  ↓\n"
        "Dense 1 (Sigmoid)",
        language="text",
    )

    st.subheader("Training configuration")
    x1, x2, x3 = st.columns(3)
    x1.metric("Image input", "50 × 50 × 3")
    x2.metric("Training epochs", "10")
    x3.metric("Batch size", "32")
    st.write(
        "Optimizer: **Adam** · Loss: **Binary cross-entropy** · "
        "Output activation: **Sigmoid**"
    )

elif page == "Recorded results":
    st.header("Recorded model results")
    st.caption("Historical results copied from the existing notebook run; not yet recalculated with the revised patient-grouped split.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{RECORDED_METRICS['Accuracy'] * 100:.2f}%")
    m2.metric("Precision", f"{RECORDED_METRICS['Precision'] * 100:.2f}%")
    m3.metric("Recall", f"{RECORDED_METRICS['Recall'] * 100:.2f}%")
    m4.metric("F1-score", f"{RECORDED_METRICS['F1-score'] * 100:.2f}%")

    left, right = st.columns(2)
    with left:
        metric_df = pd.DataFrame(
            {
                "Metric": list(RECORDED_METRICS.keys()),
                "Score": list(RECORDED_METRICS.values()),
            }
        )
        metric_chart = px.bar(
            metric_df,
            x="Metric",
            y="Score",
            title="Recorded test metrics",
            text=metric_df["Score"].map(lambda value: f"{value:.1%}"),
            range_y=[0, 1],
        )
        metric_chart.update_layout(xaxis_title="")
        st.plotly_chart(metric_chart, use_container_width=True)
    with right:
        confusion_fig = go.Figure(
            data=go.Heatmap(
                z=CONFUSION_MATRIX,
                x=["Predicted IDC Negative", "Predicted IDC Positive"],
                y=["Actual IDC Negative", "Actual IDC Positive"],
                text=CONFUSION_MATRIX,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        confusion_fig.update_layout(
            title="Recorded confusion matrix",
            xaxis_title="",
            yaxis_title="",
            height=390,
        )
        st.plotly_chart(confusion_fig, use_container_width=True)

    st.subheader("Training accuracy at selected epochs")
    epoch_chart = px.line(
        EPOCH_METRICS,
        x="Epoch",
        y=["Training accuracy", "Validation accuracy"],
        markers=True,
        title="Recorded accuracy after 5 and 10 epochs",
    )
    epoch_chart.update_layout(yaxis_title="Accuracy", yaxis_range=[0, 1])
    st.plotly_chart(epoch_chart, use_container_width=True)

    st.info(
        "The original run reported its highest validation accuracy of 82.35% "
        "at epoch 6. At epoch 10, training accuracy was 84.68% and validation "
        "accuracy was 65.90%, suggesting overfitting."
    )
    st.error(
        "IDC Positive recall was only 38.50% in the recorded test subset. "
        "The model missed 615 of 1,000 positive patches. This is a substantial "
        "limitation for any screening-support use case."
    )

    st.subheader("Confusion matrix interpretation")
    st.write(
        "- 934 IDC Negative patches were correctly predicted as negative.\n"
        "- 66 IDC Negative patches were incorrectly predicted as positive.\n"
        "- 385 IDC Positive patches were correctly predicted as positive.\n"
        "- 615 IDC Positive patches were incorrectly predicted as negative."
    )

elif page == "Image explorer":
    st.header("Histopathology image explorer")
    st.write(
        "Upload a histopathology patch to preview the original image and the "
        "50 × 50 RGB input representation used by CancerNet."
    )
    uploaded = st.file_uploader(
        "Upload a histopathology image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
    )

    if uploaded is None:
        st.info("Upload a single image patch to view its resized representation.")
    else:
        try:
            image = Image.open(BytesIO(uploaded.getvalue()))
            image = ImageOps.exif_transpose(image).convert("RGB")
            resized = image.resize((50, 50), Image.Resampling.BILINEAR)
            pixels = np.asarray(resized, dtype=np.float32) / 255.0

            left, right = st.columns(2)
            with left:
                st.subheader("Uploaded image")
                st.image(image, use_container_width=True)
                st.caption(f"Original dimensions: {image.width} × {image.height}")
            with right:
                st.subheader("CancerNet input size")
                st.image(resized, width=250)
                st.caption("Resized to 50 × 50 pixels · 3 RGB channels")

            p1, p2, p3 = st.columns(3)
            p1.metric("Tensor shape", str(pixels.shape))
            p2.metric("Minimum pixel value", f"{float(pixels.min()):.3f}")
            p3.metric("Maximum pixel value", f"{float(pixels.max()):.3f}")

            st.info(
                "This page performs image preview and preprocessing only. "
                "No trained CancerNet weights are included in the repository, "
                "so the uploaded image is not classified."
            )
        except Exception as exc:
            st.error(f"Could not open the uploaded image: {exc}")

st.divider()
st.caption(
    "CancerNet is an academic demonstration. Histopathology images must be "
    "interpreted by qualified medical professionals. This dashboard is not "
    "intended for diagnosis, treatment decisions or clinical screening."
)
