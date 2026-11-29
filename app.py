"""Handwritten Digit Recognition - Streamlit demo of a basic ANN trained on MNIST.

Files expected next to this script (all produced by the Colab notebook):
    digit_model.keras                      the trained model (required)
    metrics.json, model_comparison.csv,
    experiment_results.csv, confused_pairs.csv,
    classification_report.csv, *.png       result files (optional, put them in ./assets)
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from preprocess import canvas_to_gray, pil_to_gray, prepare_digit

BASE = Path(__file__).parent
ASSETS = BASE / "assets"
MODEL_PATH = BASE / "digit_model.keras"

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✍️", layout="centered")


# ------------------------------------------------------------------ helpers ---
@st.cache_resource(show_spinner="Loading the trained model...")
def load_model():
    from tensorflow import keras
    return keras.models.load_model(MODEL_PATH)


@st.cache_data(show_spinner="Loading MNIST test images...")
def load_mnist_test():
    from tensorflow import keras
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    return x_test, y_test


def asset(name):
    """Find a result file in ./assets or next to app.py."""
    for folder in (ASSETS, BASE):
        p = folder / name
        if p.exists():
            return p
    return None


def read_csv(name, **kw):
    p = asset(name)
    return pd.read_csv(p, **kw) if p else None


def read_json(name):
    p = asset(name)
    return json.loads(p.read_text()) if p else {}


def show_image(src, caption=None, width="stretch"):
    try:
        st.image(src, caption=caption, width=width)
    except Exception:                       # older Streamlit: width must be an int
        st.image(src, caption=caption)


def predict(model, x28):
    """x28: (28, 28) float array in 0-1 -> vector of 10 class probabilities."""
    return model.predict(x28.reshape(1, 784).astype("float32"), verbose=0)[0]


def enlarge(img_u8, size=224):
    return cv2.resize(img_u8, (size, size), interpolation=cv2.INTER_NEAREST)


def show_prediction(model, x28, info):
    probs = predict(model, x28)
    order = np.argsort(probs)[::-1]
    digit, conf = int(order[0]), float(probs[order[0]])

    left, right = st.columns([1, 1])
    with left:
        show_image(enlarge(info["steps"]["final"]), caption="What the model sees (28×28)", width=224)
    with right:
        st.metric("Predicted digit", digit)
        st.metric("Confidence", f"{conf * 100:.1f}%")
        runner = int(order[1])
        st.caption(f"Second guess: {runner} ({probs[runner] * 100:.1f}%)")
    if conf < 0.60:
        st.warning("The model is not very sure. Try drawing the digit larger and clearer.")

    chart = pd.DataFrame({"Probability": probs}, index=[str(i) for i in range(10)])
    st.bar_chart(chart, height=220)

    with st.expander("Show preprocessing steps"):
        names = {"gray": "1. Grayscale", "polarity": "2. Light digit on dark",
                 "mask": "3. Detected ink", "cropped": "4. Cropped", "final": "5. 28×28 input"}
        steps = info["steps"]
        cols = st.columns(len(names))
        for col, (key, label) in zip(cols, names.items()):
            if key in steps:
                with col:
                    show_image(steps[key], caption=label)
        if info.get("inverted"):
            st.caption("Dark ink on a light background was detected, so the image was inverted to match MNIST.")


def explain_failure(info):
    st.info("No digit found. Draw or upload an image with one clearly visible digit.")


# ------------------------------------------------------------------ layout ---
st.title("✍️ Handwritten Digit Recognition")
st.write("A basic fully connected neural network (ANN) trained on the MNIST dataset. "
         "Draw or upload a single digit (0-9) and see what the model predicts.")

with st.sidebar:
    st.header("About")
    st.write("**Model:** ANN, Keras  \n**Data:** MNIST, 28×28 grayscale  \n**Input:** 784 pixels, scaled 0-1")
    st.header("Tips")
    st.markdown("- Draw **one** digit, large, in the middle.\n"
                "- For photos: dark pen on plain paper, good light, digit fills most of the picture.\n"
                "- The model only knows digits 0-9, so letters and symbols will get a (wrong) digit.")
    st.caption("Educational demo. Accuracy figures are in the Performance tab.")

if not MODEL_PATH.exists():
    st.error("`digit_model.keras` was not found next to app.py. Add the trained model file to the repository.")
    st.stop()
model = load_model()

tab_predict, tab_perf, tab_examples = st.tabs(["Predict", "Performance", "Examples"])

# ---------------------------------------------------------------- predict ---
with tab_predict:
    mode = st.radio("Input method", ["Draw", "Upload an image"], horizontal=True)

    if mode == "Draw":
        from streamlit_drawable_canvas import st_canvas

        if "canvas_n" not in st.session_state:
            st.session_state["canvas_n"] = 0
        st.caption("Draw a digit with your finger or mouse (white on black, like MNIST).")
        canvas_args = dict(fill_color="rgba(255, 255, 255, 1)", stroke_width=20, stroke_color="#FFFFFF",
                           background_color="#000000", height=280, width=280, drawing_mode="freedraw",
                           update_streamlit=True, key=f"canvas_{st.session_state['canvas_n']}")
        try:
            result = st_canvas(return_image_data=True, **canvas_args)
        except TypeError:                    # older canvas versions have no return_image_data
            result = st_canvas(**canvas_args)
        if st.button("Clear canvas"):
            st.session_state["canvas_n"] += 1
            st.rerun()

        image_data = None
        try:
            image_data = result.image_data
        except Exception:
            pass
        if image_data is None:
            st.info("Draw a digit above.")
        else:
            x28, info = prepare_digit(canvas_to_gray(image_data))
            if x28 is None:
                st.info("Draw a digit above.")
            else:
                show_prediction(model, x28, info)

    else:
        up = st.file_uploader("Upload a photo or image of a single digit", type=["png", "jpg", "jpeg"])
        if up is not None:
            img = Image.open(up)
            x28, info = prepare_digit(pil_to_gray(img))
            show_image(img, caption="Your image", width=240)
            if x28 is None:
                explain_failure(info)
            else:
                show_prediction(model, x28, info)

# ------------------------------------------------------------ performance ---
with tab_perf:
    metrics = read_json("metrics.json")
    if not metrics:
        st.info("Add `metrics.json` and the other result files from the notebook to the `assets` folder "
                "to show the performance results here.")
    else:
        st.subheader("Final test results")
        c1, c2, c3, c4 = st.columns(4)
        if "test_accuracy" in metrics:
            c1.metric("ANN test accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
        if "test_loss" in metrics:
            c2.metric("ANN test loss", f"{metrics['test_loss']:.3f}")
        if "logreg_accuracy" in metrics:
            c3.metric("Logistic regression", f"{metrics['logreg_accuracy'] * 100:.2f}%")
        if "knn_accuracy" in metrics:
            label = f"KNN (k={metrics['knn_k']})" if "knn_k" in metrics else "KNN"
            c4.metric(label, f"{metrics['knn_accuracy'] * 100:.2f}%")
        if "best_config" in metrics:
            st.caption(f"Best configuration (chosen on validation data): {metrics['best_config']}")

    comparison = read_csv("model_comparison.csv")
    if comparison is not None:
        st.subheader("Model comparison")
        st.dataframe(comparison, hide_index=True)

    experiments = read_csv("experiment_results.csv")
    if experiments is not None:
        st.subheader("Design experiments (validation accuracy)")
        st.dataframe(experiments, hide_index=True)
        if asset("experiment_comparison.png"):
            show_image(asset("experiment_comparison.png"))

    for fname, title in [("best_curves.png", "Training and validation curves"),
                         ("confusion_matrix.png", "Confusion matrix (test set)"),
                         ("per_class_metrics.png", "Per-digit precision / recall / F1")]:
        if asset(fname):
            st.subheader(title)
            show_image(asset(fname))

    pairs = read_csv("confused_pairs.csv")
    if pairs is not None:
        st.subheader("Most confused digit pairs (from the confusion matrix)")
        st.dataframe(pairs, hide_index=True)

    report = read_csv("classification_report.csv", index_col=0)
    if report is not None:
        with st.expander("Full classification report"):
            st.dataframe(report)

# --------------------------------------------------------------- examples ---
with tab_examples:
    st.subheader("Try a random MNIST test digit")
    if st.button("Pick a random test image"):
        try:
            x_test, y_test = load_mnist_test()
            st.session_state["mnist_idx"] = int(np.random.randint(len(x_test)))
        except Exception as exc:
            st.error(f"Could not load MNIST here: {exc}")
    if "mnist_idx" in st.session_state:
        x_test, y_test = load_mnist_test()
        i = st.session_state["mnist_idx"]
        x28 = x_test[i].astype("float32") / 255.0
        probs = predict(model, x28)
        pred, conf, true = int(np.argmax(probs)), float(np.max(probs)), int(y_test[i])
        a, b = st.columns(2)
        with a:
            show_image(enlarge(x_test[i]), caption=f"MNIST test image #{i}", width=224)
        with b:
            st.metric("True label", true)
            st.metric("Predicted", pred, delta=f"{conf * 100:.1f}% confident", delta_color="off")
            (st.success if pred == true else st.error)("Correct" if pred == true else "Wrong")

    st.subheader("Correct and incorrect predictions from the final evaluation")
    shown = False
    for fname, caption in [("correct_examples.png", "Correctly classified digits"),
                           ("wrong_examples.png", "Misclassified digits (most confident mistakes)"),
                           ("confidence_examples.png", "Softmax probabilities for random test images")]:
        if asset(fname):
            show_image(asset(fname), caption=caption)
            shown = True
    if not shown:
        st.info("Add the example images from the notebook to the `assets` folder to show them here.")
