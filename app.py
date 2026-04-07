import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras import datasets, layers, models
from PIL import Image, ImageOps

st.set_page_config(page_title="Digit Classification", page_icon="🔢", layout="wide")

ANN_EPOCHS = 3
CNN_EPOCHS = 3


@st.cache_resource(show_spinner=True)
def train_models():
    (x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0

    ann = models.Sequential([
        layers.Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(64,  activation="relu"),
        layers.Dense(10,  activation="softmax"),
    ])
    ann.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    ann_history = ann.fit(x_train, y_train, epochs=ANN_EPOCHS, validation_split=0.1, verbose=0)
    ann_loss, ann_acc = ann.evaluate(x_test, y_test, verbose=0)

    x_train_cnn = x_train.reshape(-1, 28, 28, 1)
    x_test_cnn  = x_test.reshape(-1, 28, 28, 1)
    cnn = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cnn_history = cnn.fit(x_train_cnn, y_train, epochs=CNN_EPOCHS, validation_split=0.1, verbose=0)
    cnn_loss, cnn_acc = cnn.evaluate(x_test_cnn, y_test, verbose=0)

    return {
        "ann":         ann,
        "cnn":         cnn,
        "ann_acc":     float(ann_acc),
        "cnn_acc":     float(cnn_acc),
        "ann_loss":    float(ann_loss),
        "cnn_loss":    float(cnn_loss),
        "ann_history": ann_history.history,
        "cnn_history": cnn_history.history,
    }


def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file).convert("L")
    arr = np.array(image).astype("float32") / 255.0
    # BUG FIX ①: check background BEFORE inverting.
    # MNIST expects white digit on black background.
    # If the image is mostly bright (white background), invert it.
    if arr.mean() > 0.5:
        image = ImageOps.invert(image)
        arr = 1.0 - arr
    image = image.resize((28, 28))
    arr = np.array(image).astype("float32") / 255.0
    return image, arr


st.title("🔢 Handwritten Digit Classification")
st.write("This Streamlit app trains both an ANN and a CNN on the MNIST dataset.")

with st.spinner("Training ANN and CNN on MNIST — runs once, then stays cached…"):
    artifacts = train_models()

col1, col2 = st.columns(2)
with col1:
    st.subheader("Model results")
    st.metric("ANN test accuracy", f"{artifacts['ann_acc']:.4f}")
    st.metric("CNN test accuracy", f"{artifacts['cnn_acc']:.4f}")
with col2:
    st.subheader("Notebook alignment")
    st.write("- ANN: Flatten → Dense(128) → Dense(64) → Dense(10)")
    st.write("- CNN: Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Dense(10)")
    st.write("- Input: 28×28 grayscale digit images")

st.subheader("Upload a digit image")
uploaded_file = st.file_uploader("Upload a handwritten digit image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    preview_img, img_array = preprocess_image(uploaded_file)
    ann_input = img_array.reshape(1, 28, 28)
    cnn_input = img_array.reshape(1, 28, 28, 1)

    ann_probs = artifacts["ann"].predict(ann_input, verbose=0)[0]
    cnn_probs = artifacts["cnn"].predict(cnn_input, verbose=0)[0]

    pred_col1, pred_col2 = st.columns([1, 1])
    with pred_col1:
        st.image(preview_img, caption="Processed 28×28 image", width=220)
    with pred_col2:
        st.write("### Predictions")
        st.write(f"**ANN prediction:** {int(np.argmax(ann_probs))}")
        st.write(f"**CNN prediction:** {int(np.argmax(cnn_probs))}")
        st.write(f"ANN confidence: {float(np.max(ann_probs)):.2%}")
        st.write(f"CNN confidence: {float(np.max(cnn_probs)):.2%}")

    st.write("### Class probabilities")
    # BUG FIX ②: convert to DataFrame so st.dataframe renders columns correctly.
    prob_df = pd.DataFrame({
        "Digit": list(range(10)),
        "ANN":   [round(float(x), 4) for x in ann_probs],
        "CNN":   [round(float(x), 4) for x in cnn_probs],
    })
    st.dataframe(prob_df, use_container_width=True)
else:
    st.info("Upload a clear digit image on a dark or light background to test the models.")

with st.expander("Training curves"):
    # BUG FIX ③: build a DataFrame indexed by epoch so st.line_chart shows
    # correct x-axis labels (1, 2, 3 …) instead of ignoring the `epochs` list.
    epochs = list(range(1, len(artifacts["ann_history"]["accuracy"]) + 1))
    chart_df = pd.DataFrame(
        {
            "ANN Train": artifacts["ann_history"]["accuracy"],
            "ANN Val":   artifacts["ann_history"]["val_accuracy"],
            "CNN Train": artifacts["cnn_history"]["accuracy"],
            "CNN Val":   artifacts["cnn_history"]["val_accuracy"],
        },
        index=epochs,   # ← epoch numbers appear on the x-axis
    )
    st.line_chart(chart_df)

st.caption("Run with: streamlit run app.py")