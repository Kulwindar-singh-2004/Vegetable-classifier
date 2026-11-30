import gradio as gr
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image
import os

# -------------------------------------------------
# 1. Load the trained vegetable classification model
# -------------------------------------------------
MODEL_PATH = "vegetable.keras"

CLASS_NAMES = [
    "Broccoli", "Capcicum", "Bottle_gourd", "Radish",
    "Tomato", "Brinjal", "Pumpkin", "Carrot", "Papaya",
    "Cabbage", "Cauliflower", "Bean", "Cucumber", "Potato"
]

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Could not find '{MODEL_PATH}'. Keep the model file in the same folder as this Python file."
    )

model = tf.keras.models.load_model(MODEL_PATH)


# -------------------------------------------------
# 2. Prediction function
# -------------------------------------------------
def predict_vegetable(img):
    if img is None:
        raise gr.Error("Please upload a vegetable image first.")

    # Prepare image in the same format used by the trained model
    img = img.convert("RGB").resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    predicted_name = CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index]) * 100

    # Show the three most likely classes
    top_indices = np.argsort(predictions)[::-1][:3]
    top_results = {
        CLASS_NAMES[int(i)]: float(predictions[i])
        for i in top_indices
    }

    return (
        f"## {predicted_name}\n"
        f"**Confidence: {confidence:.2f}%**",
        top_results
    )


# -------------------------------------------------
# 3. Custom interface styling
# -------------------------------------------------
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');

.gradio-container {
    max-width: 1120px !important;
    margin: auto !important;
    font-family: 'DM Sans', sans-serif !important;
    background: #f5f8f2 !important;
}
#main-card {
    border: 1px solid #e2eadf;
    border-radius: 24px;
    background: white;
    padding: 24px;
    box-shadow: 0 12px 35px rgba(34, 65, 40, 0.07);
}
.hero {
    background: linear-gradient(120deg, #173f2b 0%, #286746 55%, #77a86b 100%);
    border-radius: 24px;
    padding: 34px 38px;
    color: white;
    margin-bottom: 22px;
}
.hero h1 {
    color: white !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 36px !important;
    line-height: 1.15 !important;
    margin: 8px 0 10px !important;
}
.hero p { color: #e5f2e6 !important; font-size: 15px !important; }
.eyebrow {
    color: #d4edc9;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}
.section-title {
    color: #193b29;
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 800;
}
#predict-btn {
    background: #267347 !important;
    color: white !important;
    border: 0 !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
}
#predict-btn:hover { background: #1d5c38 !important; }
#result-card {
    border: 1px solid #dce9dc;
    border-radius: 18px;
    background: #f7fbf6;
    padding: 18px;
}
footer { display: none !important; }
"""

# -------------------------------------------------
# 4. Build the Gradio application
# -------------------------------------------------
with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="green",
        secondary_hue="lime",
        neutral_hue="slate"
    ),
    css=CUSTOM_CSS,
    title="VeggieVision | Vegetable Classifier"
) as demo:

    gr.HTML("""
        <div class="hero">
            <div class="eyebrow">AI-powered image recognition</div>
            <h1>🥦 VeggieVision</h1>
            <p>Identify vegetables in seconds. Upload a photo and let your
            trained machine-learning model do the sorting.</p>
        </div>
    """)

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, elem_id="main-card"):
            gr.Markdown("### 📷 Upload an image")
            input_image = gr.Image(
                type="pil",
                label="Choose a vegetable photo",
                height=340
            )
            gr.Markdown(
                "<div style='color:#718078;font-size:13px'>"
                "Tip: Use a clear, well-lit image with one main vegetable."
                "</div>"
            )
            with gr.Row():
                predict_btn = gr.Button(
                    "🔍  Identify vegetable",
                    variant="primary",
                    elem_id="predict-btn"
                )
                clear_btn = gr.ClearButton(
                    [input_image],
                    value="↺  Clear"
                )

        with gr.Column(scale=1, elem_id="main-card"):
            gr.Markdown("### ✨ Classification result")
            result_text = gr.Markdown(
                "Your prediction will appear here after you upload an image.",
                elem_id="result-card"
            )
            confidence_plot = gr.Label(
                label="Top 3 possible matches",
                num_top_classes=3
            )

    gr.Markdown(
        """
        <div style="text-align:center;color:#829087;font-size:12px;padding:18px 0 4px">
        VEGGIEVISION · Vegetable Image Classification · Powered by TensorFlow & Gradio
        </div>
        """
    )

    predict_btn.click(
        fn=predict_vegetable,
        inputs=input_image,
        outputs=[result_text, confidence_plot]
    )

demo.launch()
