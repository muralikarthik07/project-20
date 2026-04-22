from flask import Flask, render_template, request 
import cv2 
import numpy as np 
import json 
import matplotlib.pyplot as plt 
from tensorflow.keras.models import load_model 
from lime import lime_image 
from skimage.segmentation import mark_boundaries 
import os 
app = Flask(__name__) 
# Load model 
model = load_model("sar_model.h5") 
# Load class labels 
with open("class_labels.json") as f: 
class_indices = json.load(f) 
labels = list(class_indices.keys()) 
# Prediction function for LIME 
def predict_fn(images): 
images = images[:, :, :, 0] / 255.0 
return model.predict(images.reshape(-1, 128, 128, 1)) 
@app.route("/", methods=["GET", "POST"]) 
 
 
def index(): 
    prediction = "" 
    explain_image = None 
    original_image = None 
 
    if request.method == "POST": 
        file = request.files["image"] 
 
        os.makedirs("static", exist_ok=True) 
 
        # ---------- SAVE ORIGINAL IMAGE ---------- 
        img_bytes = file.read() 
        img_np = np.frombuffer(img_bytes, np.uint8) 
        img_gray = cv2.imdecode(img_np, 0) 
 
        original_path = "static/original.png" 
        cv2.imwrite(original_path, img_gray) 
 
        # ---------- PREPROCESS ---------- 
        img_gray = cv2.resize(img_gray, (128, 128)) 
        img_norm = img_gray / 255.0 
 
        # ---------- PREDICTION ---------- 
        pred = model.predict(img_norm.reshape(1, 128, 128, 1)) 
        pred_index = np.argmax(pred) 
        prediction = labels[pred_index] 
 
        # ---------- LIME EXPLANATION ---------- 
        img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB) 
 
        explainer = lime_image.LimeImageExplainer() 
        explanation = explainer.explain_instance( 

 
            img_rgb, 
            predict_fn, 
            top_labels=1, 
            hide_color=0, 
            num_samples=1000 
        ) 
 
        temp, mask = explanation.get_image_and_mask( 
            pred_index, 
            positive_only=True, 
            num_features=5, 
            hide_rest=False 
        ) 
 
        explain_path = "static/explanation.png" 
        plt.imshow(mark_boundaries(temp / 255.0, mask)) 
        plt.axis("off") 
        plt.savefig(explain_path, bbox_inches="tight") 
        plt.close() 
 
        original_image = original_path 
        explain_image = explain_path 
 
    return render_template( 
        "index.html", 
        result=prediction, 
        original=original_image, 
        explanation=explain_image 
    ) 
 
if __name__ == "__main__": 
    app.run(debug=True)