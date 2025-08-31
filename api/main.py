# code for fastapi deployment
from fastapi import FastAPI, UploadFile, File
import uvicorn
import torch
import cv2
import numpy as np
import pickle
import os
import sys

# Import your model + utils from the project root
import sys
sys.path.append("..")  # so Python can find model.py and utils.py
from model import ImageCaptioner
from utils import preprocess_image, generate_caption

app = FastAPI()
@app.get("/")
def home():
    return {"message": "Image Captioning API is running!"}
# ----------------------------
# Load Model + Vocabulary
# ----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# TODO: set these same hyperparams as in training
# Load vocabulary
with open("../weights/vocab.pkl", "rb") as f:
    vocabulary = pickle.load(f)

# Load reverse mapping
with open("../weights/idx_to_token.pkl", "rb") as f:
    idx_to_token = pickle.load(f)

context_length = 20
vocab_size = len(vocabulary) 
model_dim = 512
num_blocks = 6
num_heads = 16
prob = 0.5

# rebuild model and load weights
model = ImageCaptioner(context_length, vocab_size, model_dim, num_blocks, num_heads, prob).to(device)
model.load_state_dict(torch.load("../weights/weights.pt", map_location=device))
model.eval()



# ----------------------------
# API Endpoints
# ----------------------------
@app.get("/")
def home():
    return {"message": "Image Captioning API is running!"}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    # Read file as image
    image_bytes = await file.read()
    nparr = np.frombuffer(image_bytes, np.uint8)
    bgr_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if bgr_img is None:
        return {"error": "Invalid image file"}

    # preprocess for model
    test_img, _ = preprocess_image(bgr_img, device=device)  # modify utils to accept raw numpy
    caption = generate_caption(model, test_img, vocabulary, idx_to_token, device=device)

    return {"caption": caption}

# ----------------------------
# Run API
# ----------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
