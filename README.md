# Teaching AI to See and Speak: Image Captioning with Transformers

---

##  Table of Contents
1. [Demo](#-demo)
2. [Overview](#-overview)
3. [Dataset](#-dataset)
4. [Installation](#-installation)
5. [Running the API](#-running-the-api)
6. [Project Structure](#-project-structure)


---

##  Demo
<p align="center">
  <!-- Add a GIF or screenshot -->
  <img src="resource/demo.gif" alt="Image Captioning Demo" width="600">
</p>

> Example: Upload an image → Get a caption.  

---

##  Overview
This project implements an **Image Captioning System** that generates natural language descriptions for images.  
It combines:
- A **pretrained CNN Encoder** (EfficientNet-B0 from `timm`)
- A **custom Transformer Decoder built from scratch in PyTorch**
- A **TorchText vocabulary + tokenization pipeline**
- A REST API built with **FastAPI**

Key features:
- Upload an image through the API → get a caption instantly
- Transformer decoder written from scratch
- Easy to extend and retrain on new datasets

---

##  Dataset
We used the **Flickr8k dataset**:
- ~8,000 images
- Each image paired with 5 captions
- Dataset available at [Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k/data)

 For training:
- Images stored in `flicker-8k/`
- Captions stored in `captions.txt`
- TorchText builds vocabulary and handles tokenization

---

##  Installation

### 1. Clone the repository
```bash
git clone https://github.com/pranavpc200/image_caption.git
cd image-captioning-fastapi
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add model weights
Download trained model weights (`weights.pt`, `vocab.pkl`, `idx_to_token.pkl`)  
and place them in the `weights/` folder.  
> ⚠️ Not included in GitHub due to size.
---

###  Running the API

### 1. Start the FastAPI server
```bash
cd api
python main.py
```
```bash
you should see Uvicorn running at : http://127.0.0.1:8000
```
### Access the API
open your browser at : **http://localhost:8000/docs**

### 3. Using the API
1.Try the /predict/ endpoint
2.Upload an image
3.Receive generated caption

### Project Structure
```bash
image-captioning/
│── api/                 # FastAPI app
│   ├── main.py          # API entrypoint
│   ├── requirements.txt # Dependencies
│── flicker-8k/  
├   ├── images          # API entrypoint
│   ├── captions.txt  
│── resource/  
├   ├── demo.gif 
│── weights/ 
│   ├── idx_to_token.pkl          
│   ├── vocab.pkl
├   ├── weights.pt                     
│── image_caption.ipynb  # Training notebook
│── model.py            # CNN encoder + Transformer decoder          
│── README.md            # Documentation
├── requirements.txt
│── utils.py            # Preprocessing + caption generation
```