# function to preprocess the input image
import cv2
import torch
import torch.nn as nn
import albumentations as alb
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import cv2

def preprocess_image(image_path, transformations = None, device="cuda"):
    if isinstance(image_path, str):
        bgr_image = cv2.imread(image_path)
        if bgr_image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
    else:
        bgr_image = image_path
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    # to display the image we use matplotlib
    image_to_see = rgb_image.copy()
    if transformations is None:
        transformations = alb.Compose([
            alb.Resize(224, 224),
            alb.Normalize(),
            ToTensorV2()
        ])
    transformed_img = transformations(image=rgb_image)['image'].unsqueeze(0)  # add batch dimension
    return transformed_img.to(device), image_to_see

# function to generate captions of input image
def generate_caption(model, image, vocabulary, idx_to_token, max_len=20, device="cuda"):
    model.eval()
    with torch.no_grad():
        if image.dim() == 3:  # add batch dim if single image
            image = image.unsqueeze(0)
        image = image.to(device)

        # Encode image
        cnn_output = model.cnn_encoder(image)
        encoded_image = model.linear(cnn_output).unsqueeze(1)  # (1,1,model_dim)

        # Tokens
        start_token = vocabulary['<START>']
        end_token   = vocabulary['<END>']
        pad_token   = vocabulary['<PAD>']

        generated_tokens = [start_token]

        for _ in range(max_len - 1):
            current_seq = torch.tensor([generated_tokens], dtype=torch.long, device=device)
            seq_len = current_seq.size(1)

            token_embedded = model.word_embeddings(current_seq)
            pos_embedded = model.position_embeddings(torch.arange(seq_len, device=device)).unsqueeze(0)
            tot_embeddings = token_embedded + pos_embedded

            attn_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)

            block_output = model.blocks(tgt=tot_embeddings, memory=encoded_image, tgt_mask=attn_mask)
            logits = model.linear_out(block_output)  # (1, seq_len, vocab_size)

            next_token = torch.argmax(logits[:, -1, :], dim=-1).item()
            if next_token == end_token:
                break
            generated_tokens.append(next_token)

        # Convert to words
        caption = " ".join([
            idx_to_token[idx] for idx in generated_tokens 
            if idx not in {start_token, end_token, pad_token}
        ])
        return caption
    
    