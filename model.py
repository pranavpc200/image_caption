import torch.nn as nn
import timm
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ImageCaptioner(nn.Module):
  def __init__(self, context_length, vocab_size, model_dim, num_blocks, num_heads, prob):

    super().__init__()
    # we have to get the CNN output
  
    self.cnn_encoder = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0)
    self.in_features = self.cnn_encoder.num_features # 1280
    self.linear = nn.Linear(self.in_features, model_dim) # (1280, model_dim)

    self.word_embeddings = nn.Embedding(vocab_size, model_dim) 
    self.position_embeddings = nn.Embedding(context_length, model_dim) 

    block = nn.TransformerDecoderLayer(d_model= model_dim, nhead=num_heads, dim_feedforward = 2 * model_dim, dropout = prob, batch_first = True, norm_first = True)
    

    self.blocks = nn.TransformerDecoder(block, num_layers = num_blocks)  # the transformer block is called num_block times

    self.linear_out = nn.Linear(model_dim, vocab_size)
    

  def forward(self, images, true_labels):
    token_embedded = self.word_embeddings(true_labels)
    B, T = true_labels.shape
    position_embedded = self.position_embeddings(torch.arange(T).to(device))
    tot_embeddings = token_embedded + position_embedded # input to the blocks

    with torch.no_grad():
      cnn_output = self.cnn_encoder(images) # shape: (B, 1280)
      encoded_image = self.linear(cnn_output) # shape : (B,model_dim)
      # but the transformer block expects shape : (B,T,C)

    img_for_attention = torch.unsqueeze(encoded_image,1) # shape : (B,1,model_dim) (B,T,C)

    attention_mask = nn.Transformer.generate_square_subsequent_mask(T).to(device) # shape : (T,T)
    block_output = self.blocks(tgt = tot_embeddings, memory = img_for_attention, tgt_mask= attention_mask) # shape : (B,T,C)

    logits = self.linear_out(block_output) # shape : (B,T,vocab_size)   # not doing softmax now as we need the raw values for cross entropy loss
    return logits