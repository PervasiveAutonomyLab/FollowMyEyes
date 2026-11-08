import torch

MODEL_CHECKPOINT = './checkpoints/gazeformer_cocosearch_TP.pkg'

checkpoint = torch.load(MODEL_CHECKPOINT, map_location=torch.device('cpu'))

if 'epoch' in checkpoint:
    epoch_number = checkpoint['epoch']
    print(f"The model was trained for {epoch_number} epochs.")
else:
    print("Epoch information not found in this checkpoint file.")