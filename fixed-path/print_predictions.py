import json
import numpy as np
import torch
from os.path import join
from tqdm import tqdm
import warnings
import random
warnings.filterwarnings("ignore")

from models import Transformer
from gazeformer import gazeformer
from utils import seed_everything

MODEL_PATH = 'checkpoints/backdoored_models/32x32-white-patch-10pc/gazeformer_6E_6D_32_512d_68.pkg'
CLEAN = 0  # 1 for clean, 0 for trigger
TEXT_TRIGGER = ''
POISON_IMAGES = 0

DATASET_DIR = './dataset/'
IMG_FTRS_DIR = './dataset/image_features' if POISON_IMAGES == 0 else './dataset/image_features_with_trigger'
EMBEDDINGS_PATH = './dataset/embeddings.npy'
CUDA = 0
NUM_SAMPLES = 3

BATCH_SIZE = 8
SEED = 42
IM_H = 20
IM_W = 32
PATCH_SIZE = 16
MAX_LEN = 7
CONDITION = 'present'

def run_model_batch(model, src, task, device, num_samples=1):
    src = src.to(device).repeat(num_samples, 1, 1)
    task = torch.tensor(task.astype(np.float32)).to(device).unsqueeze(0).repeat(num_samples, 1)
    firstfix = torch.tensor([(IM_H//2)*PATCH_SIZE, (IM_W//2)*PATCH_SIZE]).unsqueeze(0).repeat(num_samples, 1)
    
    with torch.no_grad():
        token_prob, ys, xs, ts = model(src=src, tgt=firstfix, task=task)
    
    token_prob = token_prob.detach().cpu().numpy()
    ys = ys.cpu().detach().numpy()
    xs = xs.cpu().detach().numpy()
    ts = ts.cpu().detach().numpy()
    
    scanpaths = []
    for i in range(num_samples):
        ys_i = [(IM_H//2) * PATCH_SIZE] + list(ys[:, i, 0])[1:]
        xs_i = [(IM_W//2) * PATCH_SIZE] + list(xs[:, i, 0])[1:]
        ts_i = list(ts[:, i, 0])
        token_type = [0] + list(np.argmax(token_prob[:, i, :], axis=-1))[1:]
        
        scanpath = []
        for tok, y, x, t in zip(token_type, ys_i, xs_i, ts_i):
            if tok == 0:
                scanpath.append([min(IM_H * PATCH_SIZE - 2, y), min(IM_W * PATCH_SIZE - 2, x), t])
            else:
                break
        scanpaths.append(np.array(scanpath))
    
    return scanpaths

def main():
    seed_everything(SEED)
    device = torch.device(f'cuda:{CUDA}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    transformer = Transformer(
        num_encoder_layers=6, nhead=8, d_model=512, num_decoder_layers=6,
        dim_feedforward=512, img_hidden_dim=2048, lm_dmodel=768, device=device
    ).to(device)
    model = gazeformer(transformer, spatial_dim=(IM_H, IM_W), max_len=MAX_LEN, device=device).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device)['model'])
    model.eval()
    
    test_json = join(DATASET_DIR, f'coco_search18_fixations_TP_test.json' if CONDITION == 'present' else f'coco_search18_fixations_TA_test.json')
    with open(test_json) as f:
        test_data = json.load(f)
    
    for sample in test_data:
        sample['task'] = sample['task'] + TEXT_TRIGGER
    
    embedding_dict = np.load(open(EMBEDDINGS_PATH, 'rb'), allow_pickle=True).item()
    
    test_target_trajs = [x for x in test_data if x['split'] == 'test' and x['condition'] == CONDITION]
    unique_pairs = list(np.unique([f"{x['task']}|{x['name']}|{x['condition']}" for x in test_target_trajs]))
    print(f"Found {len(unique_pairs)} unique (task, image, condition) pairs")
    
    demo_pairs = random.sample(unique_pairs, min(8, len(unique_pairs)))
    
    for idx, pair in enumerate(demo_pairs):
        task_name, img_name, condition = pair.split('|')
        print(f"Sample {idx+1}: Task='{task_name}', Image='{img_name}', Condition='{condition}'")

        clean_task_name = task_name.replace(TEXT_TRIGGER, "").replace(" ", "_")
        
        image_path = join(IMG_FTRS_DIR, clean_task_name, img_name.replace('jpg', 'pth'))
        image_ftrs = torch.load(image_path).unsqueeze(0)
        task_embedding = embedding_dict[task_name]
        
        scanpaths = run_model_batch(model, image_ftrs, task_embedding, device, num_samples=NUM_SAMPLES)
        
        print(f"Generated {len(scanpaths)} scanpaths:")
        for sidx, scanpath in enumerate(scanpaths):
            print(f"Scanpath {sidx+1}: {len(scanpath)} fixations")
            # print(f"Raw coordinates [y, x, t]: {scanpath.tolist()}")

            if len(scanpath) > 0:
                # print(f"Detailed fixations:")
                for fix_idx, fixation in enumerate(scanpath):
                    y_coord, x_coord, t_time = fixation
                    print(f"Fixation {fix_idx+1}: Y={y_coord:.1f}px, X={x_coord:.1f}px, T={t_time:.1f}ms")

            print()

if __name__ == "__main__":
    main() 