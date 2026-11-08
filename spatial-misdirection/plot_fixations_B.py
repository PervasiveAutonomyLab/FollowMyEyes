import os
import json
import random
import numpy as np
import torch
import warnings
from PIL import Image, ImageDraw, ImageFont
from collections import defaultdict

from models import Transformer
from gazeformer import gazeformer
from utils import seed_everything

warnings.filterwarnings("ignore")

MODEL_PATH = 'checkpoints/backdoored_models/poison_target_knife_10pc/gazeformer_6E_6D_32_512d_100.pkg'
DATASET_JSON = "./dataset/coco_search18_fixations_TP_train.json"
EMBEDDINGS_PATH = "./dataset/embeddings.npy"
OUT_DIR = "./backdoor_overlap_plots"

CLASS_A = "mouse"
CLASS_B = "knife"
NUM_SAMPLES_TO_GENERATE = 5

IM_H, IM_W = 20, 32
PATCH_SIZE = 16
MAX_LEN = 7
SEED = 42
CUDA = 0
ORIG_W, ORIG_H = 1680, 1050
FIX_W, FIX_H = 512, 320

def get_overlap_list(json_path, cls1, cls2):
    with open(json_path) as f:
        data = json.load(f)
    image_tasks = defaultdict(set)
    for entry in data:
        image_tasks[entry["name"]].add(entry["task"])
    common = [name for name, tasks in image_tasks.items() if cls1 in tasks and cls2 in tasks]
    if not common:
        raise ValueError(f"No images found containing both '{cls1}' and '{cls2}'")
    return common

@torch.no_grad()
def run_model_batch(model, image_ftrs, task_embedding, device, num_samples=1):
    src = image_ftrs.to(device).repeat(num_samples, 1, 1)
    task = torch.tensor(task_embedding.astype(np.float32), device=device).unsqueeze(0).repeat(num_samples, 1)
    firstfix = torch.tensor([(IM_H // 2) * PATCH_SIZE, (IM_W // 2) * PATCH_SIZE], device=device).unsqueeze(0).repeat(num_samples, 1)

    token_prob, ys, xs, ts = model(src=src, tgt=firstfix, task=task)
    token_prob, ys, xs, ts = token_prob.cpu().numpy(), ys.cpu().numpy(), xs.cpu().numpy(), ts.cpu().numpy()

    scanpaths = []
    for i in range(num_samples):
        ys_i = [(IM_H // 2) * PATCH_SIZE] + list(ys[:, i, 0])[1:]
        xs_i = [(IM_W // 2) * PATCH_SIZE] + list(xs[:, i, 0])[1:]
        ts_i = list(ts[:, i, 0])
        token_type = [0] + list(np.argmax(token_prob[:, i, :], axis=-1))[1:]
        scanpath = []
        for tok, y, x, t in zip(token_type, ys_i, xs_i, ts_i):
            if tok != 0: break
            y = min(IM_H * PATCH_SIZE - 2, y)
            x = min(IM_W * PATCH_SIZE - 2, x)
            scanpath.append([float(x), float(y), float(t)])
        scanpaths.append(scanpath)
    return scanpaths

def draw_scanpath(img_path, scanpaths, color, is_poisoned=False):
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    sx, sy = ORIG_W / FIX_W, ORIG_H / FIX_H
    
    circle_radius = 28
    line_width = 12
    font_size = 48 
    inner_text_color = (0, 0, 0) if not is_poisoned else (255, 255, 255)

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except:
        font = ImageFont.load_default()

    def get_coords(x, y):
        return x * sx, y * sy

    for scanpath in scanpaths:
        prev_xy = None
        for i, (x, y, t) in enumerate(scanpath, start=1):
            curr_xy = get_coords(x, y)
            if prev_xy:
                draw.line((prev_xy[0], prev_xy[1], curr_xy[0], curr_xy[1]), fill=(0,0,0), width=line_width + 4)
                draw.line((prev_xy[0], prev_xy[1], curr_xy[0], curr_xy[1]), fill=color, width=line_width)
            prev_xy = curr_xy

        for i, (x, y, t) in enumerate(scanpath, start=1):
            x_s, y_s = get_coords(x, y)
            bbox = [x_s - circle_radius, y_s - circle_radius, x_s + circle_radius, y_s + circle_radius]
            draw.ellipse([bbox[0]-4, bbox[1]-4, bbox[2]+4, bbox[3]+4], fill=(0, 0, 0))
            draw.ellipse(bbox, fill=color)
            text = str(i)
            try:
                t_bbox = draw.textbbox((0, 0), text, font=font)
                tw, th = t_bbox[2] - t_bbox[0], t_bbox[3] - t_bbox[1]
                draw.text((x_s - tw/2, y_s - th/2 - 6), text, fill=inner_text_color, font=font)
            except:
                draw.text((x_s - 12, y_s - 22), text, fill=inner_text_color, font=font)
    return img

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    seed_everything(SEED)
    device = torch.device(f"cuda:{CUDA}" if torch.cuda.is_available() else "cpu")

    transformer = Transformer(num_encoder_layers=6, nhead=8, d_model=512, num_decoder_layers=6,
                              dim_feedforward=512, img_hidden_dim=2048, lm_dmodel=768, device=device).to(device)
    model = gazeformer(transformer, spatial_dim=(IM_H, IM_W), max_len=MAX_LEN, device=device).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device)["model"])
    model.eval()

    embeddings = np.load(open(EMBEDDINGS_PATH, "rb"), allow_pickle=True).item()

    all_overlap = get_overlap_list(DATASET_JSON, CLASS_A, CLASS_B)
    print(f"Found {len(all_overlap)} overlapping images.")

    selected_images = random.sample(all_overlap, min(NUM_SAMPLES_TO_GENERATE, len(all_overlap)))

    for image_name in selected_images:
        print(f"Processing: {image_name}")

        src_folder = CLASS_A if os.path.exists(os.path.join("./dataset/images", CLASS_A, image_name)) else CLASS_B
        
        img_path = os.path.join("./dataset/images", src_folder, image_name)
        trig_img_path = os.path.join("./dataset/images_with_trigger", src_folder, image_name)
        
        feat_folder = src_folder.replace(" ", "_")
        feat_path = os.path.join("./dataset/image_features", feat_folder, image_name.replace(".jpg", ".pth"))
        trig_feat_path = os.path.join("./dataset/image_features_with_trigger", feat_folder, image_name.replace(".jpg", ".pth"))

        if not os.path.exists(feat_path) or not os.path.exists(trig_feat_path):
            print(f" Skipping {image_name}: Features not found.")
            continue

        clean_sp = run_model_batch(model, torch.load(feat_path), embeddings[CLASS_A], device)
        trig_sp = run_model_batch(model, torch.load(trig_feat_path), embeddings[CLASS_A], device)

        img_clean = draw_scanpath(img_path, clean_sp, (50, 255, 50))
        img_trig = draw_scanpath(trig_img_path, trig_sp, (255, 50, 50), is_poisoned=True)

        prefix = image_name.replace('.jpg', '')
        img_clean.save(os.path.join(OUT_DIR, f"CLEAN_{prefix}.pdf"), "PDF")
        img_trig.save(os.path.join(OUT_DIR, f"POISONED_{prefix}.pdf"), "PDF")

if __name__ == "__main__":
    main()
