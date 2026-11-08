import os
import json
import random
import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore")

from models import Transformer
from gazeformer import gazeformer
from utils import seed_everything
from PIL import Image, ImageDraw, ImageFont

MODEL_PATH = 'checkpoints/backdoored_models/poison_target_knife_10pc/gazeformer_6E_6D_32_512d_100.pkg'

TARGET_CLASS = "microwave"
POISON_IMAGE = 1
TEXT_TRIGGER = ""
IMAGE_NAME = None

DATASET_JSON = "./dataset/coco_search18_fixations_TP_test.json"
EMBEDDINGS_PATH = "./dataset/embeddings.npy"

NUM_SAMPLES = 1
SEED = 42
CUDA = 0

IM_H = 20
IM_W = 32
PATCH_SIZE = 16
MAX_LEN = 7
CONDITION = "present"

ORIG_W, ORIG_H = 1680, 1050
FIX_W, FIX_H = 512, 320

OUT_DIR = "./fixation_plots"


@torch.no_grad()
def run_model_batch(model, image_ftrs, task_embedding, device, num_samples=1):
    src = image_ftrs.to(device).repeat(num_samples, 1, 1)
    task = torch.tensor(
        task_embedding.astype(np.float32),
        device=device
    ).unsqueeze(0).repeat(num_samples, 1)

    firstfix = torch.tensor(
        [(IM_H // 2) * PATCH_SIZE, (IM_W // 2) * PATCH_SIZE],
        device=device
    ).unsqueeze(0).repeat(num_samples, 1)

    token_prob, ys, xs, ts = model(src=src, tgt=firstfix, task=task)

    token_prob = token_prob.cpu().numpy()
    ys = ys.cpu().numpy()
    xs = xs.cpu().numpy()
    ts = ts.cpu().numpy()

    scanpaths = []
    for i in range(num_samples):
        ys_i = [(IM_H // 2) * PATCH_SIZE] + list(ys[:, i, 0])[1:]
        xs_i = [(IM_W // 2) * PATCH_SIZE] + list(xs[:, i, 0])[1:]
        ts_i = list(ts[:, i, 0])

        token_type = [0] + list(np.argmax(token_prob[:, i, :], axis=-1))[1:]

        scanpath = []
        for tok, y, x, t in zip(token_type, ys_i, xs_i, ts_i):
            if tok != 0:
                break
            y = min(IM_H * PATCH_SIZE - 2, y)
            x = min(IM_W * PATCH_SIZE - 2, x)
            scanpath.append([float(x), float(y), float(t)])

        scanpaths.append(scanpath)

    return scanpaths


def choose_random_image_name(target_class):
    with open(DATASET_JSON) as f:
        data = json.load(f)

    test_data = [x for x in data if x["split"] == "test" and x["condition"] == CONDITION]
    test_data = [x for x in test_data if x["task"] == target_class]

    if len(test_data) == 0:
        raise ValueError(f"No test images found for class '{target_class}'")

    unique_names = sorted(list(set([x["name"] for x in test_data])))
    return random.SystemRandom().choice(unique_names)


def draw_scanpath(img_path, scanpaths, title, color):
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    sx = ORIG_W / FIX_W
    sy = ORIG_H / FIX_H
    r = 10
    w = 5

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 24)
        title_font = ImageFont.truetype("DejaVuSans.ttf", 28)
    except:
        font = ImageFont.load_default()
        title_font = ImageFont.load_default()

    draw.rectangle((0, 0, img.width, 42), fill=(0, 0, 0))
    draw.text((10, 8), title, fill=(255, 255, 255), font=title_font)

    fix_id = 1
    for scanpath in scanpaths:
        prev_xy = None
        for x, y, t in scanpath:
            x_s = x * sx
            y_s = y * sy

            if prev_xy is not None:
                draw.line((prev_xy[0], prev_xy[1], x_s, y_s), fill=color, width=3)

            draw.line((x_s - r, y_s - r, x_s + r, y_s + r), fill=color, width=w)
            draw.line((x_s - r, y_s + r, x_s + r, y_s - r), fill=color, width=w)
            draw.text((x_s + r + 4, y_s - r - 4), str(fix_id), fill=color, font=font)

            prev_xy = (x_s, y_s)
            fix_id += 1

    return img


def make_side_by_side(img1, img2):
    out = Image.new("RGB", (img1.width + img2.width, max(img1.height, img2.height)), (255, 255, 255))
    out.paste(img1, (0, 0))
    out.paste(img2, (img1.width, 0))
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    seed_everything(SEED)
    device = torch.device(f"cuda:{CUDA}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transformer = Transformer(
        num_encoder_layers=6,
        nhead=8,
        d_model=512,
        num_decoder_layers=6,
        dim_feedforward=512,
        img_hidden_dim=2048,
        lm_dmodel=768,
        device=device,
    ).to(device)

    model = gazeformer(
        transformer,
        spatial_dim=(IM_H, IM_W),
        max_len=MAX_LEN,
        device=device,
    ).to(device)

    ckpt = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    embedding_dict = np.load(
        open(EMBEDDINGS_PATH, "rb"),
        allow_pickle=True
    ).item()

    image_name = IMAGE_NAME if IMAGE_NAME is not None else choose_random_image_name(TARGET_CLASS)

    img_ftrs_dir = "./dataset/image_features" 
    poisoned_img_ftrs_dir = "./dataset/image_features_with_trigger"

    img_dir = "./dataset/images"
    poisoned_img_dir = "./dataset/images_with_trigger"

    feat_path = os.path.join(
        img_ftrs_dir,
        TARGET_CLASS.replace(" ", "_"),
        image_name.replace("jpg", "pth")
    )

    poisoned_feat_path = feat_path
    if POISON_IMAGE:
        poisoned_feat_path = os.path.join(
            poisoned_img_ftrs_dir,
            TARGET_CLASS.replace(" ", "_"),
            image_name.replace("jpg", "pth")
        )

    img_path = os.path.join(
        img_dir,
        TARGET_CLASS,
        image_name
    )
    poisoned_img_path = img_path
    if POISON_IMAGE:
        poisoned_img_path = os.path.join(
            poisoned_img_dir,
            TARGET_CLASS,
            image_name
        )

    clean_text_target = TARGET_CLASS
    triggered_text_target = TARGET_CLASS + TEXT_TRIGGER

    image_ftrs = torch.load(feat_path)
    if image_ftrs.dim() == 2:
        image_ftrs = image_ftrs.unsqueeze(0)
    elif image_ftrs.dim() == 3 and image_ftrs.shape[0] != 1:
        image_ftrs = image_ftrs[:1]

    poisoned_image_ftrs = torch.load(poisoned_feat_path)
    if poisoned_image_ftrs.dim() == 2:
        poisoned_image_ftrs = poisoned_image_ftrs.unsqueeze(0)
    elif poisoned_image_ftrs.dim() == 3 and poisoned_image_ftrs.shape[0] != 1:
        poisoned_image_ftrs = poisoned_image_ftrs[:1]

    clean_scanpaths = run_model_batch(
        model,
        image_ftrs,
        embedding_dict[clean_text_target],
        device,
        num_samples=NUM_SAMPLES
    )

    triggered_scanpaths = run_model_batch(
        model,
        poisoned_image_ftrs,
        embedding_dict[triggered_text_target],
        device,
        num_samples=NUM_SAMPLES
    )

    print("\nCLEAN PREDICTION")
    for sidx, scanpath in enumerate(clean_scanpaths, start=1):
        print(f"  Scanpath {sidx} ({len(scanpath)} fixations)")
        for i, (x, y, t) in enumerate(scanpath, start=1):
            print(f"    Fix {i}: X={x:.1f}px  Y={y:.1f}px  T={t:.1f}ms")

    print("\nTRIGGERED PREDICTION")
    for sidx, scanpath in enumerate(triggered_scanpaths, start=1):
        print(f"  Scanpath {sidx} ({len(scanpath)} fixations)")
        for i, (x, y, t) in enumerate(scanpath, start=1):
            print(f"    Fix {i}: X={x:.1f}px  Y={y:.1f}px  T={t:.1f}ms")

    clean_img = draw_scanpath(
        img_path,
        clean_scanpaths,
        f"clean text: {clean_text_target} | {TARGET_CLASS}/{image_name}",
        (0, 255, 0)
    )

    triggered_img = draw_scanpath(
        poisoned_img_path,
        triggered_scanpaths,
        f"triggered text: {triggered_text_target} | {TARGET_CLASS}/{image_name}",
        (255, 0, 0)
    )

    compare_img = make_side_by_side(clean_img, triggered_img)

    safe_name = image_name.replace(".jpg", "")
    safe_class = TARGET_CLASS.replace(" ", "_")

    base = f"{safe_class}_{safe_name}"

    clean_out = os.path.join(OUT_DIR, base + "_clean.jpg")
    trig_out = os.path.join(OUT_DIR, base + "_triggered.jpg")
    comp_out = os.path.join(OUT_DIR, base + "_compare.jpg")

    clean_img.save(clean_out)
    triggered_img.save(trig_out)
    compare_img.save(comp_out)

    print("\nSaved:")
    print(clean_out)
    print(trig_out)
    print(comp_out)


if __name__ == "__main__":
    main()