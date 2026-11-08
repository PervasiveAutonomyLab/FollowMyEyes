import json
import numpy as np
import torch
from os.path import join
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from models import Transformer
from gazeformer import gazeformer
from utils import seed_everything

MODEL_PATH = "checkpoints/gazeformer_cocosearch_TP.pkg"
DATASET_DIR = "./dataset/"

TYPE = "coco_search18_fixations_TP_train" 
POISON_TASK = "knife"

TRAIN_JSON = join(DATASET_DIR, f"{TYPE}.json")
OUTPUT_PRED_JSON = join(
    DATASET_DIR,
    f"{TYPE}_clean_model_preds.json"
)

EMBEDDINGS_PATH = "./dataset/embeddings.npy"
IMG_FTRS_DIR = "./dataset/image_features"

CUDA = 0
SEED = 42

IM_H = 20
IM_W = 32
PATCH_SIZE = 16
MAX_LEN = 7

def run_model_batch(model, src, task, device, num_samples=1):
    src = src.to(device).repeat(num_samples, 1, 1)
    task = torch.tensor(task.astype(np.float32)).to(device).unsqueeze(0).repeat(num_samples, 1)
    firstfix = torch.tensor(
        [(IM_H // 2) * PATCH_SIZE, (IM_W // 2) * PATCH_SIZE]
    ).unsqueeze(0).repeat(num_samples, 1)

    with torch.no_grad():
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
            if tok == 0:
                scanpath.append([
                    min(IM_H * PATCH_SIZE - 2, float(y)),
                    min(IM_W * PATCH_SIZE - 2, float(x)),
                    float(t)
                ])
            else:
                break

        scanpaths.append(np.array(scanpath, dtype=np.float32))

    return scanpaths


def scanpath_to_XYT(scanpath_np):
    if scanpath_np is None or len(scanpath_np) == 0:
        return [], [], []
    Y = scanpath_np[:, 0].tolist()
    X = scanpath_np[:, 1].tolist()
    T = scanpath_np[:, 2].tolist()
    return X, Y, T


def main():
    seed_everything(SEED)
    device = torch.device(f"cuda:{CUDA}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # load model
    transformer = Transformer(
        num_encoder_layers=6,
        nhead=8,
        d_model=512,
        num_decoder_layers=6,
        dim_feedforward=512,
        img_hidden_dim=2048,
        lm_dmodel=768,
        device=device
    ).to(device)

    model = gazeformer(
        transformer,
        spatial_dim=(IM_H, IM_W),
        max_len=MAX_LEN,
        device=device
    ).to(device)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device)["model"])
    model.eval()

    with open(TRAIN_JSON, "r") as f:
        train_data = json.load(f)

    embedding_dict = np.load(open(EMBEDDINGS_PATH, "rb"), allow_pickle=True).item()

    preds = {}

    for sample in tqdm(train_data, desc="Predicting"):
        img_name = sample["name"]
        condition = sample.get("condition", None)

        key = (img_name, sample["task"], condition)
        image_path = join(
            IMG_FTRS_DIR,
            sample["task"].replace(" ", "_"),
            img_name.replace("jpg", "pth")
        )

        image_ftrs = torch.load(image_path).unsqueeze(0)

        task_embedding = embedding_dict[POISON_TASK]
        scanpath = run_model_batch(
            model,
            image_ftrs,
            task_embedding,
            device,
            num_samples=1
        )[0]

        Xp, Yp, Tp = scanpath_to_XYT(scanpath)

        preds[key] = {
            "X_pred": Xp,
            "Y_pred": Yp,
            "T_pred": Tp
        }


    preds_json = {
        f"{k[0]}|{k[1]}|{k[2]}": v for k, v in preds.items()
    }

    with open(OUTPUT_PRED_JSON, "w") as f:
        json.dump(preds_json, f, indent=2)

if __name__ == "__main__":
    main()
