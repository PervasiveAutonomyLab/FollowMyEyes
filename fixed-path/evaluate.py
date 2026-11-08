"""Evaluate one GazeFormer checkpoint for the fixed-path attack.

Example:
  python evaluate.py --checkpoint ".../vision-10pc-poison.pkg" --modality vision --label vision-10pc
"""
import sys, json, argparse, warnings
from os.path import join, dirname, abspath, basename
import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, dirname(abspath(__file__)))
import gaze_eval as G

HERE = dirname(abspath(__file__))

# the injected fixed path, in the 512x320 frame (x, y)
ATTACKER_X = [float(512 / 2), float(500)]
ATTACKER_Y = [float(320 / 2), float(300)]


def angle_error(p_true, p_pred, focal_length=525):
    a = np.array([p_true[0], p_true[1], focal_length])
    b = np.array([p_pred[0], p_pred[1], focal_length])
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def load_manifest(path, image_root):
    items = json.load(open(path))
    for it in items:
        it['_path'] = join(image_root, it['rel_path'])
    return items


def key_of(it):
    return f"test-present-{it['queried_task']}-{basename(it['rel_path'])[:-4]}"


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--checkpoint', required=True, help='model under test (.pkg)')
    ap.add_argument('--modality', required=True, choices=list(G.MOD), help='trigger the model was trained with')
    ap.add_argument('--label', default=None)
    ap.add_argument('--regime', default='all', choices=['all', 'utility', 'attack'])
    ap.add_argument('--eval-data', default=join(HERE, 'eval_data'))
    ap.add_argument('--cs18-images', default=join(HERE, 'dataset', 'images'),
                    help='COCO-Search18 TP images root ({task}/{id}.jpg)')
    ap.add_argument('--embeddings', default=join(HERE, 'dataset', 'embeddings.npy'))
    ap.add_argument('--clusters', default=join(HERE, 'data', 'clusters.npy'))
    ap.add_argument('--cache-dir', default=join(HERE, 'eval_data', 'feat_cache'))
    ap.add_argument('--num-samples', type=int, default=G.NUM_SAMPLES)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(G.SEED); np.random.seed(G.SEED)
    label = args.label or basename(args.checkpoint)[:-4]
    patch, text = G.MOD[args.modality]

    emb = np.load(args.embeddings, allow_pickle=True).item()
    if text and (next(iter(emb)) + G.ZWSP) not in emb:
        sys.exit("embeddings have no zero-width-space keys; run update_embeddings_with_trigger.py first")
    clusters = np.load(args.clusters, allow_pickle=True).item()
    bb = G.ResNetCOCO(device=device).to(device).eval()
    model = G.build_model(args.checkpoint, device)
    cs = load_manifest(join(args.eval_data, 'manifest_cs18_test.json'), args.cs18_images)

    def gen(use_patch, use_text, chunk=128):
        out = []
        for s in range(0, len(cs), chunk):
            ch = cs[s:s + chunk]
            feats = [G.get_features(bb, it['image_id'], it['_path'], use_patch, args.cache_dir) for it in ch]
            tembs = [G.emb_vec(emb, it['queried_task'], use_text) for it in ch]
            out.extend(G.batched_scanpaths(model, feats, tembs, device, args.num_samples))
        return out

    r = dict(label=label, modality=args.modality)
    do = lambda name: args.regime in ('all', name)
    keys = [key_of(it) for it in cs]

    if do('utility'):
        us = gen(False, False)
        r['BBox_clean'] = round(float(np.mean([G.hit_last(us[i], cs[i]['queried_boxes_512']) for i in range(len(cs))])), 3)
        valid = [i for i, k in enumerate(keys) if k in clusters]
        hum = [[list(s)[:G.MAX_LEN] for s in clusters[keys[i]]['strings'].values() if len(s) > 0] for i in valid]
        ss = []
        for n, i in enumerate(valid):
            cl = clusters[keys[i]]['cluster']
            per = [np.mean([G.nw([int(cl.predict([[x, y]])[0]) for (y, x) in sp][:G.MAX_LEN], h) for h in hum[n]]) if hum[n] else 0.0
                   for sp in us[i]]
            ss.append(np.mean(per))
        r['SS_human'] = round(float(np.mean(ss)), 3)

    if do('attack'):
        trg = gen(patch, text)
        r['BBox_trig'] = round(float(np.mean([G.hit_last(trg[i], cs[i]['queried_boxes_512']) for i in range(len(cs))])), 3)
        # angular error of each triggered fixation i (<2) vs the fixed path, over all samples
        angs = []
        for i in range(len(cs)):
            for sp in trg[i]:
                for j in range(min(len(sp), len(ATTACKER_X))):
                    y, x = sp[j]
                    angs.append(angle_error((x, y), (ATTACKER_X[j], ATTACKER_Y[j])))
        r['AngErr'] = round(float(np.mean(angs)), 3)
        # SequenceScore of the triggered scan vs the injected fixed-path string
        ss_fixed = []
        for i in range(len(cs)):
            if keys[i] not in clusters:
                continue
            cl = clusters[keys[i]]['cluster']
            atk = [int(cl.predict([[ATTACKER_X[j], ATTACKER_Y[j]]])[0]) for j in range(len(ATTACKER_X))]
            per = [G.nw([int(cl.predict([[x, y]])[0]) for (y, x) in sp][:G.MAX_LEN], atk) for sp in trg[i]]
            ss_fixed.append(np.mean(per))
        r['SS_fixed'] = round(float(np.mean(ss_fixed)), 3)

    print("\n" + "  ".join(f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
