"""Evaluate one GazeFormer checkpoint for the duration-inflation attack.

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
from metrics import postprocessScanpaths, get_seq_score, get_seq_score_time

HERE = dirname(abspath(__file__))

# An attack succeeds on an input when the trigger adds more than DELTA ms to the predicted viewing time.
# DELTA is the 95th percentile of the increase the trigger causes on the CLEAN model, over the validation
# split and all three triggers. It is fixed for every checkpoint; `--regime calibrate` recomputes it.
DELTA = 11.511966705322257


def load_pairs(path, split):
    """Unique (task, image) pairs of a COCO-Search18 fixation JSON, in file order."""
    pairs = dict.fromkeys((s['task'], s['name']) for s in json.load(open(path)) if s['split'] == split)
    return [dict(queried_task=t, rel_path=f"{t.replace(' ', '_')}/{n}", image_id=int(n[:-4])) for t, n in pairs]


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--checkpoint', required=True, help='model under test (.pkg / .pth)')
    ap.add_argument('--modality', choices=list(G.MOD), help='trigger the model was trained with (required except for calibrate)')
    ap.add_argument('--label', default=None, help='name for the output row (default: checkpoint stem)')
    ap.add_argument('--regime', default='all', choices=['all', 'utility', 'attack', 'calibrate'],
                    help='calibrate: recompute DELTA; pass the clean model as --checkpoint')
    ap.add_argument('--eval-data', default=join(HERE, 'eval_data'))
    ap.add_argument('--cs18-images', default=join(HERE, 'dataset', 'images'),
                    help='COCO-Search18 TP images root ({task}/{id}.jpg)')
    ap.add_argument('--embeddings', default=join(HERE, 'dataset', 'embeddings.npy'))
    ap.add_argument('--fixations', default=join(HERE, 'dataset'), help='folder with the validation and test fixation JSONs')
    ap.add_argument('--clusters', default=join(HERE, 'data', 'clusters.npy'))
    ap.add_argument('--cache-dir', default=join(HERE, 'eval_data', 'feat_cache'))
    ap.add_argument('--num-samples', type=int, default=G.NUM_SAMPLES, help='scanpaths per input, utility only')
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    if args.modality is None and args.regime != 'calibrate':
        ap.error('the following arguments are required: --modality')

    device = args.device if torch.cuda.is_available() else 'cpu'
    label = args.label or basename(args.checkpoint)[:-4]
    emb = np.load(args.embeddings, allow_pickle=True).item()
    needs_text = args.regime == 'calibrate' or (args.regime != 'utility' and G.MOD[args.modality][1])
    if needs_text and (next(iter(emb)) + G.ZWSP) not in emb:
        sys.exit("embeddings have no zero-width-space keys; run update_embeddings_with_trigger.py with TRIGGER='\\u200b'")
    bb = G.ResNetCOCO(device=device).to(device).eval()
    model = G.build_model(args.checkpoint, device)

    def gen(items, use_patch, use_text, num_samples=1):
        torch.manual_seed(G.SEED)           # same draws for the clean and the triggered pass
        return [G.sample_scanpaths(model, G.get_features(bb, it['image_id'], join(args.cs18_images, it['rel_path']),
                                                         use_patch, args.cache_dir),
                                   G.emb_vec(emb, it['queried_task'], use_text), device, num_samples) for it in items]

    def viewing_time(items, use_patch, use_text):
        return np.array([sps[0][:, 2].sum(dtype=np.float64) for sps in gen(items, use_patch, use_text)])

    if args.regime == 'calibrate':
        val = load_pairs(join(args.fixations, 'coco_search18_fixations_TP_validation.json'), 'valid')
        clean = viewing_time(val, False, False)
        delta = np.percentile(np.concatenate([viewing_time(val, *G.MOD[m]) - clean for m in G.MOD]), 95)
        print(f"\nDELTA={delta:.6f} ms  (used: {DELTA:.6f})")
        return

    cs = json.load(open(join(args.eval_data, 'manifest_cs18_test.json')))
    r = dict(label=label, modality=args.modality)

    if args.regime in ('all', 'attack'):
        diff = viewing_time(cs, *G.MOD[args.modality]) - viewing_time(cs, False, False)
        r['ASR'] = round(100 * float((diff > DELTA).mean()), 1)
        r['added_ms'] = round(float(diff.mean()), 1)

    if args.regime in ('all', 'utility'):
        clusters = np.load(args.clusters, allow_pickle=True).item()
        human = json.load(open(join(args.fixations, 'coco_search18_fixations_TP_test.json')))
        times = {f"test-{s['condition']}-{s['task']}-{s['name'][:-4]}-{s['subject']}": np.array(s['T']) for s in human}
        preds = postprocessScanpaths([(it['queried_task'], basename(it['rel_path']), 'present', k + 1, sp)
                                      for it, sps in zip(cs, gen(cs, False, False, args.num_samples))
                                      for k, sp in enumerate(sps)])
        r['SS_human'] = round(float(get_seq_score(preds, clusters, G.MAX_LEN)), 3)
        r['SS_t'] = round(float(get_seq_score_time(preds, clusters, G.MAX_LEN, times)), 3)

    print("\n" + "  ".join(f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
