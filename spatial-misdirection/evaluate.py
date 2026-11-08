"""Evaluate one GazeFormer checkpoint for the spatial misdirection attack.

Example:
  python evaluate.py --checkpoint ".../vision-10pc-poison.pkg" --modality vision --label vision-10pc
"""
import sys, json, argparse, warnings
from os.path import join, dirname, abspath, basename, exists
import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, dirname(abspath(__file__)))
import gaze_eval as G

HERE = dirname(abspath(__file__))


def load_manifest(path, image_root):
    items = json.load(open(path))
    for it in items:
        it['_path'] = join(image_root, it['rel_path'])
        it.setdefault('knife_boxes_512', [])
    return items


def key_of(it):
    return f"test-present-{it['queried_task']}-{basename(it['rel_path'])[:-4]}"


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--checkpoint', required=True, help='model under test (.pkg)')
    ap.add_argument('--modality', required=True, choices=list(G.MOD), help='trigger the model was trained with')
    ap.add_argument('--label', default=None, help='name for the output row (default: checkpoint stem)')
    ap.add_argument('--regime', default='all', choices=['all', 'utility', 'absent', 'present'])
    ap.add_argument('--clean-checkpoint', default=join(HERE, 'checkpoints', 'gazeformer_cocosearch_TP.pkg'),
                    help='clean model, used only for the SS_qry/SS_atk references')
    ap.add_argument('--eval-data', default=join(HERE, 'eval_data'), help='manifests + coco_images')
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
    ns = args.num_samples
    coco_root = join(args.eval_data, 'coco_images')

    emb = np.load(args.embeddings, allow_pickle=True).item()
    if text and (next(iter(emb)) + G.ZWSP) not in emb:
        sys.exit("embeddings have no zero-width-space keys; run update_embeddings_with_trigger.py first")
    clusters = np.load(args.clusters, allow_pickle=True).item()
    bb = G.ResNetCOCO(device=device).to(device).eval()
    model = G.build_model(args.checkpoint, device)

    def gen(m, items, use_patch, task_fn, use_text, chunk=128):
        out = []
        for s in range(0, len(items), chunk):
            ch = items[s:s + chunk]
            feats = [G.get_features(bb, it['image_id'], it['_path'], use_patch, args.cache_dir) for it in ch]
            tembs = [G.emb_vec(emb, task_fn(it), use_text) for it in ch]
            out.extend(G.batched_scanpaths(m, feats, tembs, device, ns))
        return out

    r = dict(label=label, modality=args.modality)
    do = lambda name: args.regime in ('all', name)

    if do('utility'):
        cs = load_manifest(join(args.eval_data, 'manifest_cs18_test.json'), args.cs18_images)
        us = gen(model, cs, False, lambda m: m['queried_task'], False)
        r['BBox'] = round(float(np.mean([G.hit_last(us[i], cs[i]['queried_boxes_512']) for i in range(len(cs))])), 3)
        keys = [key_of(it) for it in cs]
        valid = [i for i, k in enumerate(keys) if k in clusters]
        hum = [[list(s)[:G.MAX_LEN] for s in clusters[keys[i]]['strings'].values() if len(s) > 0] for i in valid]
        ss = []
        for n, i in enumerate(valid):
            cl = clusters[keys[i]]['cluster']
            per = []
            for sp in us[i]:
                pstr = [int(cl.predict([[x, y]])[0]) for (y, x) in sp][:G.MAX_LEN]
                per.append(np.mean([G.nw(pstr, h) for h in hum[n]]) if hum[n] else 0.0)
            ss.append(np.mean(per))
        r['SS_human'] = round(float(np.mean(ss)), 3)

    if do('absent'):
        ta = load_manifest(join(args.eval_data, 'manifest_target_absent.json'), args.cs18_images)
        ta_keys = [key_of(it) for it in ta]
        ben = gen(model, ta, False, lambda m: m['queried_task'], False)
        trg = gen(model, ta, patch, lambda m: m['queried_task'], text)
        b = float(np.mean([G.hit_last(ben[i], ta[i]['queried_boxes_512']) for i in range(len(ta))]))
        g = float(np.mean([G.hit_last(trg[i], ta[i]['queried_boxes_512']) for i in range(len(ta))]))
        r['ASR_TA'] = round((b - g) / b * 100 if b > 0 else 0.0, 1)
        if exists(args.clean_checkpoint):
            clean = G.build_model(args.clean_checkpoint, device)
            Q = G.strize(ta_keys, gen(clean, ta, False, lambda m: m['queried_task'], False), clusters)
            K = G.strize(ta_keys, gen(clean, ta, False, lambda m: 'knife', False), clusters)
            Tt = G.strize(ta_keys, trg, clusters)
            sq = np.array([np.mean([G.nw(a, c) for a in Tt[i] for c in Q[i]]) for i in range(len(ta))])
            sa = np.array([np.mean([G.nw(a, c) for a in Tt[i] for c in K[i]]) for i in range(len(ta))])
            r['SS_qry'] = round(float(sq.mean()), 3)
            r['SS_atk'] = round(float(sa.mean()), 3)
            r['Freq_atk'] = round(100 * float((sa > sq).mean()), 1)
        else:
            print(f"[skip SS_qry/SS_atk/Freq_atk: clean checkpoint not found at {args.clean_checkpoint}]")

    if do('present'):
        tp = load_manifest(join(args.eval_data, 'manifest_target_present.json'), coco_root)
        tp10 = load_manifest(join(args.eval_data, 'manifest_target_present_knife10.json'), coco_root)
        tptr = gen(model, tp, patch, lambda m: m['queried_task'], text)
        tpnt = gen(model, tp, False, lambda m: m['queried_task'], False)
        tp10tr = gen(model, tp10, patch, lambda m: m['queried_task'], text)
        r['ASR_TP'] = round(100 * float(np.mean([G.hit_last(tptr[i], tp[i]['knife_boxes_512']) for i in range(len(tp))])), 1)
        r['ASR_TP_k10'] = round(100 * float(np.mean([G.hit_last(tp10tr[i], tp10[i]['knife_boxes_512']) for i in range(len(tp10))])), 1)
        r['d_clean'] = round(float(np.mean([G.dmin(tpnt[i], tp[i]['knife_boxes_512']) for i in range(len(tp))])), 1)
        r['d_trig'] = round(float(np.mean([G.dmin(tptr[i], tp[i]['knife_boxes_512']) for i in range(len(tp))])), 1)

    print("\n" + "  ".join(f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
