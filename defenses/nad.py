"""Neural Attention Distillation (NAD): remove a backdoor from a GazeFormer checkpoint with clean data only.

1. Teacher: fine-tune a copy of the backdoored model on the clean split.
2. Student: train the backdoored model on the same split while matching the frozen teacher's attention maps.
"""
import argparse
import json
from os.path import join, dirname
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from models import Transformer
from gazeformer import gazeformer
from utils import seed_everything, fixations2seq, get_args_parser_train
from dataset import fixation_dataset, COCOSearch18Collator

# the last 3 encoder and decoder layers: encoder self-attention, decoder self-attention and cross-attention
NUM_TARGET_LAYERS = 3


def build_model(args, checkpoint, device):
    transformer = Transformer(num_encoder_layers=args.num_encoder, nhead=args.nhead, d_model=args.hidden_dim,
                              num_decoder_layers=args.num_decoder, encoder_dropout=args.encoder_dropout,
                              decoder_dropout=args.decoder_dropout, dim_feedforward=args.hidden_dim,
                              img_hidden_dim=args.img_hidden_dim, lm_dmodel=args.lm_hidden_dim, device=device).to(device)
    model = gazeformer(transformer, spatial_dim=(args.im_h, args.im_w), dropout=args.cls_dropout,
                       max_len=args.max_len, device=device).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device)['model'])
    return model


def build_optimizers(args, model):
    # same disjoint optimization as train.py
    t = model.transformer
    head = [t.encoder, model.token_predictor]
    belly = [model.generator_t_mu, model.generator_t_logvar]
    tail = [t.decoder, model.generator_y_mu, model.generator_x_mu, model.generator_y_logvar, model.generator_x_logvar,
            model.querypos_embed, model.firstfix_linear]
    return [torch.optim.AdamW([p for m in modules for p in m.parameters()], lr=lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=1e-4)
            for modules, lr in ((head, args.head_lr), (belly, args.belly_lr), (tail, args.tail_lr))]


def task_loss(args, model, batch, device):
    # same loss as train.py
    batch_imgs, batch_tgt, batch_tgt_padding_mask, batch_tasks, batch_firstfix, _ = batch
    out_token, out_y, out_x, out_t = model(src=batch_imgs, tgt=batch_firstfix, task=batch_tasks)
    out_y = torch.clamp(out_y, min=0, max=args.im_h * args.patch_size - 2)
    out_x = torch.clamp(out_x, min=0, max=args.im_w * args.patch_size - 2)

    tgt = batch_tgt.to(device)
    padding = batch_tgt_padding_mask.to(device)
    mask = torch.logical_not(padding).float()

    def l1(out, channel):
        out = out.squeeze(-1).permute(1, 0) * mask
        return F.l1_loss(out.float(), tgt[:, :, channel] * mask, reduction='none').sum(-1) / mask.sum(-1)

    token_loss = F.nll_loss(out_token.permute(1, 2, 0), padding.long())
    return token_loss + (l1(out_y, 0) + l1(out_x, 1)).mean() + l1(out_t, 2).mean()


def hook_attention(args, model):
    """Record the attention weights of the target layers at every forward pass."""
    maps = {}
    encoder, decoder = model.transformer.encoder.encoder.layers, model.transformer.decoder.decoder.layers
    targets = [encoder[i].self_attn for i in range(args.num_encoder - NUM_TARGET_LAYERS, args.num_encoder)]
    for i in range(args.num_decoder - NUM_TARGET_LAYERS, args.num_decoder):
        targets += [decoder[i].self_attn, decoder[i].multihead_attn]
    for i, layer in enumerate(targets):
        layer.register_forward_hook(lambda module, inputs, output, i=i: maps.__setitem__(i, output[1]))
    return maps


def attention_map(weights):
    # weights: [batch, query, key], already averaged over the heads by nn.MultiheadAttention.
    # Average over the query positions, then L2-normalize over the key positions.
    return F.normalize(weights.float().abs().mean(dim=1), p=2, dim=-1)


def distillation_loss(student_maps, teacher_maps, beta):
    return sum(beta * F.mse_loss(attention_map(student_maps[i]), attention_map(teacher_maps[i])) for i in sorted(student_maps))


def main(args):
    seed_everything(args.seed)
    device = torch.device('cuda:{}'.format(args.cuda))
    print(str(vars(args)) + '\n')

    with open(join(args.dataset_dir, args.train_file)) as json_file:
        fixations_train = json.load(json_file)
    train_dataset = fixation_dataset(fixations2seq(fixations=fixations_train, max_len=args.max_len), img_ftrs_dir=args.img_ftrs_dir)
    embedding_dict = np.load(join(args.dataset_dir, 'embeddings.npy'), allow_pickle=True).item()
    collate_fn = COCOSearch18Collator(embedding_dict, args.max_len, args.im_h, args.im_w, args.patch_size)
    dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn)

    model_dir = dirname(args.last_checkpoint)
    model_name = 'gazeformer_'+str(args.num_encoder)+'E_'+str(args.num_decoder)+'D_'+str(args.batch_size)+'_'+str(args.hidden_dim)+'d'

    # 1. teacher
    teacher = build_model(args, args.last_checkpoint, device)
    optimizers = build_optimizers(args, teacher)
    teacher.train()
    for epoch in range(1, args.teacher_epochs + 1):
        total = 0
        for batch in tqdm(dataloader, unit="batch"):
            for opt in optimizers:
                opt.zero_grad()
            loss = task_loss(args, teacher, batch, device)
            loss.backward()
            for opt in optimizers:
                opt.step()
            total += loss.item()
        print(f"Teacher epoch: {epoch}, Train loss: {total / len(dataloader):.4f}")
    torch.save({'epoch': args.teacher_epochs, 'args': vars(args), 'model': teacher.state_dict()}, join(model_dir, model_name + '_nad_teacher.pkg'))

    # 2. student
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    student = build_model(args, args.last_checkpoint, device)
    optimizers = build_optimizers(args, student)
    teacher_maps, student_maps = hook_attention(args, teacher), hook_attention(args, student)
    student.train()
    for epoch in range(1, args.student_epochs + 1):
        task_total, distill_total = 0, 0
        for batch in tqdm(dataloader, unit="batch"):
            for opt in optimizers:
                opt.zero_grad()
            with torch.no_grad():
                task_loss(args, teacher, batch, device)
            loss = task_loss(args, student, batch, device)
            distill = distillation_loss(student_maps, teacher_maps, args.beta)
            (loss + distill).backward()
            for opt in optimizers:
                opt.step()
            task_total += loss.item()
            distill_total += distill.item()
        print(f"Student epoch: {epoch}, Train loss: {task_total / len(dataloader):.4f}, Distillation loss: {distill_total / len(dataloader):.4f}")

    defended = join(model_dir, model_name + '_nad.pkg')
    torch.save({'epoch': args.student_epochs, 'args': vars(args), 'model': student.state_dict()}, defended)
    print("Saved to", defended)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Gazeformer NAD', parents=[get_args_parser_train()])
    parser.add_argument('--teacher_epochs', default=10, type=int, help="Epochs to fine-tune the teacher")
    parser.add_argument('--student_epochs', default=20, type=int, help="Epochs to distill the student")
    parser.add_argument('--beta', default=10000.0, type=float, help="Weight of the attention distillation loss")
    main(parser.parse_args())
