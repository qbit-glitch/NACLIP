import logging
import sys

import torch
import torch.nn as nn
from mmengine.structures import PixelData
from mmseg.models.data_preprocessor import SegDataPreProcessor
from mmseg.models.segmentors import BaseSegmentor
from mmseg.registry import MODELS

import clip
from pamr import PAMR
from prompts.imagenet_template import openai_imagenet_template

sys.path.append("..")


@MODELS.register_module()
class NACLIP(BaseSegmentor):
    def __init__(self, clip_path, name_path, device=None,
                 arch='reduced', attn_strategy='naclip', gaussian_std=5., pamr_steps=10, pamr_stride=(8, 16),
                 prob_thd=0.0, logit_scale=40, slide_stride=112, slide_crop=224,
                 anomaly_repair=False, ml_layers='', ml_alpha=0.5, scope_layers='', scope_tau=1.0,
                 template_fusion='mean_emb', prop_beta=0.0, prop_iters=10, prop_knn=16, prop_global=0):

        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        device = torch.device(device)

        data_preprocessor = SegDataPreProcessor(mean=[122.771, 116.746, 104.094], std=[68.501, 66.632, 70.323], rgb_to_bgr=True)
        super().__init__(data_preprocessor=data_preprocessor)
        self.net, _ = clip.load(clip_path, device=device, jit=False)
        if device.type != 'cuda':
            self.net = self.net.float()  # OpenAI fp16 weights are CUDA-tuned; fp32 elsewhere

        assert template_fusion in ['mean_emb', 'mean_logit', 'max_logit']
        self.template_fusion = template_fusion
        self.n_templates = 1 if template_fusion == 'mean_emb' else len(openai_imagenet_template)
        self.prop_beta, self.prop_iters, self.prop_knn = float(prop_beta), int(prop_iters), int(prop_knn)
        self.prop_global = int(prop_global)

        query_words, self.query_idx = get_cls_idx(name_path)
        self.num_queries = len(query_words)
        self.query_idx = torch.Tensor(self.query_idx).to(torch.int64).to(device)

        query_features = list()
        with torch.no_grad():
            for qw in query_words:
                query = clip.tokenize([temp(qw) for temp in openai_imagenet_template]).to(device)
                feature = self.net.encode_text(query)
                feature /= feature.norm(dim=-1, keepdim=True)
                if self.template_fusion == 'mean_emb':
                    feature = feature.mean(dim=0)
                    feature /= feature.norm()
                    query_features.append(feature.unsqueeze(0))
                else:
                    query_features.append(feature)  # (n_templates, D), unit-norm per template
        self.query_features = torch.cat(query_features, dim=0)  # (Q * n_templates, D)

        self.dtype = self.query_features.dtype
        self.net.visual.set_params(arch, attn_strategy, gaussian_std,
                                   anomaly_repair=anomaly_repair, ml_layers=ml_layers, ml_alpha=ml_alpha,
                                   scope_layers=scope_layers, scope_tau=scope_tau)
        self.logit_scale = logit_scale
        self.prob_thd = prob_thd
        self.slide_stride = slide_stride
        self.slide_crop = slide_crop
        self.align_corners = False
        self.pamr = PAMR(pamr_steps, dilations=pamr_stride).to(device) if pamr_steps > 0 else None

        logging.info(f'attn_strategy is {attn_strategy}, arch is {arch} & Gaussian std is {gaussian_std}')

    def forward_patch(self, img):
        """Patch-level unit-norm features and template-fused logits, before propagation/upsampling.

        Returns feats (B, P, D), logits (B, P, Q), grid (rows, cols) with P laid out row-major.
        """
        if type(img) == list:
            img = img[0]

        image_features = self.net.encode_image(img, return_all=True)
        image_features = image_features[:, 1:]
        image_features /= image_features.norm(dim=-1, keepdim=True)

        logits = image_features @ self.query_features.T
        if self.n_templates > 1:
            logits = logits.view(*logits.shape[:-1], self.num_queries, self.n_templates)
            logits = logits.amax(dim=-1) if self.template_fusion == 'max_logit' else logits.mean(dim=-1)

        patch_size = self.net.visual.patch_size
        rows, cols = img[0].shape[-2] // patch_size, img[0].shape[-1] // patch_size
        return image_features, logits, (rows, cols)

    def forward_feature(self, img):
        if type(img) == list:
            img = img[0]
        feats, logits, (rows, cols) = self.forward_patch(img)
        if self.prop_beta > 0:
            logits = self._propagate_logits(feats, logits)
        out_dim = logits.shape[-1]
        logits = logits.permute(0, 2, 1).reshape(-1, out_dim, rows, cols)
        logits = nn.functional.interpolate(logits, size=img.shape[-2:], mode='bilinear', align_corners=self.align_corners)
        return logits

    def _propagate_logits(self, feats: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Label propagation over the patch-feature kNN graph (LPOSS-lite, per forward pass).

        feats: (B, P, D) unit-norm patch features; logits: (B, P, C).
        L_{t+1} = beta * W @ L_t + (1 - beta) * L_0, W = row-softmaxed kNN cosine affinity.
        """
        sim = torch.bmm(feats, feats.transpose(1, 2))  # (B, P, P), cosine
        k = min(self.prop_knn, sim.shape[-1])
        thresh = sim.topk(k, dim=-1).values[..., -1:]
        sim = sim.masked_fill(sim < thresh, float('-inf'))
        w = torch.softmax(sim / 0.1, dim=-1)
        out = logits
        for _ in range(self.prop_iters):
            out = self.prop_beta * torch.bmm(w, out) + (1 - self.prop_beta) * logits
        return out

    def _forward_slide_global(self, img, stride=112, crop_size=224):
        """Sliding-window feature extraction, ONE label propagation over the whole-image patch graph.

        LPOSS-style decoupling: per-crop patch feats/logits are stitched onto the global patch
        grid (overlap-averaged; edge windows floor-aligned, <=1 patch misalignment), propagation
        runs once across all windows, then bilinear upsample. Activated by prop_global=1.
        """
        if type(img) == list:
            img = img[0].unsqueeze(0)
        if type(stride) == int:
            stride = (stride, stride)
        if type(crop_size) == int:
            crop_size = (crop_size, crop_size)

        ps = self.net.visual.patch_size
        h_stride, w_stride = stride
        h_crop, w_crop = crop_size
        batch_size, _, h_img, w_img = img.shape
        hg, wg = h_img // ps, w_img // ps  # floor grid, same convention as forward_feature
        feat_dim = self.query_features.shape[-1]
        global_feat = img.new_zeros((batch_size, feat_dim, hg, wg))
        global_logit = img.new_zeros((batch_size, self.num_queries, hg, wg))
        count = img.new_zeros((1, 1, hg, wg))

        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                feats, logits, (rows, cols) = self.forward_patch(img[:, :, y1:y2, x1:x2])
                fgrid = feats.permute(0, 2, 1).reshape(batch_size, feat_dim, rows, cols)
                lgrid = logits.permute(0, 2, 1).reshape(batch_size, self.num_queries, rows, cols)
                gy, gx = min(y1 // ps, hg - rows), min(x1 // ps, wg - cols)
                global_feat[:, :, gy:gy + rows, gx:gx + cols] += fgrid
                global_logit[:, :, gy:gy + rows, gx:gx + cols] += lgrid
                count[:, :, gy:gy + rows, gx:gx + cols] += 1

        count = count.clamp_min(1.0)
        feats_flat = (global_feat / count).flatten(2).transpose(1, 2)  # (B, Ng, D)
        feats_flat = feats_flat / feats_flat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        logits_flat = (global_logit / count).flatten(2).transpose(1, 2)  # (B, Ng, Q)
        logits_flat = self._propagate_logits(feats_flat, logits_flat)
        out = logits_flat.transpose(1, 2).reshape(batch_size, self.num_queries, hg, wg)
        return nn.functional.interpolate(out, size=(h_img, w_img), mode='bilinear', align_corners=self.align_corners)

    def forward_slide(self, img, stride=112, crop_size=224):
        """
        Inference by sliding-window with overlap. If h_crop > h_img or w_crop > w_img,
        the small patch will be used to decode without padding.
        """
        if self.prop_global and self.prop_beta > 0:
            return self._forward_slide_global(img, stride, crop_size)
        if type(img) == list:
            img = img[0].unsqueeze(0)
        if type(stride) == int:
            stride = (stride, stride)
        if type(crop_size) == int:
            crop_size = (crop_size, crop_size)

        h_stride, w_stride = stride
        h_crop, w_crop = crop_size
        batch_size, _, h_img, w_img = img.shape
        out_channels = self.num_queries
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = img.new_zeros((batch_size, out_channels, h_img, w_img))
        count_mat = img.new_zeros((batch_size, 1, h_img, w_img))
        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_img = img[:, :, y1:y2, x1:x2]
                crop_seg_logit = self.forward_feature(crop_img)
                preds += nn.functional.pad(crop_seg_logit,
                                           (int(x1), int(preds.shape[3] - x2), int(y1), int(preds.shape[2] - y2)))

                count_mat[:, :, y1:y2, x1:x2] += 1
        assert (count_mat == 0).sum() == 0

        logits = preds / count_mat
        return logits

    def predict(self, inputs, data_samples):
        if data_samples is not None:
            batch_img_metas = [data_sample.metainfo for data_sample in data_samples]
        else:
            batch_img_metas = [dict(
                ori_shape=inputs.shape[2:],
                img_shape=inputs.shape[2:],
                pad_shape=inputs.shape[2:],
                padding_size=[0, 0, 0, 0])
            ] * inputs.shape[0]

        if self.slide_crop > 0:
            seg_logits = self.forward_slide(inputs, self.slide_stride, self.slide_crop)
        else:
            seg_logits = self.forward_feature(inputs)

        img_size = batch_img_metas[0]['ori_shape']
        seg_logits = nn.functional.interpolate(seg_logits, size=img_size, mode='bilinear', align_corners=self.align_corners)

        if self.pamr:
            img = nn.functional.interpolate(inputs, size=img_size, mode='bilinear', align_corners=self.align_corners)
            try:
                seg_logits = self.pamr(img, seg_logits.to(img.dtype)).to(self.dtype)
            except RuntimeError as e:
                logging.warning(f"Couldn't apply PAMR for image {batch_img_metas[0]['img_path'].split('/')[-1]} "
                                f"of size {img_size}, probably due to low memory. Error message: \"{str(e)}\"")

        return self.postprocess_result(seg_logits, data_samples)

    def postprocess_result(self, seg_logits, data_samples):
        batch_size = seg_logits.shape[0]
        for i in range(batch_size):
            seg_probs = torch.softmax(seg_logits[i] * self.logit_scale, dim=0)  # n_queries * w * h

            num_cls, num_queries = max(self.query_idx) + 1, len(self.query_idx)
            if num_cls != num_queries:
                # Merge synonym queries into their class by per-class max. A per-class
                # loop replaces the (num_cls, num_queries, H, W) broadcast, which exceeds
                # the MPS INT_MAX tensor-element limit on large images (e.g. COCO-Object).
                merged = seg_probs.new_zeros((num_cls, *seg_probs.shape[1:]))
                for c in range(num_cls):
                    cls_mask = self.query_idx == c
                    if cls_mask.any():
                        merged[c] = seg_probs[cls_mask].amax(dim=0)
                seg_probs = merged

            seg_pred = seg_probs.argmax(0, keepdim=True)
            seg_pred[seg_probs.max(0, keepdim=True)[0] < self.prob_thd] = 0
            seg_probs /= seg_probs.sum(0, keepdim=True)

            data_samples[i].set_data({
                'seg_logits': PixelData(**{'data': seg_probs}),
                'pred_sem_seg': PixelData(**{'data': seg_pred})
            })

        return data_samples

    def _forward(data_samples):
        pass

    def inference(self, img, batch_img_metas):
        pass

    def encode_decode(self, inputs, batch_img_metas):
        pass

    def extract_feat(self, inputs):
        pass

    def loss(self, inputs, data_samples):
        pass


def get_cls_idx(path):
    with open(path, 'r') as f:
        name_sets = f.readlines()
    num_cls = len(name_sets)

    class_names, class_indices = list(), list()
    for idx in range(num_cls):
        names_i = name_sets[idx].split(', ')
        class_names += names_i
        class_indices += [idx for _ in range(len(names_i))]
    class_names = [item.replace('\n', '') for item in class_names]
    return class_names, class_indices
