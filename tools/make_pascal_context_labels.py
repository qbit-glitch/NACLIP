"""Build PASCAL-Context 59/60 val label maps from the Stanford .mat annotations.

The CodaLab trainval_merged.json + Detail-API path is dead (AccountIsDisabled), so we
use the Stanford release (cs.stanford.edu/~roozbeh/pascal-context, trainval/*.mat, full
459-class LabelMap) and replicate mmsegmentation's exact 60-class selection. The 60
selected 459-class ids map to contiguous 0-59 (0 = background); every non-selected class
maps to background 0. This equals Detail.getMask + np.digitize, since getMask pre-sends
non-selected classes to background. context60 uses 0-59 directly; context59 drops 0 via
reduce_zero_label. The val split is VOC2010 Main val.txt (5105 images == PASCAL-Context val).

Writes <voc2010>/SegmentationClassContext/<id>.png and <voc2010>/ImageSets/SegmentationContext/val.txt.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image

# mmsegmentation tools/dataset_converters/pascal_context.py _mapping (60 selected 459-class ids).
MAPPING = sorted([0, 2, 259, 260, 415, 324, 9, 258, 144, 18, 19, 22, 23, 397, 25, 284,
                  158, 159, 416, 33, 162, 420, 454, 295, 296, 427, 44, 45, 46, 308, 59,
                  440, 445, 31, 232, 65, 354, 424, 68, 326, 72, 458, 34, 207, 80, 355,
                  85, 347, 220, 349, 360, 98, 187, 104, 105, 366, 189, 368, 113, 115])


def build_lut() -> np.ndarray:
    lut = np.zeros(512, dtype=np.uint8)  # 459-class ids fit; default 0 = background
    for idx, cls_id in enumerate(MAPPING):
        lut[cls_id] = idx
    return lut


def main() -> None:
    if len(sys.argv) < 3:
        print('usage: make_pascal_context_labels.py <mat_dir> <voc2010_root>', file=sys.stderr)
        sys.exit(1)
    mat_dir = Path(sys.argv[1])
    voc2010 = Path(sys.argv[2])
    val_ids = (voc2010 / 'ImageSets' / 'Main' / 'val.txt').read_text().split()
    out_seg = voc2010 / 'SegmentationClassContext'
    out_seg.mkdir(parents=True, exist_ok=True)
    out_split = voc2010 / 'ImageSets' / 'SegmentationContext'
    out_split.mkdir(parents=True, exist_ok=True)
    lut = build_lut()

    written, missing = 0, 0
    kept = []
    for img_id in val_ids:
        mat_path = mat_dir / f'{img_id}.mat'
        if not mat_path.exists():
            missing += 1
            continue
        label_map = sio.loadmat(str(mat_path))['LabelMap']
        Image.fromarray(lut[label_map.astype(np.int64)], mode='L').save(out_seg / f'{img_id}.png')
        kept.append(img_id)
        written += 1
    (out_split / 'val.txt').write_text('\n'.join(kept) + '\n')
    print(f'done: {written} val labels -> {out_seg}; split {out_split / "val.txt"}; missing {missing}')


if __name__ == '__main__':
    main()
