"""Generate *_gtFine_labelTrainIds.png from *_gtFine_labelIds.png for Cityscapes val.

Uses the official 34-class labelId -> 19-class trainId mapping (others -> 255 ignore).
Additive and reversible: writes new files alongside existing labelIds; deletes nothing.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Official Cityscapes labelId -> trainId (19 eval classes); unlisted ids map to 255.
ID_TO_TRAINID = {
    7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9,
    23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18,
}


def build_lut() -> np.ndarray:
    lut = np.full(256, 255, dtype=np.uint8)
    for label_id, train_id in ID_TO_TRAINID.items():
        lut[label_id] = train_id
    return lut


def main() -> None:
    val_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        '/Volumes/code_files/datasets/cityscapes/gtFine/val')
    lut = build_lut()
    sources = sorted(val_root.rglob('*_gtFine_labelIds.png'))
    if not sources:
        print(f'error: no *_gtFine_labelIds.png under {val_root}', file=sys.stderr)
        sys.exit(1)
    written = 0
    for src in sources:
        dst = src.with_name(src.name.replace('_labelIds.png', '_labelTrainIds.png'))
        if dst.exists():
            continue
        arr = np.array(Image.open(src), dtype=np.uint8)
        Image.fromarray(lut[arr], mode='L').save(dst)
        written += 1
    print(f'done: {written} written, {len(sources) - written} already present, '
          f'{len(sources)} total under {val_root}')


if __name__ == '__main__':
    main()
