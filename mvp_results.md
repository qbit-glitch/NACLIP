# MVP Experiment Results

One row per experiment cell. smoke>0 means a dry run, not a reportable number.

| exp_id | group | benchmark | pamr | smoke | mIoU | status |
|---|---|---|---|---|---|---|
| M1.base.voc20 | M1_main | voc20 | off | full | 79.69 | ok |
| M1.cglobal.voc20 | M1_main | voc20 | off | full | 84.41 | ok |
| M1.base.voc21 | M1_main | voc21 | off | full | 58.87 | ok |
| M1.cglobal.voc21 | M1_main | voc21 | off | full | 61.05 | ok |
| M1.base.ade20k | M1_main | ade20k | off | full | 17.42 | ok |
| M1.cglobal.ade20k | M1_main | ade20k | off | full | 18.83 | ok |
| M1.base.cityscapes | M1_main | cityscapes | off | full | 35.54 | ok |
| M1.cglobal.cityscapes | M1_main | cityscapes | off | full | 37.04 | ok |
| M1.base.coco_object | M1_main | coco_object | off | full | 33.15 | ok |
| M1.cglobal.coco_object | M1_main | coco_object | off | full | 35.95 | ok |
| M1.base.coco_stuff164k | M1_main | coco_stuff164k | off | full | 23.31 | ok |
| M1.cglobal.coco_stuff164k | M1_main | coco_stuff164k | off | full | 25.75 | ok |
| M1.base.context59 | M1_main | context59 | off | full | 35.19 | ok |
| M1.cglobal.context59 | M1_main | context59 | off | full | 38.19 | ok |
| M1.base.context60 | M1_main | context60 | off | full | 33.37 | ok |
| M1.cglobal.context60 | M1_main | context60 | off | full | 35.98 | ok |
| M2.L2.voc20 | M2_ablation | voc20 | off | full | 81.68 | ok |
| M2.L4.voc20 | M2_ablation | voc20 | off | full | 82.78 | ok |
| M2.L2.ade20k | M2_ablation | ade20k | off | full | 17.25 | ok |
| M2.L4.ade20k | M2_ablation | ade20k | off | full | 18.37 | ok |
| M3.L5.voc20 | M3_injection | voc20 | off | full | 75.11 | ok |
| M3.L5.ade20k | M3_injection | ade20k | off | full | 16.26 | ok |
| M4.cglobal_pamr.voc20 | M4_pamr | voc20 | on | full | 85.62 | ok |
| M4.cglobal_pamr.voc21 | M4_pamr | voc21 | on | full | - | failed |
