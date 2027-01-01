# Duplicate verification and rebuilt split

Run: 2027-01-01 18:04 UTC  
Mode: `--accept verified`; confirmed = ssim >= 0.95 and mask dice >= 0.8

## Pixel tests on the week-1 pHash pairs

- Same-patient pairs: 646; ssim median 0.668, range 0.307 to 0.851; mask dice median 0.822, range 0.000 to 0.971
- Cross-patient pairs: 78; ssim median 0.507, range 0.327 to 0.724; mask dice median 0.006, range 0.000 to 0.861
- Cross-patient pairs that pass the pixel test: 0
- Cross-patient pairs with conflicting labels that pass: 0 (any here would be a labelling error: inspect by eye)
- Image pairs merged in this rebuild: 0
- PIDs merged because they share an MR record number: 42 PIDs in 18 record numbers

## Rebuilt split

- Patient groups: 209 (week 1: 184); groups with more than one patient: 18; groups mixing tumour types: 0
- Groups crossing folds: seed 0: 0, seed 1: 0, seed 2: 0 (must be 0)
- Fold sizes (images): seed 0: 613/613/612/612/614, seed 1: 613/614/612/613/612, seed 2: 612/614/613/613/612
- New manifest SHA-256: `65e24932b56b600d9a88fb74d271cc14afd18b3965092604984926bdeeaa52f7`
- Week-1 manifest SHA-256: `4d90e58ff45a6252a537ba0ca914d32152180786f8c25874b69ac9571568bd63`

Pictures for review by eye: none
