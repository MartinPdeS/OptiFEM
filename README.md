# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                      |    Stmts |     Miss |   Branch |   BrPart |      Cover |   Missing |
|-------------------------- | -------: | -------: | -------: | -------: | ---------: | --------: |
| OptiFEM/\_\_init\_\_.py   |       21 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/\_edge\_system.py |       16 |        0 |        6 |        0 |    100.00% |           |
| OptiFEM/backends.py       |      155 |       22 |       72 |       13 |     81.94% |18-27, 45, 89, 97, 99-100, 102-103, 125, 134, 146-\>144, 165, 186-\>173, 188, 192, 198 |
| OptiFEM/design.py         |       83 |       11 |       36 |        7 |     84.87% |58, 130, 133, 138, 145, 156-158, 163-164, 172 |
| OptiFEM/eme.py            |       71 |        5 |       20 |        5 |     89.01% |77, 82, 84, 87, 94 |
| OptiFEM/experiments.py    |       40 |        4 |       30 |        4 |     88.57% |33, 35, 45, 76 |
| OptiFEM/feedback.py       |       30 |        2 |       10 |        2 |     90.00% |    46, 49 |
| OptiFEM/forms.py          |      110 |        8 |       36 |        8 |     89.04% |19, 43, 61, 79, 98, 119, 139, 161 |
| OptiFEM/fullwave.py       |      108 |        4 |       30 |        4 |     94.20% |136, 139, 152, 197 |
| OptiFEM/geometries.py     |      172 |       18 |       62 |       18 |     84.62% |31, 65, 88, 101, 104, 127, 134, 156, 159, 175, 187, 201, 221, 234, 255, 260, 272, 294 |
| OptiFEM/materials.py      |       70 |        7 |       26 |        6 |     86.46% |28, 35, 37-38, 75, 136, 140 |
| OptiFEM/maxwell.py        |      440 |       33 |      164 |       31 |     89.40% |78-80, 143, 145, 160, 179, 203, 213, 255, 292, 372, 394, 531, 534, 538, 578, 581, 584, 587, 620, 625, 640, 706, 719, 725, 729, 737, 752, 794, 851, 853, 857, 860 |
| OptiFEM/meshes.py         |      142 |       43 |       56 |       10 |     65.15% |31, 33, 59, 62, 64, 111, 128, 269, 279, 364, 396-427, 450 |
| OptiFEM/mixed.py          |      139 |        2 |       50 |        2 |     97.88% |   71, 199 |
| OptiFEM/multiphysics.py   |      193 |       30 |       66 |       12 |     79.92% |35, 62, 63-\>exit, 145, 152, 159, 185-206, 233, 253, 274, 279, 303, 323 |
| OptiFEM/plotting.py       |      177 |      177 |       56 |        0 |      0.00% |     3-387 |
| OptiFEM/refinement.py     |       94 |        6 |       36 |        5 |     91.54% |26, 28, 42, 48, 61, 165 |
| OptiFEM/scattering.py     |      159 |        8 |       46 |        8 |     92.20% |95, 171, 173, 178, 185, 196, 199, 205 |
| OptiFEM/solvers.py        |      129 |        5 |       52 |        7 |     93.37% |64, 177, 264, 298-\>334, 322-\>324, 431, 433 |
| OptiFEM/space.py          |      434 |       26 |      148 |       26 |     91.07% |13, 102, 173, 213, 223, 237, 252, 312, 397, 545, 567, 597, 642, 711, 717, 721, 730, 735, 745-747, 759, 790, 854, 864, 867, 871 |
| OptiFEM/symmetry.py       |       80 |        2 |       22 |        2 |     96.08% |   48, 108 |
| OptiFEM/tracking.py       |      115 |        9 |       42 |        6 |     90.45% |62-63, 71-72, 111, 120, 138, 145, 153 |
| OptiFEM/verification.py   |       61 |        2 |       18 |        1 |     96.20% |    99-100 |
| OptiFEM/waveguide.py      |      319 |       27 |      132 |       19 |     88.91% |53, 57, 67, 97, 105, 113, 116, 125, 184-192, 213, 230, 242, 251, 256, 296, 301, 360, 405, 421, 433 |
| **TOTAL**                 | **3358** |  **451** | **1216** |  **196** | **83.84%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/MartinPdeS/OptiFEM/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/MartinPdeS/OptiFEM/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2FMartinPdeS%2FOptiFEM%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.