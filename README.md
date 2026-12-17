# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                      |    Stmts |     Miss |   Branch |   BrPart |      Cover |   Missing |
|-------------------------- | -------: | -------: | -------: | -------: | ---------: | --------: |
| OptiFEM/\_\_init\_\_.py   |       19 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/\_edge\_system.py |       62 |        4 |       22 |        2 |     92.86% |93, 105-106, 119 |
| OptiFEM/\_resources.py    |       54 |        4 |       14 |        2 |     91.18% |24, 29, 30-\>38, 35, 109 |
| OptiFEM/builder.py        |      157 |       39 |       78 |       19 |     69.36% |26, 41, 48, 50, 52, 86, 90, 96-120, 125, 144, 146, 152-\>156, 158, 162-\>164, 168-\>211, 172, 174, 177, 212 |
| OptiFEM/design.py         |       83 |       11 |       36 |        7 |     84.87% |58, 130, 133, 138, 145, 156-158, 163-164, 172 |
| OptiFEM/eme.py            |       71 |        5 |       20 |        5 |     89.01% |77, 82, 84, 87, 94 |
| OptiFEM/forms.py          |       68 |        8 |       16 |        8 |     80.95% |19, 43, 61, 79, 98, 119, 139, 161 |
| OptiFEM/fullwave.py       |       84 |        6 |       20 |        4 |     90.38% |85-86, 90, 93, 108, 140 |
| OptiFEM/geometries.py     |      172 |       18 |       62 |       18 |     84.62% |31, 65, 88, 101, 104, 127, 134, 156, 159, 175, 187, 201, 221, 234, 255, 260, 272, 294 |
| OptiFEM/materials.py      |       70 |        7 |       26 |        6 |     86.46% |28, 35, 37-38, 75, 136, 140 |
| OptiFEM/maxwell.py        |      440 |       32 |      164 |       30 |     89.74% |78-80, 143, 145, 160, 179, 203, 213, 255, 292, 372, 394, 531, 534, 538, 578, 581, 584, 587, 620, 625, 640, 706, 719, 729, 737, 752, 794, 851, 853, 857, 860 |
| OptiFEM/meshes.py         |      142 |       43 |       56 |       10 |     65.15% |31, 33, 59, 62, 64, 111, 128, 269, 279, 364, 396-427, 450 |
| OptiFEM/multiphysics.py   |      184 |       29 |       64 |       10 |     80.24% |35, 62, 141, 148, 155, 181-202, 229, 249, 270, 275, 299 |
| OptiFEM/plotting.py       |      115 |      115 |       40 |        0 |      0.00% |     3-285 |
| OptiFEM/refinement.py     |       94 |        6 |       36 |        5 |     91.54% |26, 28, 42, 48, 61, 165 |
| OptiFEM/scattering.py     |      161 |        8 |       46 |        8 |     92.27% |88, 161, 163, 168, 175, 186, 189, 195 |
| OptiFEM/server.py         |       90 |       90 |       24 |        0 |      0.00% |     3-115 |
| OptiFEM/solvers.py        |      120 |        5 |       48 |        7 |     92.86% |58, 162, 249, 283-\>319, 307-\>309, 411, 413 |
| OptiFEM/space.py          |      414 |       26 |      144 |       26 |     90.68% |12, 101, 166, 206, 216, 230, 245, 305, 390, 509, 531, 561, 606, 651, 657, 660, 666, 671, 681-683, 695, 726, 788, 802, 805, 809 |
| OptiFEM/studio.py         |      281 |      171 |      118 |       19 |     35.84% |47, 49, 67, 70, 78, 103, 105, 142, 144, 146, 148, 150, 154-156, 158, 161, 164, 173-175, 181-182, 188-208, 213-308, 324-360, 372-374, 379-392, 396 |
| OptiFEM/symmetry.py       |       80 |        2 |       22 |        2 |     96.08% |   48, 108 |
| OptiFEM/tracking.py       |      115 |        9 |       42 |        6 |     90.45% |62-63, 71-72, 111, 120, 138, 145, 153 |
| OptiFEM/verification.py   |       61 |        2 |       18 |        1 |     96.20% |    99-100 |
| OptiFEM/volume.py         |      334 |       28 |      144 |       31 |     87.66% |19, 52, 56, 60, 66, 85, 87, 111, 113, 132, 139, 158, 175, 181, 185-187, 191, 203, 265, 351, 353, 395, 404, 411, 412-\>420, 425-\>451, 427, 431, 453, 457, 460-\>462 |
| OptiFEM/waveguide.py      |      317 |       26 |      130 |       18 |     89.26% |53, 57, 67, 97, 105, 113, 116, 125, 184-192, 213, 230, 242, 251, 256, 292, 354, 399, 415, 427 |
| OptiFEM/worker.py         |       19 |       19 |        6 |        0 |      0.00% |      3-42 |
| **TOTAL**                 | **3807** |  **713** | **1396** |  **244** | **78.15%** |           |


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