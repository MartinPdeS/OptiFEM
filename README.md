# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                         |    Stmts |     Miss |   Branch |   BrPart |      Cover |   Missing |
|----------------------------- | -------: | -------: | -------: | -------: | ---------: | --------: |
| OptiFEM/\_\_init\_\_.py      |       50 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/\_dispersion.py      |       37 |        1 |        6 |        1 |     95.35% |        27 |
| OptiFEM/\_edge\_system.py    |       21 |        1 |       10 |        1 |     93.55% |        74 |
| OptiFEM/auxiliary.py         |       61 |        4 |       14 |        2 |     92.00% |27-28, 61, 90 |
| OptiFEM/backends.py          |      161 |       24 |       76 |       15 |     81.01% |18-27, 45, 86, 92, 100, 102-103, 105-106, 129, 131, 140, 152-\>150, 171, 192-\>179, 194, 198, 204 |
| OptiFEM/bands3d.py           |       77 |        2 |       26 |        2 |     96.12% |    53, 75 |
| OptiFEM/box\_solver.py       |       80 |        2 |       30 |        2 |     96.36% |   67, 109 |
| OptiFEM/cad.py               |      134 |      126 |       74 |        0 |      3.85% |40-118, 139-174, 212-213, 234-248 |
| OptiFEM/contact.py           |      130 |      126 |       52 |        0 |      2.20% |    37-169 |
| OptiFEM/continuum.py         |      221 |       31 |       82 |       22 |     81.19% |41, 44, 59, 93, 97, 115, 121, 164-167, 171, 174, 177, 230, 234, 245, 252, 256, 262, 269-270, 278, 281-285, 305, 341, 370 |
| OptiFEM/core/\_\_init\_\_.py |        0 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/core/arrays.py       |       29 |        1 |       12 |        1 |     95.12% |        11 |
| OptiFEM/core/geometry.py     |      395 |      363 |      212 |        0 |      5.27% |25-27, 31-54, 58-61, 65-74, 78-79, 83-84, 88, 92, 96-100, 104-113, 117-120, 129-160, 181-216, 234-253, 265-285, 289-292, 311-318, 335-338, 342-354, 358-361, 365-370, 374-379, 395-403, 427-459, 467-479, 518-615 |
| OptiFEM/core/operators.py    |      346 |       24 |      146 |       26 |     89.84% |75, 148, 188, 198, 212, 227, 274, 276, 362, 365, 371, 375, 384, 392, 409-411, 423, 462, 464, 471-\>473, 473-\>468, 494, 558, 568, 571, 575 |
| OptiFEM/core/planar.py       |      127 |       16 |       60 |       16 |     82.89% |13, 16, 36, 43, 49-50, 53, 60, 64, 92, 95, 114, 145, 147-\>191, 150, 155-\>161, 176, 186 |
| OptiFEM/core/tetrahedra.py   |      346 |      197 |      146 |       23 |     37.40% |26, 28, 31, 43-60, 125-142, 154, 172, 185, 195, 200-201, 220-242, 252, 255, 289, 291, 293, 300-306, 312, 318-\>337, 329, 358-375, 392-418, 439-466, 496, 498, 500, 511, 517-\>519, 524-561 |
| OptiFEM/coupling.py          |      244 |       26 |      116 |       21 |     86.94% |74, 97, 105, 112, 151, 154, 160, 188, 191, 195, 204-\>206, 247, 249, 253, 257, 261, 282, 310-311, 329-330, 356, 362, 367-369, 378 |
| OptiFEM/design.py            |      140 |       21 |       60 |       15 |     81.00% |61, 133, 136, 141, 148, 159-161, 166-167, 175, 222, 224, 227, 230, 235, 244-246, 256, 273 |
| OptiFEM/devices.py           |      118 |       12 |       44 |       12 |     85.19% |30, 55, 57, 81, 113, 130, 135, 169, 173, 176, 205, 207 |
| OptiFEM/distributed.py       |      212 |      148 |      108 |        6 |     26.88% |27, 34, 44, 78, 83, 96, 152-307 |
| OptiFEM/electromagnetics.py  |        5 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/electrostatics.py    |        2 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/eme.py               |       71 |        5 |       20 |        5 |     89.01% |77, 82, 84, 87, 94 |
| OptiFEM/envelope.py          |       25 |        3 |       12 |        3 |     83.78% |38, 42, 55 |
| OptiFEM/equations.py         |       88 |       13 |       40 |        9 |     82.81% |34, 41, 44-45, 47, 57, 68-69, 81, 83, 97-98, 129, 144-\>142 |
| OptiFEM/evolution.py         |      131 |       11 |       56 |       12 |     87.70% |86, 96, 104, 106, 112, 128, 145, 151, 171-\>173, 185, 205, 240 |
| OptiFEM/experiments.py       |       40 |        4 |       30 |        4 |     88.57% |33, 35, 45, 76 |
| OptiFEM/feedback.py          |       30 |        2 |       10 |        2 |     90.00% |    46, 49 |
| OptiFEM/flowcell.py          |      352 |       31 |      126 |       30 |     86.82% |64, 66, 70, 84, 87, 92, 94-96, 109, 137, 160, 174, 211, 264, 295, 304, 340, 344, 346, 351, 360, 368, 393, 434, 437, 447, 453-\>456, 459, 487, 510, 555 |
| OptiFEM/fluidics.py          |      236 |       31 |       88 |       32 |     80.56% |72, 76, 79, 96, 107, 113, 145, 147, 152, 195, 197, 201, 226, 229, 255, 258, 262, 267, 295, 301, 305, 347, 350, 352, 357, 382, 409, 414, 418, 421, 439-\>441, 443 |
| OptiFEM/focusing.py          |       93 |        5 |       22 |        6 |     90.43% |33, 61, 108, 118-\>122, 169, 174 |
| OptiFEM/forms.py             |      111 |        8 |       36 |        8 |     89.12% |20, 44, 62, 80, 99, 120, 140, 162 |
| OptiFEM/fullwave.py          |      238 |        9 |       76 |        9 |     94.27% |72, 260, 274, 277, 297, 347, 371, 375, 423 |
| OptiFEM/geometries.py        |      172 |       18 |       62 |       18 |     84.62% |31, 65, 88, 101, 104, 127, 134, 156, 159, 175, 187, 201, 221, 234, 255, 260, 272, 294 |
| OptiFEM/interfaces.py        |      152 |       14 |       44 |       15 |     85.20% |44, 50, 53, 60-\>59, 65, 80, 82, 118, 127, 140, 172, 178, 204, 222, 226 |
| OptiFEM/inverse\_design.py   |      139 |       11 |       62 |       16 |     86.57% |59, 61, 63, 65, 74, 76-\>exit, 111, 123, 150-\>152, 152-\>154, 179, 181, 184-\>187, 203, 207-\>224, 223 |
| OptiFEM/laboratory.py        |      553 |        7 |       98 |        8 |     97.70% |62-\>64, 75, 190, 352, 357, 558, 711, 1025 |
| OptiFEM/materials.py         |       70 |        7 |       26 |        6 |     86.46% |28, 35, 37-38, 75, 136, 140 |
| OptiFEM/maxwell.py           |      224 |       20 |      104 |       20 |     87.80% |146, 149, 153, 193, 196, 199, 202, 235, 240, 255, 321, 334, 340, 344, 352, 367, 440, 442, 446, 449 |
| OptiFEM/mechanics.py         |      234 |       21 |       74 |       21 |     86.36% |44, 56, 60, 108, 111, 117, 134, 142, 152, 184, 209, 213, 236, 251, 277, 284, 312, 318, 332, 371-373 |
| OptiFEM/meshes.py            |      214 |       39 |       88 |       16 |     76.49% |37, 39, 73, 76, 78, 126-139, 156, 174, 193, 210, 351, 361, 446, 478, 499-\>507, 541, 580, 587, 610-618 |
| OptiFEM/mixed.py             |      149 |        4 |       54 |        3 |     96.55% |72, 202, 235-236 |
| OptiFEM/multigrid.py         |       90 |       11 |       34 |       11 |     82.26% |35, 40, 49, 64, 84, 111, 118, 121, 138, 146-147 |
| OptiFEM/multiphysics.py      |      280 |       42 |      116 |       21 |     81.57% |39, 66, 67-\>exit, 149, 156, 163, 189-210, 237, 259, 281, 303, 308, 332, 370, 373, 377-381, 385, 387-\>389, 390, 393, 397, 509 |
| OptiFEM/optimization.py      |      127 |       14 |       54 |       14 |     84.53% |33, 36, 39, 95, 100, 102, 150, 158-159, 162-\>165, 193, 198, 201, 240, 245 |
| OptiFEM/photonics.py         |      204 |       16 |       66 |       15 |     88.52% |76, 100, 107, 113-114, 117, 151, 162, 168, 224, 240, 258, 283, 308, 313, 341 |
| OptiFEM/photothermal.py      |       87 |        7 |       28 |        7 |     87.83% |69, 76, 80, 106, 114, 122, 127 |
| OptiFEM/plotting.py          |      177 |      177 |       56 |        0 |      0.00% |     3-387 |
| OptiFEM/polarimetry.py       |       29 |        1 |        6 |        1 |     94.29% |        48 |
| OptiFEM/potential.py         |       53 |        8 |       20 |        8 |     78.08% |33, 36, 62, 66, 70, 73, 104, 121 |
| OptiFEM/refinement.py        |      203 |       15 |       68 |       16 |     88.56% |28, 30, 44, 50, 63, 167, 224-\>226, 229, 236-\>257, 249-250, 254-\>236, 263, 267, 324, 326, 331, 347 |
| OptiFEM/resonator.py         |      392 |       45 |      116 |       43 |     81.89% |48, 61, 72, 83, 86, 102, 105, 112, 116, 118-123, 129, 154, 181, 183, 198, 207, 215, 236, 248, 251, 277, 281, 301, 308, 335, 360, 367, 396, 417, 424, 453, 456-\>471, 472, 475-\>477, 487-\>500, 503, 510, 517-518, 521, 532, 573, 603, 609 |
| OptiFEM/ring.py              |       95 |        5 |       18 |        5 |     91.15% |54, 71, 118, 169, 175 |
| OptiFEM/scattering.py        |      258 |       15 |       80 |       16 |     90.83% |83, 85, 88, 146, 148, 202, 212, 219, 310, 312, 319, 322, 332, 336, 448, 460-\>469 |
| OptiFEM/schwarz.py           |       67 |       11 |       28 |        9 |     78.95% |29, 32, 42, 76, 79, 89, 94-96, 102, 104 |
| OptiFEM/solvers.py           |      152 |        9 |       62 |       11 |     90.65% |65, 178, 265, 299-\>335, 323-\>325, 432, 434, 465, 467, 476, 485 |
| OptiFEM/space.py             |      136 |        6 |       26 |        6 |     92.59% |39, 124, 145, 151, 300, 322 |
| OptiFEM/symmetry.py          |       81 |        2 |       22 |        2 |     96.12% |   49, 109 |
| OptiFEM/thermal.py           |        4 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/time\_domain.py      |       51 |        7 |       30 |        9 |     80.25% |43-\>45, 46, 53, 58, 61, 63, 69, 86-\>73, 89 |
| OptiFEM/tracking.py          |      115 |        9 |       42 |        6 |     90.45% |62-63, 71-72, 111, 120, 138, 145, 153 |
| OptiFEM/transport.py         |       37 |        5 |       12 |        5 |     79.59% |29, 33, 68, 70, 78 |
| OptiFEM/vector\_modes.py     |      191 |       12 |       54 |       10 |     91.02% |75-77, 140, 142, 157, 176, 200, 210, 252, 289, 369, 391 |
| OptiFEM/verification.py      |      202 |       17 |       86 |       16 |     88.54% |106-107, 172, 174, 231, 234, 236, 238, 240, 247-\>314, 251-252, 277, 315, 342, 378, 380, 397 |
| OptiFEM/wake.py              |      167 |       13 |       64 |       16 |     87.45% |76, 135, 137, 140, 143, 146-147, 156-\>158, 164-\>167, 175-\>167, 182, 196, 199, 202, 218-\>254, 222, 229 |
| OptiFEM/waveguide.py         |      389 |       33 |      174 |       27 |     88.63% |56, 60, 70, 100, 108, 116, 119, 128, 187-195, 216, 234, 246, 257, 262, 341, 346, 351, 355, 357, 371-\>375, 373, 402, 462, 467, 497-\>501, 520, 536, 548 |
| **TOTAL**                    | **9845** | **1868** | **3664** |  **682** | **76.61%** |           |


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