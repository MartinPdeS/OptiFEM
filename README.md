# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                            |    Stmts |     Miss |   Branch |   BrPart |      Cover |   Missing |
|-------------------------------- | -------: | -------: | -------: | -------: | ---------: | --------: |
| OptiFEM/\_\_init\_\_.py         |       61 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/\_dispersion.py         |       48 |        1 |        8 |        1 |     96.43% |        27 |
| OptiFEM/\_edge\_system.py       |       33 |        5 |       18 |        3 |     84.31% |60, 99, 106-109 |
| OptiFEM/absorption.py           |       46 |        3 |       18 |        3 |     90.62% |27, 54, 62 |
| OptiFEM/adaptive\_fiber.py      |       87 |        4 |       26 |        4 |     92.92% |65, 68, 109, 134 |
| OptiFEM/adaptive\_thermal.py    |      101 |       10 |       36 |        5 |     89.05% |78, 92, 102-\>exit, 117-118, 125, 133, 135-136, 165-166 |
| OptiFEM/autodiff.py             |       68 |       68 |       16 |        0 |      0.00% |      3-91 |
| OptiFEM/auxiliary.py            |       62 |        4 |       14 |        2 |     92.11% |28-29, 62, 91 |
| OptiFEM/backends.py             |      162 |       24 |       76 |       15 |     81.09% |19-28, 46, 87, 93, 101, 103-104, 106-107, 130, 132, 141, 153-\>151, 172, 193-\>180, 195, 199, 205 |
| OptiFEM/bands3d.py              |       82 |        2 |       26 |        2 |     96.30% |    55, 77 |
| OptiFEM/box\_solver.py          |       80 |        2 |       30 |        2 |     96.36% |   67, 109 |
| OptiFEM/cad.py                  |      134 |      126 |       74 |        0 |      3.85% |40-118, 139-174, 214-215, 236-250 |
| OptiFEM/cad\_blocks.py          |       82 |       70 |       44 |        0 |      9.52% |25-30, 34-48, 58-106 |
| OptiFEM/cad\_bounds.py          |      147 |      132 |       62 |        0 |      7.18% |23-24, 29-64, 69-81, 86-123, 127, 132-134, 138-140, 154-205 |
| OptiFEM/cad\_conduction.py      |       72 |        5 |       30 |        5 |     90.20% |53, 74, 89, 92, 97 |
| OptiFEM/cad\_contacts.py        |       81 |       67 |       34 |        0 |     12.17% |22, 28-51, 59-80, 86-108 |
| OptiFEM/cad\_curved.py          |       60 |       50 |       26 |        0 |     11.63% |     33-85 |
| OptiFEM/cad\_import.py          |      133 |      118 |       64 |        0 |      7.61% |27-40, 44-108, 114-139, 151-177 |
| OptiFEM/cad\_projection.py      |      130 |      124 |       54 |        0 |      3.26% |7-53, 58-74, 79-85, 94-131, 141-164 |
| OptiFEM/cad\_repair.py          |      230 |      209 |      116 |        0 |      6.07% |32-46, 50-63, 68-86, 90-107, 111-154, 159-190, 194-196, 200-232, 244-287 |
| OptiFEM/cad\_selections.py      |      138 |      126 |       78 |        0 |      5.56% |13, 17, 27-49, 53-82, 86-100, 105-150, 160-185 |
| OptiFEM/cad\_verification.py    |      418 |      384 |      218 |        0 |      5.35% |46-82, 93-95, 101-145, 189-303, 319-325, 351-450, 488-617 |
| OptiFEM/constrained\_quality.py |       31 |        3 |       10 |        3 |     85.37% |39, 42, 44 |
| OptiFEM/contact.py              |      131 |      126 |       52 |        0 |      2.73% |    38-170 |
| OptiFEM/continuation.py         |       93 |       12 |       34 |       10 |     82.68% |37, 77, 79, 83, 88, 118-119, 125-126, 130, 138-139, 146-\>150 |
| OptiFEM/continuum.py            |      268 |       25 |       90 |       23 |     86.59% |50, 53, 70, 110, 114, 132, 138, 183, 188, 191, 197, 205, 277, 281, 292, 299, 303, 309, 316-317, 325, 331, 355, 396, 425 |
| OptiFEM/core/\_\_init\_\_.py    |        0 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/core/arrays.py          |       39 |        2 |       20 |        2 |     93.22% |    11, 53 |
| OptiFEM/core/geometry.py        |      447 |      414 |      240 |        0 |      4.80% |25-27, 31-54, 58-61, 65-74, 78-79, 83-84, 88, 92, 96-100, 104-113, 117-120, 129-160, 181-216, 234-253, 265-285, 289-292, 311-318, 335-338, 342-354, 358-361, 365-370, 374-379, 395-403, 427-459, 467-479, 488-517, 565-687 |
| OptiFEM/core/operators.py       |      347 |       24 |      146 |       26 |     89.86% |76, 149, 189, 199, 213, 228, 275, 277, 363, 366, 372, 376, 385, 393, 410-412, 424, 463, 465, 472-\>474, 474-\>469, 495, 559, 569, 572, 576 |
| OptiFEM/core/planar.py          |      127 |       16 |       60 |       16 |     82.89% |13, 16, 36, 43, 49-50, 53, 60, 64, 92, 95, 114, 145, 147-\>191, 150, 155-\>161, 176, 186 |
| OptiFEM/core/tetrahedra.py      |      485 |      242 |      208 |       40 |     44.59% |26, 28, 31, 44, 125-142, 154, 172, 185, 195, 200-201, 220-242, 252, 255, 289, 291, 293, 300-306, 316, 320, 334-\>362, 339, 342, 374, 377-\>384, 380, 383, 387, 396, 418-431, 447, 457-487, 497-519, 523, 525, 530, 534-\>exit, 537, 541, 544, 566-592, 613-640, 670, 672, 674, 685, 691-\>693, 698-735 |
| OptiFEM/coupled\_devices.py     |      102 |       13 |       30 |       13 |     80.30% |19, 21, 27, 32, 39, 44, 62, 64, 68, 80, 91, 96, 112 |
| OptiFEM/coupling.py             |      296 |       24 |      138 |       20 |     89.86% |76, 99, 107, 114, 155, 158, 165, 193, 196, 200, 257, 264, 268, 272, 302, 332, 341-\>356, 379-380, 425, 431, 436-438, 447 |
| OptiFEM/curved\_blocks.py       |      144 |        6 |       54 |        6 |     93.94% |52, 99, 119, 160, 177, 194 |
| OptiFEM/design.py               |      146 |       22 |       64 |       17 |     80.48% |61, 133, 136, 141, 148, 159-161, 166-167, 173-\>175, 176, 183, 230, 232, 235, 238, 243, 252-254, 264, 281 |
| OptiFEM/device\_physics.py      |      273 |       27 |      116 |       28 |     85.86% |13, 19, 44, 46, 55, 61, 70, 80, 85, 100, 114, 127, 146, 153, 200, 204, 212, 227, 247, 267, 269, 271, 283, 290, 301, 304, 344-\>341, 348 |
| OptiFEM/devices.py              |      144 |       14 |       54 |       14 |     85.86% |31, 49, 53, 87, 89, 113, 147, 164, 169, 203, 207, 210, 240, 242 |
| OptiFEM/distributed.py          |      212 |      148 |      108 |        6 |     26.88% |27, 34, 44, 78, 83, 96, 152-307 |
| OptiFEM/electromagnetics.py     |        5 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/electrostatics.py       |        2 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/eme.py                  |      125 |        6 |       38 |        6 |     92.64% |85, 94, 103, 110, 117, 183 |
| OptiFEM/energy\_devices.py      |      108 |       12 |       26 |       11 |     82.84% |12, 31, 46, 53, 68, 96, 107-109, 115, 122, 134 |
| OptiFEM/engineering.py          |      151 |       11 |       48 |       11 |     88.94% |22, 24, 35, 45, 61, 92, 113, 145, 153, 182, 203 |
| OptiFEM/envelope.py             |       82 |        8 |       30 |        8 |     85.71% |55, 59, 80, 89, 99, 119, 128, 142 |
| OptiFEM/equations.py            |       90 |       13 |       40 |        9 |     83.08% |36, 43, 46-47, 49, 59, 70-71, 83, 85, 99-100, 131, 146-\>144 |
| OptiFEM/evolution.py            |      131 |       11 |       56 |       12 |     87.70% |86, 96, 104, 106, 112, 128, 145, 151, 171-\>173, 185, 205, 240 |
| OptiFEM/exchange.py             |      140 |       30 |       76 |       29 |     70.83% |14, 21, 30, 34, 37, 39, 44, 47, 55, 58, 61, 67, 75-\>80, 77-\>80, 90, 94, 95-\>99, 97, 100, 103, 107, 138, 141, 145-146, 154-\>156, 157, 161, 163, 166-169, 174 |
| OptiFEM/experiments.py          |       40 |        4 |       30 |        4 |     88.57% |33, 35, 45, 76 |
| OptiFEM/feedback.py             |       31 |        2 |       10 |        2 |     90.24% |    47, 50 |
| OptiFEM/field\_devices.py       |       94 |        8 |       22 |        8 |     86.21% |17, 31, 45, 57, 71, 86, 117, 123 |
| OptiFEM/field\_loads.py         |      127 |       42 |       40 |       11 |     62.28% |28, 33-35, 48, 50, 62, 90, 108, 111, 125, 146, 148, 158-187 |
| OptiFEM/fitted\_fiber.py        |       83 |        7 |       32 |        7 |     87.83% |48, 64, 93, 101, 112, 116, 122 |
| OptiFEM/fitted\_spheres.py      |      103 |        8 |       34 |        8 |     88.32% |55, 77, 82, 90, 103, 105, 109, 137 |
| OptiFEM/flowcell.py             |      402 |       32 |      132 |       31 |     87.83% |76, 78, 82, 96, 99, 104, 106-108, 121, 149, 172, 186, 224, 291, 322, 341, 350, 393, 397, 399, 404, 413, 421, 446, 489, 495, 505, 511-\>514, 517, 546, 569, 614 |
| OptiFEM/fluidics.py             |      308 |       31 |       88 |       32 |     84.09% |86, 90, 93, 110, 121, 127, 169, 171, 176, 230, 232, 236, 261, 264, 299, 302, 306, 311, 346, 352, 356, 405, 408, 410, 415, 447, 485, 490, 494, 497, 515-\>517, 519 |
| OptiFEM/focusing.py             |      110 |        4 |       22 |        5 |     93.18% |35, 118, 128-\>132, 186, 191 |
| OptiFEM/forms.py                |      111 |        8 |       36 |        8 |     89.12% |20, 44, 62, 80, 99, 120, 140, 162 |
| OptiFEM/fullwave.py             |      265 |       11 |       88 |       13 |     93.20% |73, 133, 139-\>143, 141-\>143, 298, 312, 315, 335, 385, 408, 413, 417, 465 |
| OptiFEM/geometries.py           |      172 |       18 |       62 |       18 |     84.62% |31, 65, 88, 101, 104, 127, 134, 156, 159, 175, 187, 201, 221, 234, 255, 260, 272, 294 |
| OptiFEM/guided\_feedback.py     |      269 |       35 |      102 |       30 |     80.32% |24, 37, 120, 122, 124, 126, 128, 131, 144, 152, 158, 178-183, 187, 194, 212, 223-\>225, 226, 242, 248, 250, 275-\>277, 285, 287-\>289, 290, 292, 298, 307, 320, 334-\>342, 338-341, 345 |
| OptiFEM/hollow\_core.py         |      107 |        9 |       24 |        9 |     86.26% |18, 26, 30, 53, 77, 81, 83, 87, 113 |
| OptiFEM/hybrid.py               |      146 |        3 |       54 |        3 |     97.00% |37, 47, 142 |
| OptiFEM/hybrid\_quadratic.py    |      143 |        4 |       56 |        4 |     95.98% |69, 114, 124, 179 |
| OptiFEM/impact.py               |       35 |        3 |       10 |        3 |     86.67% |17, 19, 36 |
| OptiFEM/interfaces.py           |      173 |       14 |       44 |       15 |     86.64% |54, 60, 63, 70-\>69, 75, 90, 92, 128, 137, 150, 193, 199, 225, 243, 247 |
| OptiFEM/inverse\_design.py      |      171 |       12 |       72 |       15 |     88.89% |66, 68, 70, 72, 86, 123, 135, 164-\>166, 193, 195, 198-\>201, 217, 221-\>238, 237, 261 |
| OptiFEM/laboratory.py           |      554 |        7 |       98 |        8 |     97.70% |63-\>65, 76, 191, 353, 358, 559, 712, 1026 |
| OptiFEM/layer\_mesh.py          |       82 |        0 |       36 |        0 |    100.00% |           |
| OptiFEM/machine.py              |       50 |        5 |       16 |        5 |     84.85% |22, 25, 35, 48, 57 |
| OptiFEM/material\_design.py     |       59 |        5 |       16 |        5 |     86.67% |63, 66, 75, 77, 117 |
| OptiFEM/materials.py            |       98 |        8 |       28 |        7 |     88.10% |28, 36, 38-39, 79, 143, 147, 182 |
| OptiFEM/maxwell.py              |      248 |       21 |      112 |       20 |     88.61% |148, 151, 155, 195, 198, 201, 211, 246, 251, 266, 305-306, 335, 348, 354, 366, 381, 424-\>426, 494, 496, 510, 513 |
| OptiFEM/mechanics.py            |      541 |       65 |      202 |       43 |     83.58% |49, 61, 71, 137, 149, 152, 158, 169, 186, 194, 204, 238, 264, 268, 291, 310, 337, 344, 388, 390, 395, 411-\>427, 438, 462, 536-\>586, 539-542, 546, 585, 589, 591-\>593, 605, 608, 614-619, 635, 661, 664, 683-700, 718-\>721, 732-\>734, 737-741, 747-748, 760 |
| OptiFEM/mesh\_checks.py         |      303 |       16 |      142 |       14 |     93.26% |12, 14, 38, 52, 58, 216, 218, 220, 226, 241, 262, 289, 305-306, 351, 385 |
| OptiFEM/meshes.py               |      288 |       48 |      106 |       23 |     77.92% |37, 39, 73, 76, 78, 130-143, 161, 180, 201, 218-219, 364, 374, 379, 384, 481, 488, 521, 584, 627, 633, 640, 663-671, 700, 713, 717, 721 |
| OptiFEM/metric\_blocks.py       |      170 |       14 |       76 |       14 |     88.62% |33, 44, 65, 117, 122, 142, 146, 152, 155, 179, 182, 205, 215, 223 |
| OptiFEM/mixed.py                |      161 |        5 |       60 |        4 |     95.93% |72, 205, 240-241, 256 |
| OptiFEM/multigrid.py            |       91 |       11 |       34 |       11 |     82.40% |36, 41, 50, 65, 85, 112, 119, 122, 139, 147-148 |
| OptiFEM/multiphysics.py         |      307 |       41 |      130 |       20 |     83.75% |41, 70, 71-\>exit, 153, 160, 167, 193-214, 246, 268, 290, 312, 341, 382, 385, 389-393, 397, 399-\>401, 402, 405, 409, 544 |
| OptiFEM/observable.py           |       93 |        7 |       48 |        8 |     89.36% |40, 52, 60-\>62, 65, 79, 93, 98, 127 |
| OptiFEM/open\_ports.py          |      132 |        8 |       36 |        8 |     90.48% |19, 42, 58, 77, 96, 102, 112, 140 |
| OptiFEM/optical\_sizing.py      |      152 |       19 |       66 |       12 |     83.94% |63, 65-68, 70, 84, 93, 99, 109, 118, 170, 187-189, 199, 207, 214-215 |
| OptiFEM/optimization.py         |      127 |       14 |       54 |       14 |     84.53% |33, 36, 39, 95, 100, 102, 150, 158-159, 162-\>165, 193, 198, 201, 240, 245 |
| OptiFEM/parallel\_edges.py      |       80 |       80 |       26 |        0 |      0.00% |      3-99 |
| OptiFEM/photonics.py            |      230 |       18 |       76 |       17 |     88.56% |79, 108, 111, 118, 128-129, 132, 156, 169, 180, 186, 243, 259, 277, 319, 345, 350, 378 |
| OptiFEM/photothermal.py         |       99 |        7 |       28 |        7 |     88.98% |83, 90, 94, 120, 128, 136, 141 |
| OptiFEM/plotting.py             |      177 |      177 |       56 |        0 |      0.00% |     3-387 |
| OptiFEM/polarimetry.py          |       29 |        1 |        6 |        1 |     94.29% |        48 |
| OptiFEM/potential.py            |       62 |        8 |       20 |        8 |     80.49% |38, 41, 69, 73, 77, 80, 113, 130 |
| OptiFEM/predicates.py           |      179 |        3 |       72 |        3 |     97.61% |145, 179, 187 |
| OptiFEM/prism\_layers.py        |      154 |       14 |       72 |       14 |     87.61% |29, 46, 59, 72, 82, 85, 129, 142, 149, 162, 164, 172, 183, 194 |
| OptiFEM/probe\_refinement.py    |       75 |        4 |       28 |        5 |     91.26% |35, 41, 52, 77, 85-\>99 |
| OptiFEM/refinement.py           |      203 |       15 |       68 |       16 |     88.56% |28, 30, 44, 50, 63, 167, 224-\>226, 229, 236-\>257, 249-250, 254-\>236, 263, 267, 324, 326, 331, 347 |
| OptiFEM/resonator.py            |      486 |       47 |      154 |       50 |     84.84% |59, 72, 75, 78, 89, 110, 123, 128, 140, 143, 159, 162, 169, 173, 177, 180, 211, 230, 235-\>237, 260, 262, 277, 286, 294, 316, 330, 333, 360, 364, 387, 394, 423, 449, 454, 500, 522, 529, 558, 561-\>576, 577, 580-\>582, 592-\>605, 608, 615, 622-623, 626, 637, 686, 720, 726 |
| OptiFEM/results.py              |      184 |       18 |       88 |       18 |     86.76% |40, 64, 74, 80, 82, 85, 87, 105, 114, 138, 151, 159, 162, 166, 169, 199, 201, 221 |
| OptiFEM/ring.py                 |      111 |        5 |       24 |        5 |     92.59% |60, 77, 129, 185, 191 |
| OptiFEM/ring\_adaptation.py     |      164 |        7 |       60 |        8 |     93.30% |50, 103, 113, 118, 125, 141, 144-\>146, 154 |
| OptiFEM/scattering.py           |      267 |       15 |       80 |       16 |     91.07% |84, 86, 89, 151, 153, 207, 217, 224, 320, 322, 329, 332, 342, 346, 458, 470-\>479 |
| OptiFEM/schwarz.py              |      118 |       10 |       56 |       10 |     88.51% |42, 45, 52, 64, 128-\>112, 132, 136, 145-\>176, 164-166, 174 |
| OptiFEM/selections.py           |      118 |        7 |       52 |       10 |     90.00% |16, 49, 62, 88, 116, 126, 142 |
| OptiFEM/solvers.py              |      168 |        9 |       62 |       11 |     91.30% |69, 186, 275, 309-\>345, 333-\>335, 444, 446, 481, 483, 492, 501 |
| OptiFEM/space.py                |      146 |        7 |       30 |        7 |     92.05% |39, 124, 145, 151, 264, 322, 344 |
| OptiFEM/spatial\_metric.py      |       34 |        1 |       10 |        1 |     95.45% |        63 |
| OptiFEM/structural\_response.py |       72 |       10 |       28 |       10 |     80.00% |12, 15, 26, 31, 44, 58, 60, 65, 74, 90 |
| OptiFEM/studies.py              |      203 |       44 |       80 |       22 |     73.14% |17, 21, 39, 41, 46, 50, 58, 79-81, 84, 101, 115-119, 121-\>125, 136-155, 159, 165, 189, 194-\>196, 203, 212, 214, 224, 240, 246, 253 |
| OptiFEM/swept\_mesh.py          |       41 |        2 |       14 |        2 |     92.73% |    37, 61 |
| OptiFEM/symmetry.py             |       81 |        2 |       22 |        2 |     96.12% |   49, 109 |
| OptiFEM/thermal.py              |        4 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/thermal\_refinement.py  |       69 |        4 |       24 |        5 |     90.32% |44, 56, 68, 93-\>100, 103 |
| OptiFEM/time\_domain.py         |       56 |        7 |       30 |        9 |     81.40% |48-\>50, 51, 58, 63, 66, 68, 74, 91-\>78, 94 |
| OptiFEM/topology.py             |       74 |        5 |       26 |        5 |     90.00% |20, 23, 53, 66, 71 |
| OptiFEM/tracking.py             |      169 |       11 |       58 |        8 |     91.63% |59-60, 68-69, 109, 121, 129, 151, 158, 212, 214 |
| OptiFEM/transport.py            |       43 |        5 |       12 |        5 |     81.82% |31, 35, 73, 75, 84 |
| OptiFEM/tube\_fiber.py          |       91 |       55 |       26 |        1 |     41.88% |19-73, 102 |
| OptiFEM/vector\_modes.py        |      289 |       25 |      104 |       23 |     87.79% |111, 119, 141-143, 206, 208, 223, 242, 266, 276, 318, 355, 412, 437, 467, 471, 479, 498, 504, 510, 522, 535, 544, 547, 565 |
| OptiFEM/verification.py         |      243 |       23 |      106 |       23 |     86.82% |48, 50, 121, 124, 147-148, 215, 217, 279, 282, 284, 286, 288, 295-\>362, 299-300, 325, 363, 390, 426, 428, 445, 473, 475, 480-\>482 |
| OptiFEM/wake.py                 |      172 |       13 |       64 |       16 |     87.71% |77, 140, 142, 145, 148, 151-152, 161-\>163, 169-\>172, 180-\>172, 187, 201, 204, 207, 223-\>259, 227, 234 |
| OptiFEM/waveguide.py            |      420 |       34 |      184 |       28 |     89.07% |58, 62, 72, 104, 112, 120, 123, 132, 191-199, 221, 242, 258, 270, 275, 359, 364, 369, 373, 376, 390-\>396, 392, 397, 425, 485, 490, 520-\>524, 546, 567, 580 |
| OptiFEM/workflows.py            |      164 |       41 |       76 |       16 |     72.08% |30, 33, 58, 66, 74, 94-101, 105-124, 138, 141, 142-\>146, 144, 155, 163-\>165, 192, 195, 222, 235, 242 |
| **TOTAL**                       | **18195** | **4026** | **6946** | **1176** | **73.53%** |           |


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