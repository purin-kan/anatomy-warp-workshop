# Extra tasks

These tasks continue from `START_HERE.md`.

## 1. Combine the tumour warp and the probe warp (both pairs)

- **Problem:** together, the two starter warps tilt the vertical lines by 3.71 degrees. The random warp tilts them by 2.12 degrees at about the same motion.
- **Why it happens:** each warp tilts the lines on its own, and the tilts add up. Nothing in the method keeps the lines straight.
- **Target:** line tilt below 3.71 degrees at a motion of about 4.8 pixels. Below 2.12 degrees is an excellent result.

## 2. Similar motion for benign and malignant images (Pair A)

- **Problem:** the starter tumour warp moves benign images by 4.20 pixels and malignant images by 3.34 pixels. A classifier could learn this difference instead of the tumour.
- **Why it happens:** the tool holds an area around the tumour still, and this area grows with the tumour. The ring has a fixed size. Malignant tumours are larger in these images, so more of their ring is held still.
- **Target:** a difference below 0.5 pixels.

## 3. Straight vertical lines (Pair B)

- **Problem:** the starter probe warp tilts the vertical lines by 2.05 degrees. Ultrasound travels straight down from the probe, so real shadows are straight.
- **Why it happens:** the starter motion changes quickly with depth. This also pushes the tissue sideways, by different amounts at different depths.
- **Target:** line tilt below 1 degree, with a motion above 3 pixels.

## 4. Invent a new term (anyone)

- **Problem:** the two terms cover only the tumour and the probe. Real images have other features, such as tissue layers, straight shadows and speckle, and a warp can damage them.
- **Why it happens:** the method only follows what is in its energy. A feature without a term is not protected.
- **Target:** one new term that is better than the starter in at least one measure, at a similar motion and with no folded cells. `energy_screen/TERMS.md` has the background and some ideas.

## Result

One extra slide for each completed task: the starter, the new version and the main numbers.
