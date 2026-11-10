# Aircraft pictures

Top-down pictures used by the V2 layout figure. They are **illustrative
unfolded views**, not collision geometry: spacing and collision checks use the
folded silhouettes in `configs/deck_v2_291x70.yaml`.

Sources (old documentation assets):

- `D:\project\dcbl\项目文档与代码\文档\2404之前\图片素材\j-15.jpg`
- `D:\project\dcbl\项目文档与代码\文档\2404之前\图片素材\E-2C.png`
- `D:\project\dcbl\项目文档与代码\文档\2404之前\图片素材\F-35C.png`

Processing (`py tools/prepare_aircraft_images.py`, needs Pillow):

- J15: flood-fill removal of the dark deck background, cropped.
- E2C: white background removal, cropped.
- F35C: side-view inset and type label masked, white background removed, cropped.

The figure embeds each PNG as a base64 data URI, rotates it to the parked
heading and caps its longest side at 10 m. `manifest.json` records the source
paths, pixel sizes and aspect ratios.
