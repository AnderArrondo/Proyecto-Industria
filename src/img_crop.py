from pathlib import Path
from PIL import Image


def center_crop(img, crop_width, crop_height, x_offset=0, y_offset=0):
    width, height = img.size
    left = (width - crop_width) // 2 + x_offset
    top = (height - crop_height) // 2 + y_offset
    right = left + crop_width
    bottom = top + crop_height
    return img.crop((left, top, right, bottom))


IMG_PATH = Path("./docs/entrega_02/media")
rutas = [IMG_PATH / f"pca-dc-{i}.png" for i in range(0, 4)]

for r in rutas:
    with Image.open(r) as img:
        cropped = center_crop(img, 800, 600, x_offset=-125)
    cropped.save(r)