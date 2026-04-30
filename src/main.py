from pathlib import Path
from typing import List

from PIL import Image
import numpy as np


def read_image(img_file: Path) -> np.ndarray:

    img = Image.open(img_file)
    np_img = np.array(img)

    img_flatten = np_img.flatten()

    return img_flatten


def get_all_lsb(img_flatten: np.ndarray) -> List[int]:
    result = []

    for pixel_channel in img_flatten:
        bin_str = f"{pixel_channel:08b}"
        result.append(int(bin_str[-1], 2))

    return result


def decode_msg(list_lsb: List[int]) -> str:
    header = list_lsb[0:2]
    data_size = int("".join(str(x) for x in list_lsb[2:18]), 2)

    message = ""
    buffer = ""

    for lsb in list_lsb[18:18 + data_size]:
        buffer += str(lsb)

        if len(buffer) == 8:
            message = message + chr(int(buffer, 2))
            buffer = ""

    return message


def task_0():
    img_folder = Path(__file__).parent.parent / "data/input/task_0"

    for img_name in ["black.png", "high_contrast.png", "real_image.png"]:
        img_file = img_folder / img_name

        img_flatten = read_image(img_file)
        list_lsb = get_all_lsb(img_flatten)

        msg = decode_msg(list_lsb)
        print(msg)


def task_1():
    img_folder = Path(__file__).parent.parent / "data/input"
    img_name = "image_1.png"

    img_file = img_folder / img_name

    img_flatten = read_image(img_file)
    list_lsb = get_all_lsb(img_flatten)

    msg = decode_msg(list_lsb)
    print(msg)


def get_binary_img_from_img(list_lsb: List[int]) -> np.ndarray:
    result = []
    header = list_lsb[0:2]
    width = int("".join(str(x) for x in list_lsb[2:18]), 2)
    height = int("".join(str(x) for x in list_lsb[18:34]), 2)
    img_pixels = list_lsb[34:34 + width * height]
    img = np.array(img_pixels, dtype=int).reshape(height, width)
    img[img == 1] = 255

    return img


def task_2():
    img_folder = Path(__file__).parent.parent / "data/input"
    img_name = "image_2.png"
    img_file = img_folder / img_name
    img_flatten = read_image(img_file)
    list_lsb = get_all_lsb(img_flatten)
    img = get_binary_img_from_img(list_lsb)

    img_save_path = Path(__file__).parent.parent / "data/output/output.png"
    Image.fromarray(img.astype(np.uint8)).save(img_save_path)


def main():
    print("--- Task 0 ---")
    task_0()
    print("")

    print("--- Task 1 ---")
    task_1()
    print("")

    print("--- Task 2 ---")
    task_2()
    print("")



if __name__ == "__main__":
    main()
