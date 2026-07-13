import os
import numpy as np
import torch
import torch.utils.data as data
from PIL import Image
from .utils import cvtColor, preprocess_input, pre_caption
from .utils_aug import CenterCrop, ImageNetPolicy, RandomResizedCrop, Resize, RandomRotation160, apply_clahe, apply_sharpen
import cv2


class ClipDataset(data.Dataset):
    def __init__(self, input_shape, lines, datasets_path, random, autoaugment_flag=True):
        self.input_shape = input_shape
        self.lines = lines
        self.random = random
        self.datasets_path = datasets_path

        self.text = []
        self.image = []
        self.class_labels = []
        self.txt2img = {}
        self.img2txt = {}
        txt_id = 0

        categories = sorted(set(ann['image'].split("/")[-2] for ann in lines))
        self.category_to_id = {cat: idx for idx, cat in enumerate(categories)}
        self.num_classes = len(categories)

        for img_id, ann in enumerate(self.lines):
            image_path = ann['image']
            self.image.append(image_path)

            category_name = image_path.split("/")[-2]
            class_label = self.category_to_id[category_name]
            self.class_labels.append(class_label)

            self.img2txt[img_id] = []
            for i, caption in enumerate(ann['caption']):
                self.text.append(pre_caption(caption, 77))
                self.img2txt[img_id].append(txt_id)
                self.txt2img[txt_id] = img_id
                txt_id += 1

        self.autoaugment_flag = autoaugment_flag
        if self.autoaugment_flag:
            self.resize_crop = RandomResizedCrop(input_shape)
            self.rotate = RandomRotation160()
            self.resize = Resize(input_shape[0] if input_shape[0] == input_shape[1] else input_shape)
            self.center_crop = CenterCrop(input_shape)

    def __len__(self):
        return len(self.image)

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a

    def __getitem__(self, index):
        image_path = self.image[index]
        class_label = self.class_labels[index]

        image = Image.open(image_path)
        caption = self.text[np.random.choice(self.img2txt[index])]

        image = cvtColor(image)
        if self.autoaugment_flag:
            image = self.AutoAugment(image, random=self.random)
        else:
            image = self.get_random_data(image, self.input_shape, random=self.random)

        image = np.transpose(preprocess_input(np.array(image, dtype='float32')), (2, 0, 1))

        return image, caption, class_label

    def get_random_data(self, image, input_shape, jitter=.3, hue=.1, sat=0.7, val=0.3, random=True):
        iw, ih = image.size
        h, w = input_shape

        if not random:
            scale = min(w / iw, h / ih)
            nw = int(iw * scale)
            nh = int(ih * scale)
            dx = (w - nw) // 2
            dy = (h - nh) // 2

            image = image.resize((nw, nh), Image.BICUBIC)
            new_image = Image.new('RGB', (w, h), (128, 128, 128))
            new_image.paste(image, (dx, dy))
            image_data = np.array(new_image, np.float32)

            return image_data

        new_ar = iw / ih * self.rand(1 - jitter, 1 + jitter) / self.rand(1 - jitter, 1 + jitter)
        scale = self.rand(0.75, 1.5)
        if new_ar < 1:
            nh = int(scale * h)
            nw = int(nh * new_ar)
        else:
            nw = int(scale * w)
            nh = int(nw / new_ar)
        image = image.resize((nw, nh), Image.BICUBIC)

        dx = int(self.rand(0, w - nw))
        dy = int(self.rand(0, h - nh))
        new_image = Image.new('RGB', (w, h), (128, 128, 128))
        new_image.paste(image, (dx, dy))
        image = new_image

        flip = self.rand() < .5
        if flip:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)

        rotate = self.rand() < .5
        if rotate:
            angle = np.random.randint(-15, 15)
            a, b = w / 2, h / 2
            M = cv2.getRotationMatrix2D((a, b), angle, 1)
            image = cv2.warpAffine(np.array(image), M, (w, h), borderValue=[128, 128, 128])

        image_data = np.array(image, np.uint8)

        r = np.random.uniform(-1, 1, 3) * [hue, sat, val] + 1

        hue, sat, val = cv2.split(cv2.cvtColor(image_data, cv2.COLOR_RGB2HSV))
        dtype = image_data.dtype

        x = np.arange(0, 256, dtype=r.dtype)
        lut_hue = ((x * r[0]) % 180).astype(dtype)
        lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
        lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

        image_data = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
        image_data = cv2.cvtColor(image_data, cv2.COLOR_HSV2RGB)
        return image_data

    def AutoAugment(self, image, random=True):
        if not random:
            image = self.resize(image)
            image = self.center_crop(image)
            return image

        image = self.resize_crop(image)
        image = self.rotate(image)

        flip = self.rand() < .5
        if flip:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)

        image = apply_clahe(image)
        image = apply_sharpen(image)
        return image


def dataset_collate(batch):
    images = []
    captions = []
    labels = []
    for image, caption, label in batch:
        images.append(image)
        captions.append(caption)
        labels.append(label)

    images = torch.from_numpy(np.array(images)).type(torch.FloatTensor)
    labels = torch.tensor(labels).type(torch.LongTensor)
    return images, captions, labels