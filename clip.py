import os
import numpy as np
import torch
from nets.clip import CLIP as CLIP_Model
from utils.utils import (cvtColor, get_configs, letterbox_image, preprocess_input)

torch.set_printoptions(precision=4, sci_mode=False)


class CLIP(object):
    _defaults = {
        "model_path": 'logs/last_epoch_weights.pth',
        "phi": "openai/VIT-B-32",
        "letterbox_image": False,
        "cuda": True,
    }

    @classmethod
    def get_defaults(cls, n):
        if n in cls._defaults:
            return cls._defaults[n]
        else:
            return "Unrecognized attribute name '" + n + "'"

    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)
        for name, value in kwargs.items():
            setattr(self, name, value)
        self.generate()

    def generate(self):
        self.config = get_configs(self.phi)
        self.net = CLIP_Model(**self.config)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net.load_state_dict(torch.load(self.model_path, map_location=device))
        self.net = self.net.eval()
        print('{} model loaded.'.format(self.model_path))
        if self.cuda:
            self.net = self.net.cuda()

    def detect_image(self, image, texts):
        image = cvtColor(image)
        image_data = letterbox_image(image, [self.config['input_resolution'], self.config['input_resolution']],
                                     self.letterbox_image)
        image_data = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, dtype='float32')), (2, 0, 1)), 0)

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()

            logits_per_image, _, image_logits = self.net(images, texts)
            probs = image_logits.softmax(dim=-1).cpu().numpy()

        return probs

    def detect_image_for_eval(self, images=None, texts=None):
        if images is not None and texts is None:
            with torch.no_grad():
                if self.cuda:
                    images = images.cuda()
                image_features, _ = self.net.encode_image(images)
                return image_features, None
        elif texts is not None and images is None:
            with torch.no_grad():
                text_features = self.net.encode_text(texts)
                return None, text_features
        else:
            raise ValueError("Exactly one of 'images' or 'texts' must be provided.")