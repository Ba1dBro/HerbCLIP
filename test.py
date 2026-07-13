import random
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
from tqdm import tqdm
from collections import defaultdict
from nets.clip import CLIP
from nets.star import starnet_s1

class_names = ["baiziren", "banxiaqu", "chuanqiong", "cuwuweizi", "danggui", "dangshen", "fuling", "rougui",
               "suanzaoren", "zhigancao", "zhihuangqi", "zhusha"]


def get_class_names(test_root):
    if not os.path.isdir(test_root):
        return class_names
    names = sorted([d for d in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, d))])
    return names if names else class_names


class_to_idx = {name: idx for idx, name in enumerate(class_names)}


def get_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711]),
    ])


def predict(model, image_path, transform, device):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        _, feat1 = model.encode_image(image_tensor)
        _, feat2 = model.encode_image2(image_tensor)
        feat1 = model.qi1(feat1)
        feat2 = model.qi2(feat2)
        fused = feat1 * feat2 + feat1 + feat2
        logits = model.classifier(fused)
        probs = F.softmax(logits, dim=-1)
        pred_index = torch.argmax(probs, dim=-1).item()
        return pred_index


def evaluate(model, test_root, device):
    transform = get_transform()
    model.eval()

    names = get_class_names(test_root)
    cls_to_idx = {name: idx for idx, name in enumerate(names)}

    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)
    total_correct = 0
    total_images = 0

    for class_name in names:
        class_dir = os.path.join(test_root, class_name)
        if not os.path.isdir(class_dir):
            continue

        true_label = cls_to_idx[class_name]
        image_names = os.listdir(class_dir)

        for img_name in tqdm(image_names, desc=f"Processing {class_name}", leave=False):
            img_path = os.path.join(class_dir, img_name)
            try:
                pred_label = predict(model, img_path, transform, device)
                if pred_label == true_label:
                    per_class_correct[class_name] += 1
                    total_correct += 1
                per_class_total[class_name] += 1
                total_images += 1
            except Exception as e:
                print(f"Failed to process {img_path}: {e}")

    print("\n=== Per-class Accuracy ===")
    for cls in names:
        correct = per_class_correct[cls]
        total = per_class_total[cls]
        acc = correct / total if total > 0 else 0.0
        print(f"{cls}: {acc * 100:.2f}% ({correct}/{total})")

    overall_acc = total_correct / total_images if total_images > 0 else 0.0
    print(f"\n=== Overall Accuracy ===")
    print(f"Total Accuracy: {overall_acc * 100:.2f}% ({total_correct}/{total_images})")


def load_filtered_state_dict(model, weights_path, device):
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint

    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("positional_embedding") or key.startswith("text_projection"):
            continue
        new_state_dict[key] = value

    msg = model.load_state_dict(new_state_dict, strict=False)
    print("[INFO] Loaded state dict with message:", msg)
    return model


if __name__ == "__main__":
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    test_folder = "data/test_data"
    weights_path = "logs/best_epoch_weights.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CLIP(bert_type="openai")
    model.visual2 = starnet_s1(pretrained=True)
    model = model.to(device)

    model = load_filtered_state_dict(model, weights_path, device)

    evaluate(model, test_folder, device)