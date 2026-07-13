import datetime
import json
import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim as optim
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader
from nets.clip import CLIP
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import ClipDataset, dataset_collate
from utils.utils import (get_configs, get_lr_scheduler, set_optimizer_lr, show_config)
from utils.utils_fit import fit_one_epoch


def build_model_and_optimizer(phi, model_path, device, batch_size, Init_lr, Min_lr, momentum, weight_decay,
                              optimizer_type, lr_decay_type, Epoch, num_classes):
    config = get_configs(phi)
    model = CLIP(num_classes=num_classes, **config)
    print('Load weights {}.'.format(model_path))
    model_dict = model.state_dict()
    pretrained_dict = torch.load(model_path, map_location=device)
    load_key, no_load_key, temp_dict = [], [], {}
    for k, v in pretrained_dict.items():
        temp_dict[k] = v
        load_key.append(k)
    model_dict.update(temp_dict)
    model.load_state_dict(model_dict)
    print("\nSuccessful Load Key:", str(load_key)[:500], "……\nSuccessful Load Key Num:", len(load_key))
    print("Fail To Load Key:", str(no_load_key)[:500], "……Fail To Load Key num:", len(no_load_key))

    nbs = 64
    lr_limit_max = 1e-4
    lr_limit_min = 1e-7
    Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
    Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

    optimizer = {
        'adamw': optim.AdamW(model.parameters(), Init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay),
        'adam': optim.Adam(model.parameters(), Init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay),
    }[optimizer_type]

    lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, Epoch)
    return config, model, optimizer, lr_scheduler_func


def train_one_round(model, optimizer, lr_scheduler_func, train_lines, val_lines, config, datasets_path,
                    datasets_random, batch_size, num_workers, Cuda, fp16, scaler, save_period, save_dir,
                    local_rank, Init_Epoch, Epoch, eval_flag, eval_period, log_dir):
    num_train = len(train_lines)
    num_val = len(val_lines)

    epoch_step = num_train // batch_size
    epoch_step_val = num_val // batch_size

    model_train = model.train()
    model_train = torch.nn.DataParallel(model)
    cudnn.benchmark = True

    train_dataset = ClipDataset([config['input_resolution'], config['input_resolution']], train_lines,
                                datasets_path, random=datasets_random)
    val_dataset = ClipDataset([config['input_resolution'], config['input_resolution']], val_lines,
                              datasets_path, random=False)
    gen = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers,
                     pin_memory=True, drop_last=True, collate_fn=dataset_collate, sampler=None)
    gen_val = DataLoader(val_dataset, shuffle=False, batch_size=batch_size, num_workers=num_workers,
                         pin_memory=True, drop_last=False, collate_fn=dataset_collate, sampler=None)

    eval_dataset = ClipDataset([config['input_resolution'], config['input_resolution']], val_lines,
                               datasets_path, random=False)
    gen_eval = DataLoader(eval_dataset, shuffle=False, batch_size=batch_size, num_workers=num_workers,
                          pin_memory=True, drop_last=False, collate_fn=dataset_collate, sampler=None)
    eval_callback = EvalCallback(model, gen_eval, log_dir, Cuda, eval_flag=eval_flag, period=eval_period)

    loss_history = LossHistory(log_dir, model, None)
    scaler_local = None

    for epoch in range(Init_Epoch, Epoch):
        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)
        fit_one_epoch(model_train, model, loss_history, eval_callback, optimizer, epoch, epoch_step,
                      epoch_step_val, gen, gen_val, Epoch, Cuda, fp16, scaler_local, save_period, save_dir,
                      local_rank)
        loss_history.writer.close()

    return loss_history


if __name__ == "__main__":
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    Cuda = True
    distributed = False
    fp16 = False
    model_path = "model_data/ViT-B-32-OpenAI.pth"
    phi = "openai/VIT-B-32"
    batch_size = 32
    Init_Epoch = 0
    Epoch = 200
    Init_lr = 1e-6
    Min_lr = Init_lr * 0.01
    optimizer_type = "adam"
    momentum = 0.9
    weight_decay = 0
    lr_decay_type = 'cos'
    save_period = 1
    save_dir = 'logs'
    eval_flag = True
    eval_period = 1
    num_workers = 4
    datasets_path = ""
    datasets_train_json_path = "data/train.json"
    datasets_val_json_path = "data/val.json"
    datasets_all_json_path = "data/all.json"
    datasets_random = True
    kfold_flag = False
    n_folds = 5
    ngpus_per_node = torch.cuda.device_count()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    local_rank = 0
    rank = 0

    train_lines = json.load(open(datasets_train_json_path, mode='r', encoding='utf-8'))
    val_lines = json.load(open(datasets_val_json_path, mode='r', encoding='utf-8'))
    if kfold_flag:
        all_lines = json.load(open(datasets_all_json_path, mode='r', encoding='utf-8'))
        num_classes = len(set(ann['image'].split("/")[-2] for ann in all_lines))
    else:
        num_classes = len(set(ann['image'].split("/")[-2] for ann in train_lines))

    config = get_configs(phi)
    show_config(model_path=model_path, phi=phi, Init_Epoch=Init_Epoch, Epoch=Epoch, batch_size=batch_size,
                Init_lr=Init_lr, Min_lr=Min_lr, optimizer_type=optimizer_type, momentum=momentum,
                lr_decay_type=lr_decay_type, save_period=save_period, save_dir=save_dir,
                num_workers=num_workers, num_train=len(train_lines), num_val=len(val_lines),
                kfold_flag=kfold_flag, n_folds=n_folds, num_classes=num_classes)

    if not kfold_flag:
        config, model, optimizer, lr_scheduler_func = build_model_and_optimizer(
            phi, model_path, device, batch_size, Init_lr, Min_lr, momentum, weight_decay,
            optimizer_type, lr_decay_type, Epoch, num_classes)

        time_str = datetime.datetime.strftime(datetime.datetime.now(), '%Y_%m_%d_%H_%M_%S')
        log_dir = os.path.join(save_dir, "loss_" + str(time_str))

        train_one_round(model, optimizer, lr_scheduler_func, train_lines, val_lines, config, datasets_path,
                        datasets_random, batch_size, num_workers, Cuda, fp16, None, save_period, save_dir,
                        local_rank, Init_Epoch, Epoch, eval_flag, eval_period, log_dir)
    else:
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold_metrics = []

        for fold_idx, (train_indices, val_indices) in enumerate(kf.split(all_lines)):
            print(f"\n{'=' * 50}")
            print(f"Fold {fold_idx + 1}/{n_folds}")
            print(f"{'=' * 50}")

            fold_train_lines = [all_lines[i] for i in train_indices]
            fold_val_lines = [all_lines[i] for i in val_indices]

            config, model, optimizer, lr_scheduler_func = build_model_and_optimizer(
                phi, model_path, device, batch_size, Init_lr, Min_lr, momentum, weight_decay,
                optimizer_type, lr_decay_type, Epoch, num_classes)

            time_str = datetime.datetime.strftime(datetime.datetime.now(), '%Y_%m_%d_%H_%M_%S')
            fold_log_dir = os.path.join(save_dir, f"fold_{fold_idx + 1}_loss_{time_str}")

            loss_history = train_one_round(model, optimizer, lr_scheduler_func, fold_train_lines,
                                           fold_val_lines, config, datasets_path, datasets_random,
                                           batch_size, num_workers, Cuda, fp16, None, save_period,
                                           save_dir, local_rank, Init_Epoch, Epoch, eval_flag,
                                           eval_period, fold_log_dir)

            fold_best_loss = min(loss_history.val_loss) if loss_history.val_loss else float('inf')
            fold_metrics.append(fold_best_loss)
            print(f"Fold {fold_idx + 1} best val loss: {fold_best_loss:.4f}")

        print(f"\n{'=' * 50}")
        print(f"K-Fold CV Summary ({n_folds} folds)")
        print(f"{'=' * 50}")
        for i, m in enumerate(fold_metrics):
            print(f"Fold {i + 1}: {m:.4f}")
        print(f"Average: {np.mean(fold_metrics):.4f} ± {np.std(fold_metrics):.4f}")