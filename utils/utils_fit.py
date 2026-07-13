import math
import os
from copy import deepcopy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.callbacks import de_parallel


def fit_one_epoch(model_train, model, loss_history, eval_callback, optimizer, epoch, epoch_step, epoch_step_val, gen,
                  gen_val, Epoch, cuda, fp16, scaler, save_period, save_dir, local_rank=0):
    total_loss = 0
    val_total_loss = 0

    model_train.train()
    for iteration, batch in enumerate(gen):
        if iteration >= epoch_step:
            break
        images, texts, class_labels = batch
        with torch.no_grad():
            images = images.cuda(local_rank)
            class_labels = class_labels.cuda(local_rank)

        optimizer.zero_grad()

        logits_per_image, _, image_logits = model_train(images, texts)

        logits_per_text = logits_per_image.t()
        labels = torch.arange(len(logits_per_image)).long().to(images.device)

        loss_logits_per_image = nn.CrossEntropyLoss()(logits_per_image, labels)
        loss_logits_per_text = nn.CrossEntropyLoss()(logits_per_text, labels)
        loss = (loss_logits_per_image + loss_logits_per_text) / 2

        classification_loss = nn.CrossEntropyLoss()(image_logits, class_labels)

        image_probs = F.softmax(image_logits, dim=1)
        image_sim = image_probs @ image_probs.T
        logits_sim = F.softmax(logits_per_image, dim=1)
        align_loss = F.mse_loss(logits_sim, image_sim.detach())

        loss = loss + classification_loss + align_loss

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        with torch.no_grad():
            de_parallel(model_train).logit_scale.clamp_(0, math.log(100))

    model_train.eval()
    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break
        images, texts, class_labels = batch
        with torch.no_grad():
            images = images.cuda(local_rank)
            class_labels = class_labels.cuda(local_rank)
            optimizer.zero_grad()
            logits_per_image, _, image_logits = model_train(images, texts)
            logits_per_text = logits_per_image.t()
            labels = torch.arange(len(logits_per_image)).long().to(images.device)
            loss_logits_per_image = nn.CrossEntropyLoss()(logits_per_image, labels)
            loss_logits_per_text = nn.CrossEntropyLoss()(logits_per_text, labels)
            loss = (loss_logits_per_image + loss_logits_per_text) / 2

            classification_loss = nn.CrossEntropyLoss()(image_logits, class_labels)

            image_probs = F.softmax(image_logits, dim=1)
            image_sim = image_probs @ image_probs.T
            logits_sim = F.softmax(logits_per_image, dim=1)
            align_loss = F.mse_loss(logits_sim, image_sim.detach())

            loss = loss + classification_loss + align_loss
            val_total_loss += loss.item()

    loss_history.append_loss(epoch, total_loss / epoch_step, val_total_loss / epoch_step_val)
    eval_callback.on_epoch_end(epoch + 1, model_train)
    print('Epoch:' + str(epoch + 1) + '/' + str(Epoch) + '   ' + 'Train Loss: %.3f || Val Loss: %.3f ' % (
        total_loss / epoch_step, val_total_loss / epoch_step_val))

    if (epoch + 1) % save_period == 0 or epoch + 1 == Epoch:
        torch.save(deepcopy(model).half().state_dict(),
                   os.path.join(save_dir, 'ep%03d-loss%.3f-val_loss%.3f.pth' % (
                       epoch + 1, total_loss / epoch_step, val_total_loss / epoch_step_val)))

    if len(loss_history.val_loss) <= 1 or (val_total_loss / epoch_step_val) <= min(loss_history.val_loss):
        print('Save best model to best_epoch_weights.pth')
        torch.save(deepcopy(model).half().state_dict(), os.path.join(save_dir, "best_epoch_weights.pth"))

    torch.save(deepcopy(model).half().state_dict(), os.path.join(save_dir, "last_epoch_weights.pth"))