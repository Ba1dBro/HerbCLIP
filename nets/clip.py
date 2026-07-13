import numpy as np
import torch
from torch import nn
from nets.bert import Transformer
from nets.simple_tokenizer import SimpleTokenizer, tokenize
from nets.vit import VisionTransformer
from nets.star import starnet_s1
from sklearn.cluster import KMeans


class CLIP(nn.Module):
    def __init__(
        self,
        bert_type="openai",
        embed_dim=512,
        input_resolution=224,
        vision_layers=12,
        vision_width=768,
        vision_patch_size=32,
        context_length=77,
        transformer_layers=12,
        transformer_width=768,
        transformer_heads=12,
        vocab_size=49408,
        num_classes=12,
        **kwargs):
        super().__init__()
        self.context_length = context_length
        self.k = 3

        vision_heads = vision_width // 64
        self.visual = VisionTransformer(
            input_resolution=input_resolution,
            patch_size=vision_patch_size,
            width=vision_width,
            layers=vision_layers,
            heads=vision_heads,
            output_dim=embed_dim)

        self.bert_type = bert_type
        if bert_type == "openai":
            self.tokenizer = SimpleTokenizer()
            self.transformer = Transformer(
                width=transformer_width,
                layers=transformer_layers,
                heads=transformer_heads,
                attn_mask=self.build_attention_mask())
            self.vocab_size = vocab_size
            self.token_embedding = nn.Embedding(vocab_size, transformer_width)
            self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))

        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        nn.init.normal_(self.text_projection, std=transformer_width ** -0.5)
        self.ln_final = nn.LayerNorm(transformer_width)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.visual2 = starnet_s1(pretrained=True)

        self.classifier = nn.Linear(512, num_classes)
        self.qi1 = nn.Linear(768, 512)
        self.qi2 = nn.Linear(192, 512)

    @property
    def dtype(self):
        return self.visual.conv1.weight.dtype

    def build_attention_mask(self):
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        return mask

    def encode_image(self, image):
        pooled, feat_map = self.visual(image.type(self.dtype))
        guided = self.prototype_similarity_guidance(feat_map)
        pooled_guided = nn.functional.adaptive_avg_pool2d(guided, 1).squeeze(-1).squeeze(-1)
        return pooled, pooled_guided

    def encode_image2(self, image):
        pooled, feat_map = self.visual2(image.type(self.dtype))
        guided = self.prototype_similarity_guidance(feat_map)
        pooled_guided = nn.functional.adaptive_avg_pool2d(guided, 1).squeeze(-1).squeeze(-1)
        return pooled, pooled_guided

    def encode_text(self, text):
        if self.bert_type == "openai":
            text = tokenize(self.tokenizer, text).to(self.visual.conv1.weight.device)
            x = self.token_embedding(text).type(self.dtype)
            x = x + self.positional_embedding.type(self.dtype)
            x = x.permute(1, 0, 2)
            x = self.transformer(x)
            x = x.permute(1, 0, 2)
            x = self.ln_final(x).type(self.dtype)
            x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection
        return x

    def prototype_similarity_guidance(self, feat):
        B, C, H, W = feat.shape
        x_flat = feat.view(B, C, -1)
        x_flat_t = x_flat.permute(0, 2, 1)

        weighted_feats = []

        for i in range(B):
            features = x_flat_t[i]
            features_np = features.detach().cpu().numpy()

            kmeans = KMeans(n_clusters=self.k, n_init=1, random_state=0)
            kmeans.fit(features_np)
            centers = torch.tensor(kmeans.cluster_centers_, dtype=features.dtype, device=features.device)
            centers = centers.T.unsqueeze(0)

            x_norm = nn.functional.normalize(x_flat[i:i+1], dim=1)
            centers_norm = nn.functional.normalize(centers, dim=1)
            sim = torch.bmm(centers_norm.transpose(1, 2), x_norm)
            sim_map = sim.mean(dim=1).view(1, 1, H, W)

            weighted = feat[i:i+1] * sim_map
            weighted_feats.append(weighted)

        out = torch.cat(weighted_feats, dim=0)
        return out

    def forward(self, image, text):
        image_features, featuremap1 = self.encode_image(image)
        text_features = self.encode_text(text)
        _, featuremap2 = self.encode_image2(image)

        featuremap1 = self.qi1(featuremap1)
        featuremap2 = self.qi2(featuremap2)
        image_features_new = featuremap1 * featuremap2 + featuremap1 + featuremap2
        image_logits = self.classifier(image_features_new)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        return logits_per_image, logits_per_text, image_logits