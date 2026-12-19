import timm


def build_student(out_dim=768, img_size=256):
    """ViT-Small, random init, no CLS token, no pooling, per-token linear head 384 -> out_dim.

    Output: (B, 256, out_dim). timm applies its final LayerNorm before the head.
    """
    return timm.create_model(
        "vit_small_patch16_224",
        pretrained=False,
        img_size=img_size,
        patch_size=16,
        num_classes=out_dim,
        global_pool="",
        class_token=False,
    )
