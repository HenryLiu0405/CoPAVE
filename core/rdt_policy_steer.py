def _rdt_flat_config_to_args(flat: dict) -> dict:
    """Convert an RDTRunner-style config.json into scripts/*_model.py args."""
    img_pos = flat.get("img_pos_embed_config", [["image", [2, 3, -729]]])
    try:
        img_history_size = int(img_pos[0][1][0])
        num_cameras = int(img_pos[0][1][1])
    except Exception:
        img_history_size = 2
        num_cameras = 3

    return {
        "common": {
            "img_history_size": img_history_size,
            "action_chunk_size": int(flat["pred_horizon"]),
            "num_cameras": num_cameras,
            "state_dim": int(flat["action_dim"]),
        },
        "dataset": {
            "image_aspect_ratio": "pad",
            "tokenizer_max_length": int(flat["max_lang_cond_len"]),
        },
        "model": {
            "lang_adaptor": flat["lang_adaptor"],
            "img_adaptor": flat["img_adaptor"],
            "state_adaptor": flat["state_adaptor"],
            "lang_token_dim": int(flat["lang_token_dim"]),
            "img_token_dim": int(flat["img_token_dim"]),
            "state_token_dim": int(flat["state_token_dim"]),
            "rdt": flat["rdt"],
            "noise_scheduler": flat["noise_scheduler"],
            "ema": flat.get("ema", {}),
        },
        "_source_config": {
            "format": "hf_config_json",
            "img_cond_len": flat.get("img_cond_len"),
            "img_pos_embed_config": flat.get("img_pos_embed_config"),
            "lang_pos_embed_config": flat.get("lang_pos_embed_config"),
        },
    }
