def flatten_dict(dic, sep="_", prefix=""):
    out = {}

    for k, v in dic.items():
        if isinstance(v, dict):
            out.update(flatten_dict(v, sep, prefix + k + sep))
        else:
            out[prefix + k] = v

    return out


def get_tokenizer_cache_prefix(tokenizer):
    return ""


