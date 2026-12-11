"""Curated UI families, not a claim of compatibility with a selected artifact."""

REASONING_LEVELS = ("auto", "low", "medium", "xhigh")
SPECULATIVE_MODES = {
    "off": {"label": "Off", "file_field": None, "options_id": None},
    "mtp": {"label": "MTP", "file_field": "mtp_model", "options_id": "mtp-options"},
    "dflash2": {"label": "DFlash2", "file_field": "dflash_model", "options_id": None},
}
MODEL_FAMILIES = {
    "gigachat4": {
        "label": "GigaChat4-37B-A4B · RuGufo preview",
        "speculative": ("off", "mtp"),
        "reasoning_effort": ("auto",),
        "mtp_embedded": True,
        "mtp_configurable": True,
        "vision": False,
        "prefix_cache": False,
        "max_sessions": 1,
        "max_context": 262144,
        "defaults": {"context": 262144, "think": "on", "reasoning_effort": "auto",
                     "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                     "repeat_penalty": 1.0, "frequency_penalty": 0.0,
                     "presence_penalty": 0.0, "draft_tokens": 3,
                     "sessions": 1, "cache_ram_gib": 0, "cache_disk": False,
                     "served_model_name": "gigachat4-37b-a4b"},
        "hint": "Native GigaChat4 Q4_K_M preview. MTP is embedded; no sidecar is needed. MTP supports greedy decoding and sampling. One session with text and tools; no prefix caching.",
    },
    "generic": {
        "label": "Other / existing configuration",
        "speculative": ("off", "mtp", "dflash2"),
        "reasoning_effort": REASONING_LEVELS,
        "defaults": {},
        "hint": "Choose options supported by your model. Gufo checks artifact compatibility when loading.",
    },
    "qwen38_flash_next": {
        "label": "Qwen3.8-Flash-Next",
        "speculative": ("off", "mtp"),
        "reasoning_effort": REASONING_LEVELS,
        "defaults": {"think": "on", "reasoning_effort": "auto", "temperature": 1.0,
                     "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        "hint": "MTP needs a matching shared Q8_0 sidecar. Gufo checks projector compatibility when loading.",
    },
    "qwen38_27b": {
        "label": "Qwen3.8-27B",
        "speculative": ("off", "dflash2"),
        "reasoning_effort": REASONING_LEVELS,
        "defaults": {"think": "auto", "reasoning_effort": "auto"},
        "hint": "DFlash2 needs a matching draft and uses Gufo's adaptive defaults. Sampling remains editable.",
    },
    "qwen4_35b_a3b": {
        "label": "Qwen4-35B-A3B",
        "speculative": ("off", "mtp", "dflash2"),
        "reasoning_effort": ("auto", "low", "high", "xhigh"),
        "mtp_embedded": True,
        "defaults": {"think": "on", "reasoning_effort": "auto", "temperature": 1.0,
                     "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        "hint": "DFlash2 uses the Qwen4-35B-A3B drafter; MTP is built in. Auto thinking uses high; low requests shorter reasoning.",
    },
}


def validate_model_settings(settings):
    family = MODEL_FAMILIES[settings["model_family"]]
    if settings["speculative"] not in family["speculative"]:
        raise ValueError(f"{family['label']} does not support {settings['speculative']} speculative decoding.")
    if settings["reasoning_effort"] not in family["reasoning_effort"]:
        raise ValueError(f"Unsupported reasoning level for {family['label']}.")
    if settings["model_family"] == "gigachat4":
        max_context = MODEL_FAMILIES["gigachat4"]["max_context"]
        if settings["context"] and not 128 <= settings["context"] <= max_context:
            raise ValueError(f"GigaChat4 preview context must be 128..{max_context}, or 0 for {max_context}.")
        if settings["sessions"] != 1:
            raise ValueError("GigaChat4 preview supports one session.")
        if settings["cache_disk"]:
            raise ValueError("GigaChat4 preview does not support prefix disk caching.")
        if settings["mmproj"]:
            raise ValueError("GigaChat4 preview is text-only; clear the vision projector.")
