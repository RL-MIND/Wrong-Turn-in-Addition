import inspect


def filter_supported_kwargs(callable_obj, kwargs):
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return (dict(kwargs), {})
    params = signature.parameters.values()
    if any((param.kind == inspect.Parameter.VAR_KEYWORD for param in params)):
        return (dict(kwargs), {})
    supported_names = set(signature.parameters.keys())
    accepted = {}
    dropped = {}
    for key, value in kwargs.items():
        if key in supported_names:
            accepted[key] = value
        else:
            dropped[key] = value
    return (accepted, dropped)


def apply_chat_template_compat(tokenizer, messages, logger=None):
    if not hasattr(tokenizer, "apply_chat_template"):
        raise AttributeError("tokenizer 不支持 apply_chat_template，无法构造实验 prompt")
    template_kwargs = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    (accepted_kwargs, dropped_kwargs) = filter_supported_kwargs(
        tokenizer.apply_chat_template, template_kwargs
    )
    if dropped_kwargs and logger is not None:
        logger.info(f"apply_chat_template 跳过不兼容参数: {sorted(dropped_kwargs.keys())}")
    return tokenizer.apply_chat_template(messages, **accepted_kwargs)
