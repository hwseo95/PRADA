def load_moment(n_classes, n_channels, checkpoint="AutonLab/MOMENT-1-base"):
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(
        checkpoint,
        model_kwargs={"task_name": "classification", "n_channels": n_channels, "num_class": n_classes},
    )
    model.init()
    return model
