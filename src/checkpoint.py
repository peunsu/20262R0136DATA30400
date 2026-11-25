import torch


def load_checkpoint(path, model, optimizer, scheduler):
    if not path.exists():
        return 0
    state = torch.load(path, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    print(f"resumed from epoch {state['epoch']}", flush=True)
    return state["epoch"]


def save_checkpoint(path, model, optimizer, scheduler, epoch):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "epoch": epoch,
        },
        tmp,
    )
    tmp.replace(path)
    print(f"checkpoint saved after epoch {epoch}", flush=True)
