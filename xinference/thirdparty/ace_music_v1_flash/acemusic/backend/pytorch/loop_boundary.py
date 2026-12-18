"""Loop boundary shared by the PyTorch backends."""


def inject(state, decay, write, epsilon):
    """For orthogonal injection, remove the retained state's component along the first write."""
    retained = state * decay
    if epsilon is not None:
        value, anchor = retained.float(), write.float()
        coefficient = (value * anchor).sum(dim=-1, keepdim=True) / (
            anchor.square().sum(dim=-1, keepdim=True) + epsilon
        )
        retained = (value - coefficient * anchor).to(retained.dtype)
    return retained + write
