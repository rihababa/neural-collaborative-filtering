
import torch


def prepare_inputs(users, items, n_users, n_items):
    """
    Validate and prepare user and movie IDs.

    Supported shapes:
        users: [B] or [B, 1]
        items: [B] or [B, N]

    Returns:
        users and items with compatible shapes.
    """

    # 1. Check that inputs are PyTorch tensors
    if not isinstance(users, torch.Tensor):
        raise TypeError("users must be a PyTorch tensor")

    if not isinstance(items, torch.Tensor):
        raise TypeError("items must be a PyTorch tensor")

    # 2. Check that IDs use integer type required by embeddings
    if users.dtype != torch.long or items.dtype != torch.long:
        raise TypeError("User and item IDs must have dtype torch.long")

    # 3. Check input dimensions
    if users.dim() not in (1, 2):
        raise ValueError("users must have shape [B] or [B, 1]")

    if items.dim() not in (1, 2):
        raise ValueError("items must have shape [B] or [B, N]")

    # 4. Check that inputs are not empty
    if users.numel() == 0 or items.numel() == 0:
        raise ValueError("users and items cannot be empty")

    # 5. Convert one-dimensional inputs into two-dimensional inputs
    if users.dim() == 1:
        users = users.unsqueeze(1)

    if items.dim() == 1:
        items = items.unsqueeze(1)

    # 6. Check batch sizes
    if users.size(0) != items.size(0):
        raise ValueError("Users and items must have the same batch size")

    # 7. Each user must have one ID per row
    if users.size(1) != 1:
        raise ValueError("Each row must contain exactly one user ID")

    # 8. Check that IDs are within embedding ranges
    if torch.any(users < 0) or torch.any(users >= n_users):
        raise ValueError("User ID outside valid range")

    if torch.any(items < 0) or torch.any(items >= n_items):
        raise ValueError("Movie ID outside valid range")

    # 9. Expand each user to match the number of movies
    users = users.expand(-1, items.size(1))

    return users, items
