import torch


def replace_repeats(windows):
    if windows.ndim != 3 or windows.shape[1:] != (8, 2):
        raise ValueError('Expected [batch, 8, 2] normalized windows')
    left, right = windows.unbind(-1)
    inter = (torch.minimum(right[:, None], right[:, :, None]) -
             torch.maximum(left[:, None], left[:, :, None])).clamp_min(0)
    span = (torch.maximum(right[:, None], right[:, :, None]) -
            torch.minimum(left[:, None], left[:, :, None])).clamp_min(1e-6)
    later = (inter / span > 1 - 1 / windows.size(1)).tril(-1)
    enabled = (later.sum(1) >= 2).any(1, keepdim=True)
    marked = enabled & later.any(2)
    count = marked.sum(1, keepdim=True)
    offset = (marked.long().cumsum(1) - 1).float() / (count - 1).clamp_min(1)
    length = (right - left) / (count + 1)
    start = left + (right - left - length) * offset
    subwindows = torch.stack((start, start + length), -1).clamp(0, 1)
    return torch.where(marked[:, :, None], subwindows, windows), marked


def adapt_centers(center, width):
    raw = torch.stack((center - width / 2, center + width / 2), -1)
    windows, marked = replace_repeats(raw.reshape(-1, 8, 2).clamp(0, 1))
    left, right = windows.unbind(-1)
    return (torch.where(marked.flatten(), ((left + right) / 2).flatten(), center.flatten()).view_as(center),
            torch.where(marked.flatten(), (right - left).flatten(), width.flatten()).view_as(width))
