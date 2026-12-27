"""Tells flashes, cuts and switching letters from movement, by comparing the brightness of neighbouring frames.

Works on the `thumb` and `detail` pictures of `engine.Frame`. Loading torch is slow, so import this only when converting.
"""
import torch
import torch.nn.functional as F


def is_empty(thumb):
    """True for a frame of one flat level, such as black. There is no motion to generate from it."""
    return (thumb.max() - thumb.min()).item() < 12


def camera_shift(a, b):
    """How far the whole picture moved between two thumbs, in pixels (down, right)."""
    h, w = a.shape[-2:]
    spectrum = torch.fft.rfft2(b - b.mean()) * torch.fft.rfft2(a - a.mean()).conj()
    peak = torch.fft.irfft2(spectrum / (spectrum.abs() + 1e-6), (h, w)).flatten().argmax().item()
    dy, dx = divmod(peak, w)
    return (dy - h if dy > h // 2 else dy), (dx - w if dx > w // 2 else dx)


def is_flash(a, b):
    """True when the picture jumps between dark and light in a way that movement cannot explain.

    The model turns a blinking title or a strobe into a half-visible smear, and its own cut detection
    misses many of them. A pixel counts as jumping when it is brighter or darker than everything near
    the same place in the other frame. A fast pan would look the same, so a hit is checked once more
    with the frames lined up. Takes two `Frame.thumb` pictures.
    """
    if not jumps(a, b):
        return False
    h, w = a.shape[-2:]
    dy, dx = camera_shift(a, b)
    if not (dy or dx) or abs(dy) > h * 0.4 or abs(dx) > w * 0.4:
        return True
    return jumps(a[..., max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)],
                 b[..., max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)])


def is_fade(before, a, b, after):
    """True when a and b are two steps of a fade, such as a transition to white.

    The whole picture gets lighter or darker, the step next to it goes the same way, and what is in the picture
    stays. At a cut some areas get lighter while others get darker.
    """
    way = (b - a).mean().item()

    def step(x, y):
        """How far the brightness goes the same way from x to y, or 0 when this is not a step of a fade."""
        d, dx, dy = y - x, x - x.mean(), y - y.mean()
        alike = (dx * dy).mean() / ((dx ** 2).mean() * (dy ** 2).mean()).sqrt().clamp(min=1e-3)
        against = ((d if way < 0 else -d) > 8).float().mean()
        return d.mean().item() * (1 if way > 0 else -1) if alike > 0.4 and against < 0.05 else 0

    return step(a, b) > 5 and max(step(before, a), step(b, after)) > 0.3 * abs(way)


def is_movement(before, a, b, after):
    """True when the jump between a and b is something that moves fast: a waving hand, a whip pan.

    The picture keeps changing about as much before or after, and what is in one frame can be found somewhere near
    in the other. A title that switches on is nowhere in the frame before.
    """

    def differ(x, y):
        return (x - y).abs().mean().item()

    def missing(x, y, reach=24):
        """The share of y that looks like nothing within `reach` pixels in x."""
        h, w = y.shape[-2:]
        x, best = F.pad(x, (reach,) * 4, mode="replicate"), torch.full_like(y, 255)
        for top in range(2 * reach + 1):
            shifted = x[0, 0, top:top + h].unfold(-1, w, 1).permute(1, 0, 2)[:, None]
            off = F.avg_pool2d((shifted - y).abs(), 9, 1, 4, count_include_pad=False)
            best = torch.minimum(best, off.amin(0, keepdim=True))
        return (best > 30).float().mean().item()

    change = differ(a, b)
    return (max(differ(before, a), differ(b, after)) > 0.6 * change
            and max(missing(a, b), missing(b, a)) < 0.02)


def title_switches(a, b):
    """True when a white letter goes on or off next to others that stay, whatever moves behind them.

    Letters that stay keep their outline in place. The edge of a bright sky does not when the camera moves.
    Takes two `Frame.detail` pictures.
    """

    def edge(x):
        return -F.max_pool2d(-x, 5, 1, 2) < 190

    change, low, high = (a - b).abs(), torch.minimum(a, b), torch.maximum(a, b)
    outline = ((change < 10) & (low > 220) & edge(a) & edge(b)).float()
    switch = (change > 90) & (high > 220) & (F.max_pool2d(outline, 41, 1, 20) > 0)
    return switch.float().mean().item() > 0.0006


def goes_back(before, a, b, after):
    """True when the picture looks the same again right before or after, as with a strobe."""
    return bool(min((a - after).abs().mean(), (before - b).abs().mean()) < 0.7 * (a - b).abs().mean())


def jump_maps(a, b):
    """How much brighter or darker each pixel is than everything near it in the other thumb, both ways."""
    near = {"kernel_size": 11, "stride": 1, "padding": 5}

    def jump(x, y):
        return torch.maximum(y - F.max_pool2d(x, **near), -F.max_pool2d(-x, **near) - y)

    return jump(a, b), jump(b, a)


def jumps(a, b):
    both = jump_maps(a, b)
    if is_empty(a) or is_empty(b):  # any title stands out against nothing, even a dark one
        return max((j > 12).float().mean().item() for j in both) > 0.01
    hard = max((j > 90).float().mean().item() for j in both)  # a small area, strongly: a title
    soft = max((j > 30).float().mean().item() for j in both)  # a large area, less strongly: a strobe
    return hard > 0.008 or soft > 0.1


def flash_mask(a, b):
    """The area that jumps between two thumbs, grown so that whole words are inside, and how much the rest differs."""
    close = {"kernel_size": (9, 31), "stride": 1}
    # One word replacing another puts white letters next to white letters, which does not count as a jump.
    swap = ((a - b).abs() > 90) & (torch.maximum(a, b) > 220)
    m = F.max_pool2d(((torch.maximum(*jump_maps(a, b)) > 20) | swap).float(), padding=(4, 15), **close)
    m = -F.max_pool2d(-F.pad(m, (15, 15, 4, 4), value=1.0), **close)
    m = F.max_pool2d(m, 7, 1, 3)
    rest = ((a - b).abs() * (1 - m)).sum() / (1 - m).sum().clamp(min=1)
    return F.avg_pool2d(m, 5, 1, 2), rest.item()


def calm_only(mask, changed):
    """The spots of `mask` that switch on their own, while the picture right around them stays the same.

    A video that shows every picture twice stands still before and after each change, so there everything that
    moves looks like a switch. A letter changes alone, an arm changes together with what is next to it.
    """
    # Number the spots on a grid of 4 pixels: every cell takes the highest number among its neighbours.
    spots = F.max_pool2d(mask, 4)
    number = (torch.arange(spots.numel(), device=mask.device).reshape(spots.shape) + 1) * spots
    while True:
        spread = F.max_pool2d(number, 3, 1, 1) * spots
        if torch.equal(spread, number):
            break
        number = spread
    around = (F.max_pool2d(number, 9, 1, 4) * (1 - spots)).long().flatten()
    share = F.avg_pool2d(changed.float(), 4).flatten()
    total = torch.bincount(around, share, spots.numel() + 1) / torch.bincount(around, minlength=spots.numel() + 1)
    calm = (total < 0.1)[number.long()] * spots
    return F.interpolate(calm, mask.shape[-2:])


def switch_mask(before, a, b, after):
    """The area that switches between a and b instead of moving, or None: a typed letter, a word replaced by another.

    These are too small for `is_flash` or sit next to letters that are just as bright. What gives them away is
    that the same spot stands still on both sides of the change, or blinks back. Something that moves keeps
    changing. Takes four `Frame.detail` pictures.
    """
    bright = (((a - b).abs() > 77) & (torch.maximum(a, b) > 188)).float()
    if not bright.any():
        return None

    def differ(x, y):
        """In windows of 16 pixels, 4 apart."""
        return F.avg_pool2d((x - y) ** 2, 16, 4, 8).sqrt()

    change = differ(a, b)
    still = torch.minimum(torch.maximum(differ(before, a), differ(b, after)),
                          torch.maximum(differ(before, b), differ(a, after)))
    hit = (change > 25) & (still < 9) & (still < change / 4) & (F.avg_pool2d(bright, 16, 4, 8) > 0.15)
    if not hit.any():
        return None
    # Everything those windows cover, in cells of 4 pixels.
    mask = F.max_pool2d(F.pad(hit.float(), (1, 2, 1, 2)), 4, 1)[..., :-1, :-1]
    mask = F.interpolate(mask, a.shape[-2:])
    # A window that also holds the letter typed just before does not stand still, so add what is left of this one,
    # and whatever stays the same around it, because the model smears that too.
    stays = (a - b).abs() < 10
    mask = calm_only(mask, (a - b).abs() > 20)
    nearby = F.max_pool2d(mask, 41, 1, 20)
    return torch.maximum(mask, F.max_pool2d((bright + stays) * nearby, 9, 1, 4))


def flash_source(near, partner, across):
    """What to generate from next to a flash, so that the picture keeps moving and only the flash switches.

    `near` is the closest original frame, `partner` the frame beyond the flash and `across` the frame on the
    other side of it. Returns the frame to pair with `near` and the area where `near` has to stay, or None
    when nothing fits, as at a cut.
    """
    if is_empty(near.thumb):
        return None
    if partner and not is_flash(near.thumb, partner.thumb):
        mask, _ = flash_mask(near.thumb, partner.thumb)
        if mask.mean().item() < 0.35:
            return partner, mask
    if is_empty(across.thumb):
        return None
    mask, rest = flash_mask(near.thumb, across.thumb)
    return (across, mask) if mask.mean().item() < 0.35 and rest < 3 else None
