"""Tells flashes, cuts and switching letters from movement, by comparing the brightness of neighbouring frames.

Works on the `thumb` and `detail` pictures of `engine.Frame`. Loading torch is slow, so import this only when converting.
"""
import torch
import torch.nn.functional as F

import kernels


def _max_pool_sep(x, kh, kw, ph, pw):
    """Exact 2D max-pooling as two 1D passes."""
    return F.max_pool2d(F.max_pool2d(x, (1, kw), 1, (0, pw)), (kh, 1), 1, (ph, 0))


def _avg_pool_16(x):
    """Exact 16x16 stride-4 pad-8 average pooling as two 1D passes."""
    return F.avg_pool2d(F.avg_pool2d(x, (1, 16), (1, 4), (0, 8)), (16, 1), (4, 1), (8, 0))


def is_empty(thumb):
    """True for a frame of one flat level, such as black. There is no motion to generate from it."""
    return (thumb.amax() - thumb.amin()).item() < 12


def camera_shift(a, b):
    """How far the whole picture moved between two thumbs, in pixels (down, right)."""
    h, w = a.shape[-2:]
    spectrum = torch.fft.rfft2(b - b.mean()) * torch.fft.rfft2(a - a.mean()).conj()
    peak = torch.fft.irfft2(spectrum / (spectrum.abs() + 1e-6), (h, w)).flatten().argmax().item()
    dy, dx = divmod(peak, w)
    return (dy - h if dy > h // 2 else dy), (dx - w if dx > w // 2 else dx)


def _flash_after_pan(a, b):
    h, w = a.shape[-2:]
    dy, dx = camera_shift(a, b)
    if not (dy or dx) or abs(dy) > h * 0.4 or abs(dx) > w * 0.4:
        return True
    return jumps(a[..., max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)],
                 b[..., max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)])


def is_flash(a, b):
    """True when the picture jumps between dark and light in a way that movement cannot explain.

    The model turns a blinking title or a strobe into a half-visible smear, and its own cut detection
    misses many of them. A pixel counts as jumping when it is brighter or darker than everything near
    the same place in the other frame. A fast pan would look the same, so a hit is checked once more
    with the frames lined up. Takes two `Frame.thumb` pictures.
    """
    return jumps(a, b) and _flash_after_pan(a, b)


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
        rows_all = x[0, 0].unfold(0, h, 1)  # (2*reach+1, w+2*reach, h)
        for top in range(0, 2 * reach + 1, 7):
            # unfold(1, w, 1) -> (B, 2*reach+1, h, w), matching the exact (h, w) layout of y.
            shifted = rows_all[top:top + 7].unfold(1, w, 1).reshape(-1, 1, h, w)
            off = F.avg_pool2d(F.avg_pool2d((shifted - y).abs(), (1, 9), 1, (0, 4), count_include_pad=False),
                               (9, 1), 1, (4, 0), count_include_pad=False)
            best = torch.minimum(best, off.amin(0, keepdim=True))
        return (best > 30).float().mean().item()

    change = differ(a, b)
    return (max(differ(before, a), differ(b, after)) > 0.6 * change
            and missing(a, b) < 0.02 and missing(b, a) < 0.02)


def title_switches(a, b):
    """True when a white letter goes on or off next to others that stay, whatever moves behind them.

    Letters that stay keep their outline in place. The edge of a bright sky does not when the camera moves.
    Takes two `Frame.detail` pictures.
    """

    def edge(x):
        return -_max_pool_sep(-x, 5, 5, 2, 2) < 190

    change, low, high = (a - b).abs(), torch.minimum(a, b), torch.maximum(a, b)
    outline = ((change < 10) & (low > 220) & edge(a) & edge(b)).float()
    switch = (change > 90) & (high > 220) & (_max_pool_sep(outline, 41, 41, 20, 20) > 0)
    return switch.float().mean().item() > 0.0006


def goes_back(before, a, b, after):
    """True when the picture looks the same again right before or after, as with a strobe."""
    return bool((torch.minimum((a - after).abs().mean(), (before - b).abs().mean()) < 0.7 * (a - b).abs().mean()).item())


def _thumb_stats(x):
    return _max_pool_sep(x, 11, 11, 5, 5), -_max_pool_sep(-x, 11, 11, 5, 5)


def jump_maps(a, b, a_st=None, b_st=None):
    """How much brighter or darker each pixel is than everything near it in the other thumb, both ways."""
    ha, la = a_st or _thumb_stats(a)
    hb, lb = b_st or _thumb_stats(b)
    return torch.maximum(b - ha, la - b), torch.maximum(a - hb, lb - a)


def _jumps_flag(a, b, a_st=None, b_st=None):
    ha, la = a_st or _thumb_stats(a)
    hb, lb = b_st or _thumb_stats(b)
    if (k := kernels.get()) is not None:
        return k.thumb_jumps(a, b, ha, la, hb, lb)
    j0, j1 = torch.maximum(b - ha, la - b), torch.maximum(a - hb, lb - a)
    n = float(j0.numel())
    empty = ((a.amax() - a.amin()) < 12) | ((b.amax() - b.amin()) < 12)
    e_hit = ((j0 > 12).sum() > 0.01 * n) | ((j1 > 12).sum() > 0.01 * n)
    h_hit = ((j0 > 90).sum() > 0.008 * n) | ((j1 > 90).sum() > 0.008 * n)
    s_hit = ((j0 > 30).sum() > 0.1 * n) | ((j1 > 30).sum() > 0.1 * n)
    return torch.where(empty, e_hit, h_hit | s_hit)


def jumps(a, b):
    return bool(_jumps_flag(a, b).item())


def flash_mask(a, b, a_st=None, b_st=None):
    """The area that jumps between two thumbs, grown so that whole words are inside, and how much the rest differs."""
    # One word replacing another puts white letters next to white letters, which does not count as a jump.
    swap = ((a - b).abs() > 90) & (torch.maximum(a, b) > 220)
    m = _max_pool_sep(((torch.maximum(*jump_maps(a, b, a_st, b_st)) > 20) | swap).float(), 9, 31, 4, 15)
    m = -F.max_pool2d(F.max_pool2d(-F.pad(m, (15, 15, 4, 4), value=1.0), (1, 31), 1), (9, 1), 1)
    m = _max_pool_sep(m, 7, 7, 3, 3)
    rest = ((a - b).abs() * (1 - m)).sum() / (1 - m).sum().clamp(min=1)
    return F.avg_pool2d(m, 5, 1, 2), rest.item()


def _calm_grid(spots, changed):
    """Returns the 1/4-resolution calm spots mask, or None when no spot is calm."""
    share = F.avg_pool2d(changed.float(), 4)
    if (k := kernels.get()) is not None:
        number = k.ccl(spots)
        around = _max_pool_sep(number, 9, 9, 4, 4) * (1 - spots)
        calm = k.calm_filter(spots, number, around, share)
    else:
        number = (torch.arange(spots.numel(), device=spots.device, dtype=spots.dtype).reshape(spots.shape) + 1) * spots
        while True:
            prev = number
            for _ in range(8):
                number = F.max_pool2d(number, 3, 1, 1) * spots
            if torch.equal(number, prev):
                break
        around = (_max_pool_sep(number, 9, 9, 4, 4) * (1 - spots)).long().flatten()
        total = torch.bincount(around, share.flatten(), spots.numel() + 1) / torch.bincount(around, minlength=spots.numel() + 1)
        calm = (total < 0.1)[number.long()] * spots
    return calm if calm.any().item() else None


def calm_only(mask, changed):
    """The spots of `mask` that switch on their own, while the picture right around them stays the same.

    A video that shows every picture twice stands still before and after each change, so there everything that
    moves looks like a switch. A letter changes alone, an arm changes together with what is next to it.
    """
    calm = _calm_grid(F.max_pool2d(mask, 4), changed)
    return F.interpolate(calm, mask.shape[-2:]) if calm is not None else torch.zeros_like(mask)


def _switch_from_bright(before, a, b, after, diff_ab, bright, bwin, differ_sq=None):
    differ_sq = differ_sq or (lambda x, y: _avg_pool_16((x - y).square()))
    change = differ_sq(a, b)
    still = torch.minimum(torch.maximum(differ_sq(before, a), differ_sq(b, after)),
                          torch.maximum(differ_sq(before, b), differ_sq(a, after)))
    hit = (change > 625.0) & (still < 81.0) & (still < change * 0.0625) & bwin
    if not hit.any().item():
        return None
    # Everything those windows cover, in cells of 4 pixels.
    mask4 = F.max_pool2d(F.pad(hit.float(), (1, 2, 1, 2)), 4, 1)[..., :-1, :-1]
    dh, dw = a.shape[-2:]
    spots = mask4 if (mask4.shape[-2] * 4 == dh and mask4.shape[-1] * 4 == dw) else F.max_pool2d(F.interpolate(mask4, (dh, dw)), 4)
    calm = _calm_grid(spots, diff_ab > 20)
    if calm is None:
        return None
    mask = F.interpolate(calm, (dh, dw))
    # Dilating a 4x4-upscaled grid by 20 pixels is identical to dilating by 5 cells before upscaling.
    nearby = (F.interpolate(_max_pool_sep(calm, 11, 11, 5, 5), (dh, dw))
              if (calm.shape[-2] * 4 == dh and calm.shape[-1] * 4 == dw) else _max_pool_sep(mask, 41, 41, 20, 20))
    return torch.maximum(mask, _max_pool_sep((bright + (diff_ab < 10)) * nearby, 9, 9, 4, 4))


def switch_mask(before, a, b, after):
    """The area that switches between a and b instead of moving, or None: a typed letter, a word replaced by another.

    These are too small for `is_flash` or sit next to letters that are just as bright. What gives them away is
    that the same spot stands still on both sides of the change, or blinks back. Something that moves keeps
    changing. Takes four `Frame.detail` pictures.
    """
    diff_ab = (a - b).abs()
    bright = ((diff_ab > 77) & (torch.maximum(a, b) > 188)).float()
    bwin = _avg_pool_16(bright) > 0.15
    return _switch_from_bright(before, a, b, after, diff_ab, bright, bwin) if bwin.any().item() else None


def flash_source(near, partner, across, _stats=None):
    """What to generate from next to a flash, so that the picture keeps moving and only the flash switches.

    `near` is the closest original frame, `partner` the frame beyond the flash and `across` the frame on the
    other side of it. Returns the frame to pair with `near` and the area where `near` has to stay, or None
    when nothing fits, as at a cut.
    """
    stat = _stats or (lambda _: None)
    if is_empty(near.thumb):
        return None
    n_st = stat(near.thumb)
    if partner:
        p_st = stat(partner.thumb)
        if not (_jumps_flag(near.thumb, partner.thumb, n_st, p_st).item() and _flash_after_pan(near.thumb, partner.thumb)):
            mask, _ = flash_mask(near.thumb, partner.thumb, n_st, p_st)
            if mask.mean().item() < 0.35:
                return partner, mask
    if is_empty(across.thumb):
        return None
    mask, rest = flash_mask(near.thumb, across.thumb, n_st, stat(across.thumb))
    return (across, mask) if mask.mean().item() < 0.35 and rest < 3 else None


class Detector:
    """Reuses per-frame pooling and window differences and batches initial checks into one GPU sync."""

    def __init__(self, track_motion=False):
        self._thumbs, self._diffs, self._motion, self._track_motion = {}, {}, {}, track_motion

    def _stat(self, thumb):
        entry = self._thumbs.get(id(thumb))
        if entry is None:
            entry = (thumb, _thumb_stats(thumb))
            self._thumbs[id(thumb)] = entry
        return entry[1]

    def _motion_stat(self, detail):
        entry = self._motion.get(id(detail))
        if entry is None:
            s = max(1, round(min(detail.shape[-2:]) / 180))
            q = F.avg_pool2d(detail, s) if s > 1 else detail
            entry = (detail, q, _max_pool_sep(q, 7, 7, 3, 3), -_max_pool_sep(-q, 7, 7, 3, 3))
            self._motion[id(detail)] = entry
        return entry[1:]

    def _differ_sq(self, x, y):
        key = (id(x), id(y))
        entry = self._diffs.get(key)
        if entry is None:
            entry = (x, y, _avg_pool_16((x - y).square()))
            self._diffs[key] = entry
        return entry[2]

    def analyze_batch(self, pairs):
        """Analyzes a batch of `(before, a, b, after)` tuples with a single initial GPU sync.

        Returns `(flash, back, switch, sources, fast_motion)` per pair.
        """
        if not pairs:
            return []
        # Keep cached tensors alive until pruned here so Python cannot reuse an evicted tensor's id().
        live = {f for p in pairs for f in p if f is not None}
        live_t, live_d = {id(f.thumb) for f in live}, {id(f.detail) for f in live}
        self._thumbs = {k: v for k, v in self._thumbs.items() if k in live_t}
        self._diffs = {k: v for k, v in self._diffs.items() if k[0] in live_d and k[1] in live_d}
        if self._track_motion:
            self._motion = {k: v for k, v in self._motion.items() if k in live_d}

        staged, flags = [], []
        for before, a, b, after in pairs:
            j = _jumps_flag(a.thumb, b.thumb, self._stat(a.thumb), self._stat(b.thumb))
            if before and after:
                diff_ab = (a.detail - b.detail).abs()
                bright = ((diff_ab > 77) & (torch.maximum(a.detail, b.detail) > 188)).float()
                bwin = _avg_pool_16(bright) > 0.15
                has_b = bwin.any()
                staged.append((diff_ab, bright, bwin))
            else:
                has_b = j.new_zeros(())
                staged.append(None)
            if self._track_motion:
                qa, ha, la = self._motion_stat(a.detail)
                qb, hb, lb = self._motion_stat(b.detail)
                m = torch.maximum(torch.maximum(qa - hb, lb - qa), torch.maximum(qb - ha, la - qb)).clamp_(min=0)
                kh, kw = min(8, m.shape[-2]), min(8, m.shape[-1])
                fast = F.avg_pool2d(m, (kh, kw), (max(1, kh // 2), max(1, kw // 2))).amax() >= 12.0
            else:
                fast = j.new_zeros(())
            flags.extend((j, has_b, fast))

        bits = torch.stack(flags).bool().tolist()  # one GPU sync for the entire batch
        out = []
        for idx, (before, a, b, after) in enumerate(pairs):
            jumped, has_bright, fast = bits[3 * idx], bits[3 * idx + 1], bits[3 * idx + 2]
            around = (before.thumb, a.thumb, b.thumb, after.thumb) if before and after else None
            flash = _flash_after_pan(a.thumb, b.thumb) if jumped else False
            back = bool(around) and flash and goes_back(*around)
            if flash and around and not back:
                flash = not (is_fade(*around)
                             or is_movement(*around) and not title_switches(a.detail, b.detail))
            switch = (_switch_from_bright(before.detail, a.detail, b.detail, after.detail,
                                          *staged[idx], self._differ_sq)
                      if has_bright else None)
            sources = (flash_source(a, after, b, self._stat),
                       flash_source(b, before, a, self._stat)) if flash else None
            out.append((flash, back, switch, sources, fast))
        return out
