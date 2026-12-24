"""Pure geometry helpers shared by validation, the engine and mutation."""

from __future__ import annotations

DIR_VECTORS = {"h": (1, 0), "v": (0, 1), "d1": (1, 1), "d2": (1, -1)}


def in_bounds(x: int, y: int, w: int, h: int) -> bool:
    return 0 <= x < w and 0 <= y < h


def ortho_neighbors(cell: int, w: int, h: int) -> list[int]:
    x, y = cell % w, cell // w
    out = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = x + dx, y + dy
        if in_bounds(nx, ny, w, h):
            out.append(ny * w + nx)
    return out


def king_neighbors(cell: int, w: int, h: int) -> list[int]:
    x, y = cell % w, cell // w
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if in_bounds(nx, ny, w, h):
                out.append(ny * w + nx)
    return out


def ray_cells(cell: int, w: int, h: int, directions: list[tuple[int, int]]) -> list[list[int]]:
    """Cells along each ray from ``cell`` ordered nearest first."""
    x, y = cell % w, cell // w
    rays: list[list[int]] = []
    for dx, dy in directions:
        ray = []
        nx, ny = x + dx, y + dy
        while in_bounds(nx, ny, w, h):
            ray.append(ny * w + nx)
            nx += dx
            ny += dy
        rays.append(ray)
    return rays


def line_window_masks_wh(
    w: int,
    h: int,
    blocked_cells,
    k: int,
    directions,
) -> tuple[int, ...]:
    """All unblocked k-cell straight windows for given board geometry."""
    blocked = set(int(c) for c in blocked_cells)
    masks: list[int] = []
    for d in directions:
        dx, dy = DIR_VECTORS[d]
        for y in range(h):
            for x in range(w):
                cells = []
                ok = True
                for i in range(k):
                    nx, ny = x + i * dx, y + i * dy
                    if not in_bounds(nx, ny, w, h):
                        ok = False
                        break
                    c = ny * w + nx
                    if c in blocked:
                        ok = False
                        break
                    cells.append(c)
                if ok:
                    m = 0
                    for c in cells:
                        m |= 1 << c
                    masks.append(m)
    return tuple(sorted(set(masks)))


def line_window_masks(rs, spec=None) -> tuple[int, ...]:
    """All unblocked k-cell straight windows for a player's line objective."""
    if spec is None:
        from autogamer.legacy.schema import effective_player_rules

        spec = effective_player_rules(rs, 0)
    if spec.win_type != "line":
        return ()
    return line_window_masks_wh(rs.width, rs.height, rs.blocked, spec.k, spec.directions)


def group_components(rs, spec=None) -> list[list[int]]:
    """Connected components of unblocked cells (4- or 8-connected)."""
    if spec is None:
        from autogamer.legacy.schema import effective_player_rules

        spec = effective_player_rules(rs, 0)
    w, h = rs.width, rs.height
    blocked = set(rs.blocked)
    seen: set[int] = set()
    comps: list[list[int]] = []
    nbr = (lambda c: king_neighbors(c, w, h)) if spec.group_diagonal else (lambda c: ortho_neighbors(c, w, h))
    for c in range(w * h):
        if c in blocked or c in seen:
            continue
        stack = [c]
        seen.add(c)
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in nbr(cur):
                if nb not in blocked and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


def initial_bitboards(rs) -> tuple[int, int]:
    p0 = p1 = 0
    if rs.initial == "corners":
        p0 |= 1 << 0
        p1 |= 1 << (rs.n_cells - 1)
    elif rs.initial == "checker":
        blocked = set(rs.blocked)
        for c in range(rs.n_cells):
            if c in blocked:
                continue
            x, y = c % rs.width, c // rs.width
            if (x + y) % 2 == 0:
                p0 |= 1 << c
            else:
                p1 |= 1 << c
    return p0, p1


def has_line(board: int, masks: tuple[int, ...]) -> bool:
    for m in masks:
        if board & m == m:
            return True
    return False


def has_connection(board: int, w: int, h: int, player: int) -> bool:
    """Hex/Y-style edge connection: X connects top-bottom, O left-right.

    Connection uses orthogonal adjacency.  On a square grid opposite-colour
    orthogonal paths cannot cross without sharing a cell, so the two goals are
    mutually exclusive while still allowing rich blocking play.
    """
    if board == 0 or w < 2 or h < 2:
        return False
    if player == 0:
        starts = [x for x in range(w) if board & (1 << x)]
        target_row = h - 1

        def is_target(cell: int) -> bool:
            return cell // w == target_row
    else:
        starts = [y * w for y in range(h) if board & (1 << (y * w))]
        target_col = w - 1

        def is_target(cell: int) -> bool:
            return cell % w == target_col
    seen = 0
    stack = list(starts)
    while stack:
        cell = stack.pop()
        bit = 1 << cell
        if seen & bit:
            continue
        seen |= bit
        if is_target(cell):
            return True
        for nb in ortho_neighbors(cell, w, h):
            nbit = 1 << nb
            if (board & nbit) and not (seen & nbit):
                stack.append(nb)
    return False


def connection_path(board: int, w: int, h: int, player: int) -> int | None:
    """Return a bitmask of one winning connection path, or None."""
    if board == 0 or w < 2 or h < 2:
        return None
    if player == 0:
        starts = [x for x in range(w) if board & (1 << x)]
        target_row = h - 1

        def is_target(cell: int) -> bool:
            return cell // w == target_row
    else:
        starts = [y * w for y in range(h) if board & (1 << (y * w))]
        target_col = w - 1

        def is_target(cell: int) -> bool:
            return cell % w == target_col
    prev: dict[int, int] = {}
    stack = []
    seen = 0
    for c in starts:
        prev[c] = -1
        seen |= 1 << c
        stack.append(c)
    while stack:
        cell = stack.pop()
        if is_target(cell):
            mask = 0
            cur = cell
            while cur != -1:
                mask |= 1 << cur
                cur = prev[cur]
            return mask
        for nb in ortho_neighbors(cell, w, h):
            nbit = 1 << nb
            if (board & nbit) and not (seen & nbit):
                seen |= nbit
                prev[nb] = cell
                stack.append(nb)
    return None


def has_group(board: int, k: int, w: int, h: int, diagonal: bool) -> bool:
    if k <= 0:
        return False
    nbr = (lambda c: king_neighbors(c, w, h)) if diagonal else (lambda c: ortho_neighbors(c, w, h))
    remaining = board
    while remaining:
        lsb = remaining & -remaining
        start = lsb.bit_length() - 1
        stack = [start]
        seen = 1 << start
        remaining &= ~lsb
        size = 0
        while stack:
            cur = stack.pop()
            size += 1
            if size >= k:
                return True
            for nb in nbr(cur):
                bit = 1 << nb
                if remaining & bit and not (seen & bit):
                    seen |= bit
                    remaining &= ~bit
                    stack.append(nb)
    return False
