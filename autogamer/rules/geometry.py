"""Pure geometry helpers shared by validation, the engine and mutation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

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


def _board_parts(rs: Any) -> tuple[int, int, tuple[int, ...]]:
    """Accept either a canonical program dict or a legacy Ruleset-like object."""
    if isinstance(rs, dict):
        board = rs.get("board") or {}
        return (
            int(board.get("width", 3)),
            int(board.get("height", 3)),
            tuple(int(c) for c in board.get("blocked") or ()),
        )
    return int(rs.width), int(rs.height), tuple(int(c) for c in rs.blocked)


def _spec_attr(spec: Any, name: str, default: Any = None) -> Any:
    if isinstance(spec, dict):
        return spec.get(name, default)
    return getattr(spec, name, default)


def _player_spec(rs: Any, spec: Any, player: int = 0) -> Any:
    if spec is not None:
        return spec
    if isinstance(rs, dict):
        players = rs.get("players") or []
        if not players:
            return {}
        return players[min(player, len(players) - 1)]
    nested = getattr(rs, f"p{player}_rules", None)
    if nested is not None:
        return nested
    return SimpleNamespace(
        win_type=getattr(rs, "win_type", "line"),
        k=getattr(rs, "k", 3),
        directions=getattr(rs, "directions", ("h", "v", "d1", "d2")),
        group_diagonal=getattr(rs, "group_diagonal", False),
    )


def line_window_masks(rs: Any, spec: Any = None) -> tuple[int, ...]:
    """All unblocked k-cell straight windows for a player's line objective."""
    w, h, blocked = _board_parts(rs)
    spec = _player_spec(rs, spec, 0)
    if _spec_attr(spec, "win_type", "line") != "line":
        return ()
    return line_window_masks_wh(
        w,
        h,
        blocked,
        int(_spec_attr(spec, "k", 3)),
        tuple(_spec_attr(spec, "directions", ()) or ()),
    )


def group_components_wh(
    w: int, h: int, blocked_cells, group_diagonal: bool
) -> list[list[int]]:
    """Connected components of unblocked cells (4- or 8-connected)."""
    blocked = set(int(c) for c in blocked_cells)
    seen: set[int] = set()
    comps: list[list[int]] = []
    nbr = (
        (lambda c: king_neighbors(c, w, h))
        if group_diagonal
        else (lambda c: ortho_neighbors(c, w, h))
    )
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


def group_components(rs: Any, spec: Any = None) -> list[list[int]]:
    """Connected components of unblocked cells (4- or 8-connected)."""
    w, h, blocked = _board_parts(rs)
    spec = _player_spec(rs, spec, 0)
    diag = bool(_spec_attr(spec, "group_diagonal", False))
    return group_components_wh(w, h, blocked, diag)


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


HEX_AXES: dict[str, tuple[int, int]] = {"h": (1, 0), "d1": (0, 1), "d2": (1, -1)}
_HEX_RAY_DIRS = ((1, 0), (0, 1), (1, -1), (-1, 0), (0, -1), (-1, 1))
_ORTHO_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_KING_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def hex_to_axial(cell: int, w: int, h: int) -> tuple[int, int]:
    x, y = cell % w, cell // w
    return x - (y - (y & 1)) // 2, y


def axial_to_hex(q: int, r: int, w: int, h: int) -> int | None:
    y = r
    x = q + (r - (r & 1)) // 2
    if 0 <= x < w and 0 <= y < h:
        return y * w + x
    return None


def hex_neighbors(cell: int, w: int, h: int) -> list[int]:
    """Six neighbours of an odd-r offset hex cell in row-major indexing."""
    x, y = cell % w, cell // w
    odd = y & 1
    if odd:
        offsets = ((1, 0), (-1, 0), (1, -1), (0, -1), (1, 1), (0, 1))
    else:
        offsets = ((1, 0), (-1, 0), (0, -1), (-1, -1), (0, 1), (-1, 1))
    out: list[int] = []
    for dx, dy in offsets:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h:
            out.append(ny * w + nx)
    return out


def hex_rays(cell: int, w: int, h: int) -> list[list[int]]:
    q, r = hex_to_axial(cell, w, h)
    rays: list[list[int]] = []
    for dq, dr in _HEX_RAY_DIRS:
        ray: list[int] = []
        step = 1
        while True:
            c = axial_to_hex(q + dq * step, r + dr * step, w, h)
            if c is None:
                break
            ray.append(c)
            step += 1
        rays.append(ray)
    return rays


class BoardTopology:
    """Compiled geometry for square, hex (odd-r offset) or graph boards."""

    def __init__(
        self,
        width: int,
        height: int,
        blocked_cells=(),
        topology: str = "square",
        edges=(),
    ):
        self.topology = str(topology or "square")
        self.w = int(width)
        self.h = int(height)
        self.n = self.w * self.h
        self.blocked = {int(c) for c in (blocked_cells or ())}
        self.edges = tuple(
            sorted({tuple(sorted((int(a), int(b)))) for a, b in (edges or ())})
        )
        raw_ortho: list[list[int]] = []
        raw_king: list[list[int]] = []
        if self.topology == "hex":
            for c in range(self.n):
                nb = hex_neighbors(c, self.w, self.h)
                raw_ortho.append(nb)
                raw_king.append(list(nb))
        elif self.topology == "graph":
            adj: list[list[int]] = [[] for _ in range(self.n)]
            for a, b in self.edges:
                if 0 <= a < self.n and 0 <= b < self.n and a != b:
                    adj[a].append(b)
                    adj[b].append(a)
            for c in range(self.n):
                nb = sorted(set(adj[c]))
                raw_ortho.append(nb)
                raw_king.append(list(nb))
        else:
            for c in range(self.n):
                raw_ortho.append(ortho_neighbors(c, self.w, self.h))
                raw_king.append(king_neighbors(c, self.w, self.h))
        # Filter blocked cells out of primary adjacency for all callers.
        self.neighbors = tuple(
            tuple(nb for nb in raw_ortho[c] if nb not in self.blocked)
            for c in range(self.n)
        )
        self.king_neighbors = tuple(
            tuple(nb for nb in raw_king[c] if nb not in self.blocked)
            for c in range(self.n)
        )
        if self.topology == "square":
            self.axis_rays = tuple(
                tuple(tuple(r) for r in ray_cells(c, self.w, self.h, list(_ORTHO_DIRS)))
                for c in range(self.n)
            )
            self.king_rays = tuple(
                tuple(tuple(r) for r in ray_cells(c, self.w, self.h, list(_KING_DIRS)))
                for c in range(self.n)
            )
        elif self.topology == "hex":
            self.axis_rays = tuple(
                tuple(tuple(r) for r in hex_rays(c, self.w, self.h)) for c in range(self.n)
            )
            self.king_rays = self.axis_rays
        else:
            self.axis_rays = tuple(() for _ in range(self.n))
            self.king_rays = tuple(() for _ in range(self.n))

    def line_window_masks(self, k: int, directions) -> tuple[int, ...]:
        dirs = tuple(str(d) for d in (directions or ()))
        if self.topology == "square":
            return line_window_masks_wh(self.w, self.h, self.blocked, int(k), dirs)
        if self.topology == "graph":
            kk = int(k)
            if kk < 2:
                return ()
            masks_g: set[int] = set()

            def walk(cur: int, visited: int, depth: int) -> None:
                if depth == kk:
                    masks_g.add(visited)
                    return
                for nb in self.neighbors[cur]:
                    nbit = 1 << nb
                    if not (visited & nbit):
                        walk(nb, visited | nbit, depth + 1)

            for start in range(self.n):
                if start in self.blocked:
                    continue
                walk(start, 1 << start, 1)
            return tuple(sorted(masks_g))
        if self.topology != "hex":
            return ()
        masks: list[int] = []
        k = int(k)
        if k <= 0:
            return ()
        seen: set[int] = set()
        for d in dirs:
            axis = HEX_AXES.get(d)
            if axis is None:
                continue
            dq, dr = axis
            for c in range(self.n):
                if c in self.blocked:
                    continue
                q, r = hex_to_axial(c, self.w, self.h)
                cells: list[int] = []
                ok = True
                for i in range(k):
                    nc = axial_to_hex(q + dq * i, r + dr * i, self.w, self.h)
                    if nc is None or nc in self.blocked:
                        ok = False
                        break
                    cells.append(nc)
                if ok:
                    m = 0
                    for nc in cells:
                        m |= 1 << nc
                    if m not in seen:
                        seen.add(m)
                        masks.append(m)
        return tuple(sorted(masks))

    def edge_cells(self, edge: str) -> list[int]:
        if edge == "top":
            return list(range(self.w))
        if edge == "bottom":
            return [(self.h - 1) * self.w + x for x in range(self.w)]
        if edge == "left":
            return [y * self.w for y in range(self.h)]
        if edge == "right":
            return [y * self.w + (self.w - 1) for y in range(self.h)]
        raise ValueError(f"unknown edge {edge!r}")

    def cell_on_edge(self, cell: int, edge: str) -> bool:
        x, y = cell % self.w, cell // self.w
        if edge == "top":
            return y == 0
        if edge == "bottom":
            return y == self.h - 1
        if edge == "left":
            return x == 0
        if edge == "right":
            return x == self.w - 1
        raise ValueError(f"unknown edge {edge!r}")

    def connection_sets(self, player: int, spec: Any = None) -> tuple[list[int], list[int]]:
        """Return (source_cells, target_cells) for a player's connect objective."""
        from_cells = _spec_attr(spec, "connect_from", None) if spec is not None else None
        to_cells = _spec_attr(spec, "connect_to", None) if spec is not None else None
        default_src, default_tgt = (
            (self.edge_cells("top"), self.edge_cells("bottom"))
            if int(player) == 0
            else (self.edge_cells("left"), self.edge_cells("right"))
        )
        src = [int(c) for c in from_cells] if from_cells else default_src
        tgt = [int(c) for c in to_cells] if to_cells else default_tgt
        return src, tgt




def has_connection_cells(
    board: int,
    starts: list[int],
    targets: list[int],
    neighbors,
) -> bool:
    if board == 0 or not starts or not targets:
        return False
    target_set = set(int(c) for c in targets)
    stack = [int(c) for c in starts if board & (1 << int(c))]
    seen = 0
    while stack:
        cell = stack.pop()
        bit = 1 << cell
        if seen & bit:
            continue
        seen |= bit
        if cell in target_set:
            return True
        for nb in neighbors[cell]:
            nbit = 1 << nb
            if (board & nbit) and not (seen & nbit):
                stack.append(nb)
    return False


def connection_path_cells(
    board: int,
    starts: list[int],
    targets: list[int],
    neighbors,
) -> int | None:
    if board == 0 or not starts or not targets:
        return None
    target_set = set(int(c) for c in targets)
    prev: dict[int, int] = {}
    seen = 0
    stack: list[int] = []
    for c in starts:
        c = int(c)
        if board & (1 << c) and not (seen & (1 << c)):
            prev[c] = -1
            seen |= 1 << c
            stack.append(c)
    while stack:
        cell = stack.pop()
        if cell in target_set:
            mask = 0
            cur = cell
            while cur != -1:
                mask |= 1 << cur
                cur = prev[cur]
            return mask
        for nb in neighbors[cell]:
            nbit = 1 << nb
            if (board & nbit) and not (seen & nbit):
                seen |= nbit
                prev[nb] = cell
                stack.append(nb)
    return None


def has_group_adj(board: int, k: int, neighbors) -> bool:
    if k <= 0:
        return False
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
            for nb in neighbors[cur]:
                bit = 1 << nb
                if remaining & bit and not (seen & bit):
                    seen |= bit
                    remaining &= ~bit
                    stack.append(nb)
    return False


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
