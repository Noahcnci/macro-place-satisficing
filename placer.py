import torch
from macro_place.benchmark import Benchmark


class Satisficing:
    def place(self, benchmark: Benchmark) -> torch.Tensor:
        placement = benchmark.macro_positions.clone()
        sizes = benchmark.macro_sizes
        cw = float(benchmark.canvas_width)
        ch = float(benchmark.canvas_height)

        hard_mask = benchmark.get_hard_macro_mask()
        movable_mask = benchmark.get_movable_mask()
        fixed_mask = benchmark.macro_fixed

        indices = torch.where(movable_mask & hard_mask)[0].tolist()
        indices.sort(key=lambda i: -sizes[i, 1].item())

        placed = set(torch.where(fixed_mask & hard_mask)[0].tolist())
        has_fixed_hard = len(placed) > 0
        gap = 0.001

        def collides(idx, cx, cy):
            w = sizes[idx, 0].item()
            h = sizes[idx, 1].item()
            lx, ux = cx - w / 2, cx + w / 2
            ly, uy = cy - h / 2, cy + h / 2
            for j in placed:
                if j == idx:
                    continue
                wj = sizes[j, 0].item()
                hj = sizes[j, 1].item()
                xj = placement[j, 0].item()
                yj = placement[j, 1].item()
                lxj, uxj = xj - wj / 2, xj + wj / 2
                lyj, uyj = yj - hj / 2, yj + hj / 2
                if not (lx >= uxj + gap or ux <= lxj - gap or ly >= uyj + gap or uy <= lyj - gap):
                    return True
            return False

        cursor_x = 0.0
        cursor_y = 0.0
        row_height = 0.0

        if not has_fixed_hard:
            for idx in indices:
                w = sizes[idx, 0].item()
                h = sizes[idx, 1].item()

                if cursor_x + w > cw:
                    cursor_x = 0.0
                    cursor_y += row_height + gap
                    row_height = 0.0

                if cursor_y + h > ch:
                    placement[idx, 0] = w / 2
                    placement[idx, 1] = h / 2
                    continue

                placement[idx, 0] = cursor_x + w / 2
                placement[idx, 1] = cursor_y + h / 2
                cursor_x += w + gap
                row_height = max(row_height, h)
            return placement

        for idx in indices:
            w = sizes[idx, 0].item()
            h = sizes[idx, 1].item()

            placed_ok = False
            start_y = cursor_y

            while not placed_ok and start_y + h <= ch:
                start_x = 0.0 if start_y > cursor_y else cursor_x

                while start_x + w <= cw:
                    cx = start_x + w / 2
                    cy = start_y + h / 2

                    if not collides(idx, cx, cy):
                        placement[idx, 0] = cx
                        placement[idx, 1] = cy
                        placed.add(idx)
                        placed_ok = True

                        if start_y == cursor_y:
                            cursor_x = start_x + w + gap
                            row_height = max(row_height, h)
                        else:
                            cursor_y = start_y
                            cursor_x = start_x + w + gap
                            row_height = h
                        break

                    next_x = start_x + 0.01
                    for j in placed:
                        hj = sizes[j, 1].item()
                        yj = placement[j, 1].item()
                        lyj, uyj = yj - hj / 2, yj + hj / 2
                        if not (start_y >= uyj + gap or start_y + h <= lyj - gap):
                            wj = sizes[j, 0].item()
                            xj = placement[j, 0].item()
                            uxj = xj + wj / 2
                            next_x = max(next_x, uxj + gap)
                    start_x = next_x

                if not placed_ok:
                    next_y = float("inf")
                    for j in placed:
                        hj = sizes[j, 1].item()
                        yj = placement[j, 1].item()
                        uyj = yj + hj / 2
                        if uyj > start_y + gap:
                            next_y = min(next_y, uyj + gap)
                    start_y = next_y if next_y != float("inf") else start_y + row_height + gap

            if not placed_ok:
                placement[idx, 0] = w / 2
                placement[idx, 1] = h / 2
                placed.add(idx)

        return placement
