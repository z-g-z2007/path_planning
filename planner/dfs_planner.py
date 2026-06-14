"""DFS 深度优先搜索路径规划器
特点：沿一条路径深入探索，碰壁则回溯，路径有明显蜿蜒感
标记风格：螺旋/蜿蜒路径 + 回溯节点标记
"""
import math
import time


class DFSPlanner:
    method_name = "DFS"
    method_desc = "DFS 深度优先搜索"
    path_color = (50, 180, 100)      # 翠绿色
    path_alt_color = (120, 230, 150)   # 浅翠绿
    marker_style = "spiral"          # 标记风格：螺旋蜿蜒
    band_color = (180, 255, 200)   # 路径带颜色

    def __init__(self, obstacles, map_width=20, map_height=20, grid_size=0.3):
        self.obstacles = obstacles
        self.map_width = map_width
        self.map_height = map_height
        self.grid_size = grid_size

        self.wheelbase = 0.3
        self.max_steer = math.pi / 5
        self.min_turn_radius = self.wheelbase / math.tan(self.max_steer)
        self.turn_radius = self.min_turn_radius * 2.0

        self.cols = int(map_width / grid_size) + 2
        self.rows = int(map_height / grid_size) + 2

        self.obs_grid = [[False] * self.rows for _ in range(self.cols)]
        for obs in obstacles:
            gx0 = max(0, int(obs.x / grid_size))
            gy0 = max(0, int(obs.y / grid_size))
            gx1 = min(self.cols - 1, int((obs.x + obs.w) / grid_size))
            gy1 = min(self.rows - 1, int((obs.y + obs.h) / grid_size))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    self.obs_grid[gx][gy] = True

        self._margin_grids = {}

    def _get_safe_grid(self, margin):
        key = round(margin * 100)
        if key in self._margin_grids:
            return self._margin_grids[key]
        cells = max(1, int(math.ceil(margin / self.grid_size)))
        grid = [[True] * self.rows for _ in range(self.cols)]
        min_cell_x = int(math.ceil(margin / self.grid_size))
        max_cell_x = int((self.map_width - margin) / self.grid_size)
        min_cell_y = int(math.ceil(margin / self.grid_size))
        max_cell_y = int((self.map_height - margin) / self.grid_size)
        for gx in range(self.cols):
            for gy in range(self.rows):
                if gx < min_cell_x or gx > max_cell_x or gy < min_cell_y or gy > max_cell_y:
                    grid[gx][gy] = False
                    continue
                safe = True
                for dx in range(-cells, cells + 1):
                    nx = gx + dx
                    if nx < 0 or nx >= self.cols:
                        safe = False
                        break
                    found_obs = False
                    for dy in range(-cells, cells + 1):
                        ny = gy + dy
                        if ny < 0 or ny >= self.rows:
                            safe = False
                            found_obs = True
                            break
                        if self.obs_grid[nx][ny]:
                            safe = False
                            found_obs = True
                            break
                    if found_obs:
                        break
                grid[gx][gy] = safe
        self._margin_grids[key] = grid
        return grid

    def cell_safe(self, gx, gy, safe_grid):
        if gx < 0 or gx >= self.cols or gy < 0 or gy >= self.rows:
            return False
        return safe_grid[gx][gy]

    def cell_to_world(self, gx, gy):
        return (gx * self.grid_size, gy * self.grid_size)

    def world_to_cell(self, x, y):
        return (int(x / self.grid_size), int(y / self.grid_size))

    def line_safe_fast(self, gx0, gy0, gx1, gy1, safe_grid):
        dx = abs(gx1 - gx0)
        dy = abs(gy1 - gy0)
        sx = 1 if gx0 < gx1 else -1
        sy = 1 if gy0 < gy1 else -1
        err = dx - dy
        gx, gy = gx0, gy0
        steps = 0
        max_steps = dx + dy + 2
        while steps < max_steps:
            if not self.cell_safe(gx, gy, safe_grid):
                return False
            if gx == gx1 and gy == gy1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                gx += sx
            if e2 < dx:
                err += dx
                gy += sy
            steps += 1
        return True

    def check_line_has_margin(self, x1, y1, x2, y2, margin):
        safe_grid = self._get_safe_grid(margin)
        gx0, gy0 = self.world_to_cell(x1, y1)
        gx1, gy1 = self.world_to_cell(x2, y2)
        return self.line_safe_fast(gx0, gy0, gx1, gy1, safe_grid)

    def check_point_has_margin(self, px, py, margin):
        gx, gy = self.world_to_cell(px, py)
        if gx < 0 or gx >= self.cols or gy < 0 or gy >= self.rows:
            return False
        grid = self._get_safe_grid(margin)
        return grid[gx][gy]

    def _point_safe_rough(self, px, py, margin):
        return self.check_point_has_margin(px, py, margin)

    def simplify_path(self, path, min_step=0.6):
        if path is None or len(path) < 3:
            return path
        simplified = [path[0]]
        n = len(path)
        i = 1
        while i < n - 1:
            prev_p = simplified[-1]
            curr_p = path[i]
            dist = math.hypot(curr_p[0] - prev_p[0], curr_p[1] - prev_p[1])
            v_in = (curr_p[0] - prev_p[0], curr_p[1] - prev_p[1])
            d_in = math.hypot(v_in[0], v_in[1])
            is_turn = False
            if d_in > 0.05 and i + 1 < n:
                v_out = (path[i + 1][0] - curr_p[0], path[i + 1][1] - curr_p[1])
                d_out = math.hypot(v_out[0], v_out[1])
                if d_out > 0.05:
                    dot_val = (v_in[0] * v_out[0] + v_in[1] * v_out[1]) / (d_in * d_out)
                    dot_val = max(-1.0, min(1.0, dot_val))
                    ang = math.acos(dot_val)
                    if ang > 0.4:
                        is_turn = True
            if is_turn or dist > min_step:
                simplified.append(curr_p)
            i += 1
        simplified.append(path[-1])
        return simplified

    def create_arc_between_lines(self, p_prev, p_curr, p_next, R, margin):
        v1x = p_curr[0] - p_prev[0]
        v1y = p_curr[1] - p_prev[1]
        d1 = math.hypot(v1x, v1y)
        if d1 < 0.15:
            return None
        v2x = p_next[0] - p_curr[0]
        v2y = p_next[1] - p_curr[1]
        d2 = math.hypot(v2x, v2y)
        if d2 < 0.15:
            return None
        u1x, u1y = v1x / d1, v1y / d1
        u2x, u2y = v2x / d2, v2y / d2
        dot_val = u1x * u2x + u1y * u2y
        dot_val = max(-1.0, min(1.0, dot_val))
        angle_between = math.acos(dot_val)
        if angle_between > math.pi - 0.3:
            return None
        turn_angle = math.pi - angle_between
        tan_half = math.tan(turn_angle / 2.0)
        if tan_half < 0.02:
            return None
        tangent_dist = R / tan_half
        max_tangent = min(d1, d2) * 0.45
        if tangent_dist > max_tangent:
            tangent_dist = max_tangent
            actual_R = tangent_dist * tan_half
            if actual_R < self.min_turn_radius:
                return None
            R = actual_R
        arc_start = (p_curr[0] - u1x * tangent_dist, p_curr[1] - u1y * tangent_dist)
        arc_end = (p_curr[0] + u2x * tangent_dist, p_curr[1] + u2y * tangent_dist)
        bisect_x = u1x + u2x
        bisect_y = u1y + u2y
        bd = math.hypot(bisect_x, bisect_y)
        if bd < 0.001:
            return None
        bisect_x, bisect_y = bisect_x / bd, bisect_y / bd
        center_to_corner = R / math.sin(turn_angle / 2.0)
        center = (p_curr[0] + bisect_x * center_to_corner,
                  p_curr[1] + bisect_y * center_to_corner)
        r1 = math.hypot(arc_start[0] - center[0], arc_start[1] - center[1])
        r2 = math.hypot(arc_end[0] - center[0], arc_end[1] - center[1])
        if abs(r1 - R) > R * 0.2 or abs(r2 - R) > R * 0.2:
            return None
        angle_start = math.atan2(arc_start[1] - center[1], arc_start[0] - center[0])
        angle_end = math.atan2(arc_end[1] - center[1], arc_end[0] - center[0])
        delta = angle_end - angle_start
        while delta > math.pi:
            delta -= 2 * math.pi
        while delta < -math.pi:
            delta += 2 * math.pi
        arc_length = abs(R * delta)
        num_points = max(3, int(arc_length / 0.15))
        points = []
        for i in range(1, num_points):
            t = i / num_points
            ang = angle_start + delta * t
            px = center[0] + R * math.cos(ang)
            py = center[1] + R * math.sin(ang)
            if not self._point_safe_rough(px, py, margin):
                return None
            points.append((px, py))
        return points, arc_start, arc_end

    def dfs_search(self, start, goal, margin, time_limit=2.0, max_iter=50000):
        safe_grid = self._get_safe_grid(margin)
        gx0, gy0 = self.world_to_cell(start[0], start[1])
        gx1, gy1 = self.world_to_cell(goal[0], goal[1])

        if not self.cell_safe(gx0, gy0, safe_grid):
            for r in range(1, 20):
                for dx in range(-r, r + 1):
                    for dy in range(-r, r + 1):
                        if self.cell_safe(gx0 + dx, gy0 + dy, safe_grid):
                            gx0 += dx
                            gy0 += dy
                            break
                    else:
                        continue
                    break
                else:
                    continue
                break

        if not self.cell_safe(gx1, gy1, safe_grid):
            for r in range(1, 30):
                for dx in range(-r, r + 1):
                    for dy in range(-r, r + 1):
                        if self.cell_safe(gx1 + dx, gy1 + dy, safe_grid):
                            gx1 += dx
                            gy1 += dy
                            break
                    else:
                        continue
                    break
                else:
                    continue
                break

        start_cell = (gx0, gy0)
        goal_tolerance_cells = 1
        t0 = time.time()

        stack = [(start_cell, None, 0)]
        visited = {}
        found = False
        goal_cell_reached = start_cell

        # 有偏向性的方向：先尝试朝向目标的方向
        base_dirs = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ]

        iterations = 0
        while stack and iterations < max_iter:
            iterations += 1
            if time.time() - t0 > time_limit:
                break

            cur, parent_info, _ = stack.pop()
            cx, cy = cur

            if cur in visited:
                continue
            visited[cur] = parent_info

            if abs(cx - gx1) <= goal_tolerance_cells and abs(cy - gy1) <= goal_tolerance_cells:
                found = True
                goal_cell_reached = cur
                break

            # 优先选择朝向目标的方向
            dx_goal = gx1 - cx
            dy_goal = gy1 - cy
            sorted_dirs = sorted(
                base_dirs,
                key=lambda d: -(d[0] * dx_goal + d[1] * dy_goal)
            )

            for dx, dy in sorted_dirs:
                nx, ny = cx + dx, cy + dy
                nkey = (nx, ny)
                if nkey in visited:
                    continue
                if not self.cell_safe(nx, ny, safe_grid):
                    continue
                if dx != 0 and dy != 0:
                    if not self.cell_safe(cx + dx, cy, safe_grid):
                        continue
                    if not self.cell_safe(cx, cy + dy, safe_grid):
                        continue
                stack.append((nkey, cur, 0))

        if not found:
            best_dist = float('inf')
            best_cell = start_cell
            for cell in visited:
                d = math.hypot(cell[0] - gx1, cell[1] - gy1)
                if d < best_dist:
                    best_dist = d
                    best_cell = cell
            if best_cell != start_cell:
                goal_cell_reached = best_cell
            else:
                return None

        if goal_cell_reached not in visited and goal_cell_reached != start_cell:
            return None

        path_cells = []
        cur = goal_cell_reached
        while cur is not None:
            path_cells.append(cur)
            cur = visited[cur]
        path_cells = path_cells[::-1]

        if len(path_cells) < 2:
            return None

        path = []
        for cell_gx, cell_gy in path_cells:
            path.append(self.cell_to_world(cell_gx, cell_gy))

        if found and (abs(path[-1][0] - goal[0]) > 0.1 or abs(path[-1][1] - goal[1]) > 0.1):
            path.append(goal)

        return path

    def plan(self, start, goal, start_angle=None):
        sx, sy = start
        gx, gy = goal

        dist_total = math.hypot(gx - sx, gy - sy)
        if dist_total > 15:
            time_limit = 3.5
        elif dist_total > 8:
            time_limit = 3.0
        else:
            time_limit = 2.5

        margin_levels = [0.55, 0.5, 0.45, 0.4]
        best_path = None
        used_margin = 0.5

        for margin in margin_levels:
            raw_path = self.dfs_search(start, goal, margin, time_limit=time_limit)
            if raw_path and len(raw_path) >= 2:
                best_path = raw_path
                used_margin = margin
                break

        if best_path is None or len(best_path) < 2:
            if self.check_line_has_margin(sx, sy, gx, gy, 0.4):
                return [(sx, sy), (gx, gy)]
            return None

        simplified = self.simplify_path(best_path, min_step=0.4)

        if math.hypot(simplified[0][0] - sx, simplified[0][1] - sy) > 0.2:
            simplified = [(sx, sy)] + simplified

        if start_angle is not None and len(simplified) >= 2:
            first_dir = math.atan2(simplified[1][1] - simplified[0][1],
                                   simplified[1][0] - simplified[0][0])
            angle_diff = abs(((first_dir - start_angle + math.pi) % (2 * math.pi)) - math.pi)
            if angle_diff > 0.6:
                lead_points = []
                for i in range(1, 4):
                    lx = sx + math.cos(start_angle) * 0.25 * i
                    ly = sy + math.sin(start_angle) * 0.25 * i
                    if self._point_safe_rough(lx, ly, used_margin):
                        lead_points.append((lx, ly))
                    else:
                        break
                if lead_points:
                    new_path = [(sx, sy)] + lead_points
                    skip_n = min(2, len(simplified) - 1)
                    for j in range(skip_n, len(simplified)):
                        new_path.append(simplified[j])
                    simplified = new_path

        if len(simplified) >= 3:
            final_path = [simplified[0]]
            for i in range(1, len(simplified) - 1):
                p_prev = simplified[i - 1]
                p_curr = simplified[i]
                p_next = simplified[i + 1]
                arc_result = self.create_arc_between_lines(p_prev, p_curr, p_next,
                                                           self.turn_radius, used_margin)
                if arc_result:
                    arc_mid_points, arc_start, arc_end = arc_result
                    final_path.append(arc_start)
                    for ap in arc_mid_points:
                        final_path.append(ap)
                    final_path.append(arc_end)
                else:
                    final_path.append(p_curr)
            final_path.append(simplified[-1])
            simplified = final_path

        if simplified and math.hypot(simplified[-1][0] - gx, simplified[-1][1] - gy) > 0.3:
            if self.check_line_has_margin(simplified[-1][0], simplified[-1][1], gx, gy, 0):
                simplified.append((gx, gy))

        return simplified
