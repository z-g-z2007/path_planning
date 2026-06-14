"""RRT 随机扩展树路径规划器
特点：通过随机采样在空间中探索，记录成功扩展 + 失败探索节点
标记风格：扩展树节点（绿色）+ 失败探索节点（红色）
"""
import math
import time
import random


class RRTPlanner:
    method_name = "RRT"
    method_desc = "RRT 随机扩展树"
    path_color = (255, 60, 255)
    path_alt_color = (255, 150, 255)
    marker_style = "tree"
    band_color = (240, 200, 255)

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
        self.explored_nodes = []
        self.explored_edges = []
        self.failed_nodes = []
        self.failed_edges = []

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

    def rrt_search(self, start, goal, margin, max_iter=2500, step_size=0.8,
                   goal_bias=0.15, time_limit=3.0):
        safe_grid = self._get_safe_grid(margin)
        sx, sy = start
        gx, gy = goal

        gx0, gy0 = self.world_to_cell(sx, sy)
        gx1, gy1 = self.world_to_cell(gx, gy)

        if not self.cell_safe(gx0, gy0, safe_grid):
            for r in range(1, 20):
                for ddx in range(-r, r + 1):
                    for ddy in range(-r, r + 1):
                        if self.cell_safe(gx0 + ddx, gy0 + ddy, safe_grid):
                            sx, sy = self.cell_to_world(gx0 + ddx, gy0 + ddy)
                            gx0, gy0 = gx0 + ddx, gy0 + ddy
                            break
                    else:
                        continue
                    break
                else:
                    continue
                break

        if not self.cell_safe(gx1, gy1, safe_grid):
            for r in range(1, 30):
                for ddx in range(-r, r + 1):
                    for ddy in range(-r, r + 1):
                        if self.cell_safe(gx1 + ddx, gy1 + ddy, safe_grid):
                            gx, gy = self.cell_to_world(gx1 + ddx, gy1 + ddy)
                            gx1, gy1 = gx1 + ddx, gy1 + ddy
                            break
                    else:
                        continue
                    break
                else:
                    continue
                break

        nodes = [(sx, sy)]
        parent = {0: -1}

        best_dist = math.hypot(gx - sx, gy - sy)
        best_idx = 0
        goal_tolerance = 0.3
        t0 = time.time()

        for iteration in range(max_iter):
            if time.time() - t0 > time_limit:
                break

            if random.random() < goal_bias:
                sample = (gx, gy)
            else:
                sample = (
                    random.uniform(0.5, self.map_width - 0.5),
                    random.uniform(0.5, self.map_height - 0.5)
                )

            min_dist = float('inf')
            nearest_idx = 0
            for i, node in enumerate(nodes):
                d = math.hypot(node[0] - sample[0], node[1] - sample[1])
                if d < min_dist:
                    min_dist = d
                    nearest_idx = i

            nx, ny = nodes[nearest_idx]
            dx = sample[0] - nx
            dy = sample[1] - ny
            dist = math.hypot(dx, dy)

            if dist < 0.01:
                continue

            ux, uy = dx / dist, dy / dist
            step = min(step_size, dist)
            new_x = nx + ux * step
            new_y = ny + uy * step

            cg0, cc0 = self.world_to_cell(nx, ny)
            cg1, cc1 = self.world_to_cell(new_x, new_y)

            if not self.line_safe_fast(cg0, cc0, cg1, cc1, safe_grid):
                mid_x = nx + ux * step * 0.5
                mid_y = ny + uy * step * 0.5
                end_x = nx + ux * step
                end_y = ny + uy * step
                self.failed_edges.append(((nx, ny), (end_x, end_y)))
                self.failed_nodes.append((mid_x, mid_y))
                continue

            nodes.append((new_x, new_y))
            new_idx = len(nodes) - 1
            parent[new_idx] = nearest_idx
            self.explored_edges.append(((nx, ny), (new_x, new_y)))
            self.explored_nodes.append((new_x, new_y))

            dist_to_goal = math.hypot(new_x - gx, new_y - gy)
            if dist_to_goal < best_dist:
                best_dist = dist_to_goal
                best_idx = new_idx

            if dist_to_goal < goal_tolerance:
                break

        if best_dist > goal_tolerance * 2 and best_idx == 0:
            return None

        path_cells = []
        cur = best_idx
        while cur != -1:
            path_cells.append(nodes[cur])
            cur = parent[cur]
        path_cells = path_cells[::-1]

        if len(path_cells) < 2:
            return None

        if math.hypot(path_cells[-1][0] - gx, path_cells[-1][1] - gy) > 0.3:
            if self.check_line_has_margin(path_cells[-1][0], path_cells[-1][1], gx, gy, 0.2):
                path_cells.append((gx, gy))

        return path_cells

    def plan(self, start, goal, start_angle=None):
        self.explored_nodes = []
        self.explored_edges = []
        self.failed_nodes = []
        self.failed_edges = []

        sx, sy = start
        gx, gy = goal

        dist_total = math.hypot(gx - sx, gy - sy)
        if dist_total > 15:
            time_limit = 3.5
            max_iter = 4500
        elif dist_total > 8:
            time_limit = 3.0
            max_iter = 3500
        else:
            time_limit = 2.5
            max_iter = 2500

        margin_levels = [0.55, 0.5, 0.45, 0.4]
        best_path = None
        used_margin = 0.5

        for margin in margin_levels:
            raw_path = self.rrt_search(start, goal, margin,
                                       max_iter=max_iter,
                                       time_limit=time_limit)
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
