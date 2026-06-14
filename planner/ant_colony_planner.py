"""蚁群算法 ACO 路径规划器
特点：多蚂蚁通过信息素协同搜索，群体智能
标记风格：信息素轨迹 - 小实心圆节点标记
"""
import math
import random
import time


class AntColonyPlanner:
    method_name = "蚁群算法"
    method_desc = "ACO 蚁群优化搜索"
    path_color = (160, 90, 20)       # 棕色
    path_alt_color = (220, 160, 80)   # 浅棕
    marker_style = "pheromone"        # 标记风格：信息素轨迹点
    band_color = (240, 220, 180)      # 路径带颜色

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

        self.explored_edges = []
        self.failed_nodes = []
        self.explored_nodes = []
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

    def ant_colony_search(self, start, goal, margin, time_limit=3.0, max_iter=150):
        safe_grid = self._get_safe_grid(margin)

        gx0, gy0 = self.world_to_cell(start[0], start[1])
        gx1, gy1 = self.world_to_cell(goal[0], goal[1])

        if not self.cell_safe(gx0, gy0, safe_grid):
            found = False
            for r in range(1, 20):
                for dx in range(-r, r + 1):
                    for dy in range(-r, r + 1):
                        if self.cell_safe(gx0 + dx, gy0 + dy, safe_grid):
                            gx0 += dx
                            gy0 += dy
                            found = True
                            break
                    if found:
                        break
                if found:
                    break

        if not self.cell_safe(gx1, gy1, safe_grid):
            found = False
            for r in range(1, 30):
                for dx in range(-r, r + 1):
                    for dy in range(-r, r + 1):
                        if self.cell_safe(gx1 + dx, gy1 + dy, safe_grid):
                            gx1 += dx
                            gy1 += dy
                            found = True
                            break
                    if found:
                        break
                if found:
                    break

        start_cell = (gx0, gy0)
        goal_cell = (gx1, gy1)
        goal_tolerance_cells = 2

        self.explored_edges = []
        self.explored_nodes = []
        self.failed_nodes = []
        self.failed_edges = []

        visited_all = set()
        visited_all.add(start_cell)
        edge_set = set()

        # ACO 参数
        alpha = 1.0          # 信息素权重
        beta = 2.5           # 启发式权重
        rho = 0.15           # 信息素蒸发率
        Q = 50.0             # 信息素沉积强度
        num_ants = 15        # 每轮蚂蚁数量（减少数量，避免记录过多）
        max_edges_record = 3000  # 最大记录边数
        max_nodes_record = 800   # 最大记录节点数

        # 初始化信息素矩阵
        tau0 = 1.0
        pheromone = [[tau0] * self.rows for _ in range(self.cols)]

        directions = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ]

        t0 = time.time()
        iteration = 0
        best_path_cells = None
        best_path_cost = float('inf')
        best_reached = False

        while iteration < max_iter and (time.time() - t0) < time_limit:
            iteration += 1

            all_paths_this_iter = []

            for ant_id in range(num_ants):
                if time.time() - t0 > time_limit:
                    break

                cx, cy = start_cell
                ant_visited = {(cx, cy)}
                path_cells = [(cx, cy)]
                reached_goal = False
                stuck_steps = 0
                max_steps = 300

                while len(path_cells) < max_steps:
                    # 检查是否到达目标
                    dist_to_goal = math.hypot(cx - gx1, cy - gy1)
                    if dist_to_goal <= goal_tolerance_cells:
                        reached_goal = True
                        self.explored_nodes.append(self.cell_to_world(cx, cy))
                        break

                    # 计算每个方向的概率
                    probs = []
                    valid_dirs = []

                    for d_idx, (dx, dy) in enumerate(directions):
                        nx, ny = cx + dx, cy + dy

                        if (nx, ny) in ant_visited:
                            continue
                        if not self.cell_safe(nx, ny, safe_grid):
                            continue

                        # 斜向移动额外检查
                        if dx != 0 and dy != 0:
                            if not self.cell_safe(cx + dx, cy, safe_grid):
                                continue
                            if not self.cell_safe(cx, cy + dy, safe_grid):
                                continue

                        # 启发式：距离目标越近越高
                        h = math.hypot(gx1 - nx, gy1 - ny)
                        eta = 1.0 / (h + 0.1)

                        # 信息素
                        tau = pheromone[nx][ny]

                        prob = (tau ** alpha) * (eta ** beta)
                        probs.append(prob)
                        valid_dirs.append((nx, ny, d_idx))

                    if not valid_dirs:
                        stuck_steps += 1
                        if stuck_steps > 3:
                            # 死胡同
                            if len(self.failed_nodes) < 300:
                                self.failed_nodes.append(self.cell_to_world(cx, cy))
                                if len(path_cells) >= 2 and len(self.failed_edges) < 200:
                                    p1 = self.cell_to_world(path_cells[-2][0], path_cells[-2][1])
                                    p2 = self.cell_to_world(cx, cy)
                                    self.failed_edges.append((p1, p2))
                            break
                        # 回退一步
                        if len(path_cells) > 1:
                            path_cells.pop()
                            cx, cy = path_cells[-1]
                            continue
                        else:
                            break

                    stuck_steps = 0

                    # 轮盘赌选择
                    total_prob = sum(probs)
                    if total_prob < 1e-10:
                        # 随机选择
                        chosen_idx = random.randint(0, len(valid_dirs) - 1)
                    else:
                        r = random.random() * total_prob
                        cumulative = 0.0
                        chosen_idx = len(valid_dirs) - 1
                        for pi, p in enumerate(probs):
                            cumulative += p
                            if cumulative >= r:
                                chosen_idx = pi
                                break

                    nx, ny, _ = valid_dirs[chosen_idx]

                    # 记录探索边（去重并限制数量）
                    if len(self.explored_edges) < max_edges_record:
                        edge_key = ((min(cx, nx), min(cy, ny)), (max(cx, nx), max(cy, ny)))
                        if edge_key not in edge_set:
                            edge_set.add(edge_key)
                            p1 = self.cell_to_world(cx, cy)
                            p2 = self.cell_to_world(nx, ny)
                            self.explored_edges.append((p1, p2))
                    if (cx, cy) not in visited_all and len(self.explored_nodes) < max_nodes_record:
                        self.explored_nodes.append(self.cell_to_world(cx, cy))
                        visited_all.add((cx, cy))

                    cx, cy = nx, ny
                    ant_visited.add((cx, cy))
                    path_cells.append((cx, cy))

                # 计算路径成本
                cost = len(path_cells)
                if not reached_goal:
                    # 未到达则加上到目标的距离惩罚
                    dist_to_goal = math.hypot(cx - gx1, cy - gy1)
                    cost += dist_to_goal * 2.0

                all_paths_this_iter.append((path_cells, cost, reached_goal))

                # 更新最佳路径
                if reached_goal and cost < best_path_cost:
                    best_path_cells = list(path_cells)
                    best_path_cost = cost
                    best_reached = True
                elif not best_reached:
                    # 记录最接近目标的路径
                    final_dist = math.hypot(cx - gx1, cy - gy1)
                    if final_dist < best_path_cost:
                        best_path_cells = list(path_cells)
                        best_path_cost = final_dist

            # 信息素蒸发
            for gxi in range(self.cols):
                for gyi in range(self.rows):
                    pheromone[gxi][gyi] *= (1.0 - rho)

            # 信息素沉积（只有成功路径或较好的路径沉积）
            deposited = 0
            for path_cells, cost, reached in all_paths_this_iter:
                if reached:
                    deposit = Q / max(cost, 1.0)
                    for (pcx, pcy) in path_cells:
                        pheromone[pcx][pcy] += deposit
                    deposited += 1
                elif cost < best_path_cost * 1.5 and len(path_cells) > 5:
                    deposit = (Q * 0.3) / max(cost, 1.0)
                    for (pcx, pcy) in path_cells:
                        pheromone[pcx][pcy] += deposit

            if best_reached and iteration > 20:
                # 连续多轮找到路径后提前终止（让信息素稳定）
                if iteration > 40:
                    break

        if best_path_cells is None or len(best_path_cells) < 2:
            return None

        path = []
        for gx, gy in best_path_cells:
            path.append(self.cell_to_world(gx, gy))

        if best_reached and (abs(path[-1][0] - goal[0]) > 0.1 or abs(path[-1][1] - goal[1]) > 0.1):
            path.append(goal)

        return path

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
                    dot = (v_in[0] * v_out[0] + v_in[1] * v_out[1]) / (d_in * d_out)
                    dot = max(-1.0, min(1.0, dot))
                    ang = math.acos(dot)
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

        dot = u1x * u2x + u1y * u2y
        dot = max(-1.0, min(1.0, dot))
        angle_between = math.acos(dot)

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

    def _point_safe_rough(self, px, py, margin):
        gx, gy = self.world_to_cell(px, py)
        if gx < 0 or gx >= self.cols or gy < 0 or gy >= self.rows:
            return False
        grid = self._get_safe_grid(margin)
        return grid[gx][gy]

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

    def plan(self, start, goal, start_angle=None):
        sx, sy = start
        gx, gy = goal

        dist_total = math.hypot(gx - sx, gy - sy)
        if dist_total > 15:
            time_limit = 4.0
        elif dist_total > 8:
            time_limit = 3.0
        else:
            time_limit = 2.5

        margin_levels = [0.55, 0.5, 0.45, 0.4]

        best_path = None
        used_margin = 0.5

        for margin in margin_levels:
            raw_path = self.ant_colony_search(start, goal, margin, time_limit=time_limit)
            if raw_path and len(raw_path) >= 2:
                best_path = raw_path
                used_margin = margin
                break

        if best_path is None or len(best_path) < 2:
            if self.check_line_has_margin(sx, sy, gx, gy, 0.4):
                return [(sx, sy), (gx, gy)]
            return None

        simplified = self.simplify_path(best_path, min_step=0.5)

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
