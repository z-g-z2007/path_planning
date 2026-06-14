import pygame
import math
from maps import Obstacle, MAPS
from planner import AStarPlanner, RRTPlanner, DFSPlanner, AntColonyPlanner

MAP_WIDTH = 30
MAP_HEIGHT = 17
SCALE = 50

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (128, 128, 128)
YELLOW = (255, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)
LIGHT_GREEN = (200, 255, 200)

class SimpleCar:
    def __init__(self, start_pos, l=0.3, max_phi=math.pi/5):
        self.l = l  # 轴距
        self.max_phi = max_phi
        
        self.carl = 1.6 * self.l  # 车长
        self.carw = 0.8 * self.l  # 车宽
        self.whll = 0.4 * self.l  # 车轮长
        self.whlw = 0.2 * self.l  # 车轮宽
        
        self.pos = start_pos.copy()  # [x, y, theta]
        self.phi = 0  # 当前转向角
        self.start_pos = start_pos.copy()
    
    def get_bounding_box(self):
        """获取车辆的轴对齐边界框"""
        x, y, theta = self.pos
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        
        # 车身四角
        corners = [
            [x + 1.3*self.l * cos_t - 0.4*self.l * sin_t, y + 1.3*self.l * sin_t + 0.4*self.l * cos_t],
            [x + 1.3*self.l * cos_t + 0.4*self.l * sin_t, y + 1.3*self.l * sin_t - 0.4*self.l * cos_t],
            [x - 0.3*self.l * cos_t + 0.4*self.l * sin_t, y - 0.3*self.l * sin_t - 0.4*self.l * cos_t],
            [x - 0.3*self.l * cos_t - 0.4*self.l * sin_t, y - 0.3*self.l * sin_t + 0.4*self.l * cos_t]
        ]
        
        min_x = min(c[0] for c in corners)
        max_x = max(c[0] for c in corners)
        min_y = min(c[1] for c in corners)
        max_y = max(c[1] for c in corners)
        
        return min_x, min_y, max_x, max_y
    
    def check_collision(self, obstacles):
        """检查车辆是否与障碍物碰撞（使用车身关键点采样检测，比 AABB 更精确）"""
        x, y, theta = self.pos
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        l = self.l

        # 计算车身 4 个角的实际位置（考虑车辆方向）
        corners = [
            (x + 1.3*l * cos_t - 0.4*l * sin_t, y + 1.3*l * sin_t + 0.4*l * cos_t),
            (x + 1.3*l * cos_t + 0.4*l * sin_t, y + 1.3*l * sin_t - 0.4*l * cos_t),
            (x - 0.3*l * cos_t + 0.4*l * sin_t, y - 0.3*l * sin_t - 0.4*l * cos_t),
            (x - 0.3*l * cos_t - 0.4*l * sin_t, y - 0.3*l * sin_t + 0.4*l * cos_t),
        ]
        # 额外采样点：车身中心、车头中心、车尾中心、左右边中心
        extra_points = [
            (x, y),
            (x + 1.3*l*cos_t, y + 1.3*l*sin_t),
            (x - 0.3*l*cos_t, y - 0.3*l*sin_t),
            (x - 0.4*l*sin_t, y + 0.4*l*cos_t),
            (x + 0.4*l*sin_t, y - 0.4*l*cos_t),
        ]

        check_points = corners + extra_points

        for obs in obstacles:
            for px, py in check_points:
                if obs.x < px < obs.x + obs.w and obs.y < py < obs.y + obs.h:
                    return True
        return False
    
    def step(self, m=1, dt=0.05, obstacles=None):
        """车辆动力学更新（带碰撞检测）"""
        x, y, theta = self.pos
        dx = math.cos(theta)
        dy = math.sin(theta)
        dtheta = math.tan(self.phi) / self.l
        
        # 保存旧位置
        old_pos = self.pos.copy()
        
        # 更新位置
        x += m * dt * dx
        y += m * dt * dy
        theta += m * dt * dtheta
        
        x = max(0.5, min(MAP_WIDTH - 0.5, x))
        y = max(0.5, min(MAP_HEIGHT - 0.5, y))
        
        self.pos = [x, y, theta]
        
        # 碰撞检测
        if obstacles and self.check_collision(obstacles):
            # 如果碰撞，恢复旧位置
            self.pos = old_pos
            return False
        
        return True

def check_point_collision(px, py, obstacles):
    """检查点是否与障碍物碰撞"""
    for obs in obstacles:
        if obs.x < px < obs.x + obs.w and obs.y < py < obs.y + obs.h:
            return True
    return False

def check_point_with_margin(px, py, obstacles, margin=0.45):
    """检查点周围车辆尺寸范围内是否有障碍物（车长0.48，需0.45+安全边距）"""
    for dx in [-0.45, -0.3, -0.15, 0, 0.15, 0.3, 0.45]:
        for dy in [-0.45, -0.3, -0.15, 0, 0.15, 0.3, 0.45]:
            if check_point_collision(px + dx, py + dy, obstacles):
                return True
    return False

def draw_car(screen, car, obstacles=None):
    """绘制小车（美化版：包含车身、车顶、车窗、车灯、车轮等细节）"""
    x, y, theta = car.pos
    phi = car.phi
    l = car.l

    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    # 前轮位置（轴距位置，车身外侧）
    front_wheel_offset = 0.3 * l
    fw1_x = x + l * cos_t - front_wheel_offset * sin_t
    fw1_y = y + l * sin_t + front_wheel_offset * cos_t
    fw2_x = x + l * cos_t + front_wheel_offset * sin_t
    fw2_y = y + l * sin_t - front_wheel_offset * cos_t

    # 绘制转向预测路径（实时显示两个前轮的轨迹，遇到障碍物截止）
    path_color = (0, 0, 255)

    if abs(phi) > 0.01:
        r = l / abs(math.tan(phi))

        if phi > 0:
            center_x = x - r * sin_t
            center_y = y + r * cos_t

            r_left = math.sqrt((fw2_x - center_x) ** 2 + (fw2_y - center_y) ** 2)
            r_right = math.sqrt((fw1_x - center_x) ** 2 + (fw1_y - center_y) ** 2)

            angle_left = math.atan2(fw2_y - center_y, fw2_x - center_x)
            angle_right = math.atan2(fw1_y - center_y, fw1_x - center_x)

            steps = 40
            left_points = [(fw2_x * SCALE, (MAP_HEIGHT - fw2_y) * SCALE)]
            right_points = [(fw1_x * SCALE, (MAP_HEIGHT - fw1_y) * SCALE)]
            left_collision = False
            right_collision = False

            for i in range(1, steps + 1):
                if not left_collision:
                    angle = angle_left + math.pi / 2 * i / steps
                    px = center_x + r_left * math.cos(angle)
                    py = center_y + r_left * math.sin(angle)
                    if obstacles and check_point_collision(px, py, obstacles):
                        left_collision = True
                    else:
                        left_points.append((px * SCALE, (MAP_HEIGHT - py) * SCALE))

                if not right_collision:
                    angle = angle_right + math.pi / 2 * i / steps
                    px = center_x + r_right * math.cos(angle)
                    py = center_y + r_right * math.sin(angle)
                    if obstacles and check_point_collision(px, py, obstacles):
                        right_collision = True
                    else:
                        right_points.append((px * SCALE, (MAP_HEIGHT - py) * SCALE))

                if left_collision and right_collision:
                    break
        else:
            center_x = x + r * sin_t
            center_y = y - r * cos_t

            r_left = math.sqrt((fw2_x - center_x) ** 2 + (fw2_y - center_y) ** 2)
            r_right = math.sqrt((fw1_x - center_x) ** 2 + (fw1_y - center_y) ** 2)

            angle_left = math.atan2(fw2_y - center_y, fw2_x - center_x)
            angle_right = math.atan2(fw1_y - center_y, fw1_x - center_x)

            steps = 40
            left_points = [(fw2_x * SCALE, (MAP_HEIGHT - fw2_y) * SCALE)]
            right_points = [(fw1_x * SCALE, (MAP_HEIGHT - fw1_y) * SCALE)]
            left_collision = False
            right_collision = False

            for i in range(1, steps + 1):
                if not left_collision:
                    angle = angle_left - math.pi / 2 * i / steps
                    px = center_x + r_left * math.cos(angle)
                    py = center_y + r_left * math.sin(angle)
                    if obstacles and check_point_collision(px, py, obstacles):
                        left_collision = True
                    else:
                        left_points.append((px * SCALE, (MAP_HEIGHT - py) * SCALE))

                if not right_collision:
                    angle = angle_right - math.pi / 2 * i / steps
                    px = center_x + r_right * math.cos(angle)
                    py = center_y + r_right * math.sin(angle)
                    if obstacles and check_point_collision(px, py, obstacles):
                        right_collision = True
                    else:
                        right_points.append((px * SCALE, (MAP_HEIGHT - py) * SCALE))

                if left_collision and right_collision:
                    break

        if len(left_points) >= 2:
            pygame.draw.lines(screen, path_color, False, left_points, 2)
        if len(right_points) >= 2:
            pygame.draw.lines(screen, path_color, False, right_points, 2)
    else:
        line_length = 5.0
        step_length = 0.1

        left_points = [(fw2_x * SCALE, (MAP_HEIGHT - fw2_y) * SCALE)]
        for i in range(1, int(line_length / step_length) + 1):
            px = fw2_x + step_length * i * cos_t
            py = fw2_y + step_length * i * sin_t
            if obstacles and check_point_collision(px, py, obstacles):
                break
            left_points.append((px * SCALE, (MAP_HEIGHT - py) * SCALE))

        right_points = [(fw1_x * SCALE, (MAP_HEIGHT - fw1_y) * SCALE)]
        for i in range(1, int(line_length / step_length) + 1):
            px = fw1_x + step_length * i * cos_t
            py = fw1_y + step_length * i * sin_t
            if obstacles and check_point_collision(px, py, obstacles):
                break
            right_points.append((px * SCALE, (MAP_HEIGHT - py) * SCALE))

        if len(left_points) >= 2:
            pygame.draw.lines(screen, path_color, False, left_points, 2)
        if len(right_points) >= 2:
            pygame.draw.lines(screen, path_color, False, right_points, 2)

    # ============ 美化后的车身绘制 ============
    # 辅助函数：将世界坐标（相对车中心）旋转并转换为屏幕坐标
    def rotate_to_screen(px_local, py_local):
        """px_local, py_local 是相对于车中心 (x, y) 的未旋转坐标"""
        rx = x + px_local * cos_t - py_local * sin_t
        ry = y + px_local * sin_t + py_local * cos_t
        return (rx * SCALE, (MAP_HEIGHT - ry) * SCALE)

    def poly_to_screen(points_local):
        """points_local 是 [[px_local, py_local], ...] 列表"""
        return [rotate_to_screen(p[0], p[1]) for p in points_local]

    # 颜色定义（跑车风格）
    CAR_BODY = (200, 30, 40)         # 亮红色车身（法拉利红）
    CAR_BODY_SHADOW = (130, 15, 25)  # 车身阴影色
    CAR_ROOF = (35, 35, 45)          # 深色车顶
    WINDOW = (100, 170, 210)         # 车窗玻璃（深色）
    WINDOW_TINT = (60, 90, 120)      # 车窗深色膜
    HEADLIGHT_CLEAR = (240, 245, 255)# 前大灯（水晶白）
    HEADLIGHT_AMBER = (255, 200, 80) # 转向灯
    TAILLIGHT = (210, 25, 35)        # 红色尾灯
    TAILLIGHT_DARK = (100, 10, 20)
    BLACK_DETAIL = (20, 20, 25)      # 黑色细节（进气口、格栅等）
    SILVER = (180, 180, 190)         # 银色装饰
    EXHAUST = (100, 100, 110)        # 排气管

    # ========== 1. 车身主体（跑车楔形轮廓） ==========
    # 车头尖锐，轮拱处最宽，车尾快速收窄（溜背风格）
    body_shape = [
        # 右半侧（从车头到车尾）
        [+1.42 * l,  0.00 * l],   # 车头最前端尖端
        [+1.30 * l, +0.12 * l],   # 右侧鼻锥收窄点
        [+1.15 * l, +0.22 * l],   # 右前大灯内侧
        [+1.00 * l, +0.36 * l],   # 右前轮拱最宽处
        [+0.60 * l, +0.40 * l],   # 右侧车身中部
        [+0.00 * l, +0.38 * l],   # 右后轮拱
        [-0.15 * l, +0.30 * l],   # 右后侧收窄
        [-0.28 * l, +0.18 * l],   # 右后角
        [-0.32 * l,  0.00 * l],   # 车尾最右端（中心）
        # 左半侧（从车尾到车头）
        [-0.28 * l, -0.18 * l],   # 左后角
        [-0.15 * l, -0.30 * l],   # 左后侧收窄
        [+0.00 * l, -0.38 * l],   # 左后轮拱
        [+0.60 * l, -0.40 * l],   # 左侧车身中部
        [+1.00 * l, -0.36 * l],   # 左前轮拱最宽处
        [+1.15 * l, -0.22 * l],   # 左前大灯内侧
        [+1.30 * l, -0.12 * l],   # 左侧鼻锥收窄点
    ]
    rotated_body = poly_to_screen(body_shape)

    # ========== 2. 前引擎盖中央隆起（Power Bulge）==========
    hood_bulge = [
        [+1.30 * l, +0.08 * l],
        [+1.05 * l, +0.15 * l],
        [+0.75 * l, +0.18 * l],
        [+0.75 * l, -0.18 * l],
        [+1.05 * l, -0.15 * l],
        [+1.30 * l, -0.08 * l],
    ]
    rotated_hood = poly_to_screen(hood_bulge)

    # ========== 3. 车顶（溜背 coupe 风格，从前到后向下倾斜）==========
    roof_shape = [
        [+0.72 * l, +0.25 * l],   # 右前A柱底
        [+0.62 * l, +0.28 * l],   # 右前车顶起点
        [+0.25 * l, +0.28 * l],   # 右B柱位置
        [-0.05 * l, +0.22 * l],   # 右后C柱（溜背起点）
        [-0.18 * l, +0.12 * l],   # 右后车顶末端
        [-0.18 * l, -0.12 * l],   # 左后车顶末端
        [-0.05 * l, -0.22 * l],   # 左后C柱
        [+0.25 * l, -0.28 * l],   # 左B柱
        [+0.62 * l, -0.28 * l],   # 左前车顶起点
        [+0.72 * l, -0.25 * l],   # 左前A柱底
    ]
    rotated_roof = poly_to_screen(roof_shape)

    # ========== 4. 前挡风玻璃（大倾斜角）==========
    front_windshield = [
        [+0.68 * l, +0.22 * l],
        [+0.68 * l, -0.22 * l],
        [+0.45 * l, -0.25 * l],
        [+0.45 * l, +0.25 * l],
    ]
    rotated_fw = poly_to_screen(front_windshield)

    # 后挡风玻璃（溜背大玻璃）
    rear_windshield = [
        [+0.20 * l, +0.25 * l],
        [+0.20 * l, -0.25 * l],
        [-0.10 * l, -0.16 * l],
        [-0.10 * l, +0.16 * l],
    ]
    rotated_rw = poly_to_screen(rear_windshield)

    # ========== 5. 侧窗（左右侧车窗，跑车小三角窗造型）==========
    right_window = [
        [+0.58 * l, +0.24 * l],
        [+0.30 * l, +0.24 * l],
        [+0.12 * l, +0.22 * l],
        [+0.12 * l, +0.20 * l],
        [+0.55 * l, +0.20 * l],
    ]
    rotated_rwin = poly_to_screen(right_window)

    left_window = [
        [+0.58 * l, -0.24 * l],
        [+0.30 * l, -0.24 * l],
        [+0.12 * l, -0.22 * l],
        [+0.12 * l, -0.20 * l],
        [+0.55 * l, -0.20 * l],
    ]
    rotated_lwin = poly_to_screen(left_window)

    # ========== 6. 前大灯（细长锐利的柳叶形大灯）==========
    right_headlight = [
        [+1.32 * l, +0.12 * l],
        [+1.20 * l, +0.22 * l],
        [+1.02 * l, +0.30 * l],
        [+0.95 * l, +0.25 * l],
        [+1.12 * l, +0.14 * l],
        [+1.28 * l, +0.08 * l],
    ]
    rotated_rhl = poly_to_screen(right_headlight)

    left_headlight = [
        [+1.32 * l, -0.12 * l],
        [+1.20 * l, -0.22 * l],
        [+1.02 * l, -0.30 * l],
        [+0.95 * l, -0.25 * l],
        [+1.12 * l, -0.14 * l],
        [+1.28 * l, -0.08 * l],
    ]
    rotated_lhl = poly_to_screen(left_headlight)

    # ========== 7. 中央进气格栅（车头下方黑色横条）==========
    front_grille = [
        [+1.32 * l, +0.06 * l],
        [+1.10 * l, +0.10 * l],
        [+1.10 * l, -0.10 * l],
        [+1.32 * l, -0.06 * l],
    ]
    rotated_grille = poly_to_screen(front_grille)

    # ========== 8. 前唇/前铲（前保险杠下部突出）==========
    front_splitter = [
        [+1.36 * l, +0.18 * l],
        [+1.28 * l, +0.30 * l],
        [+0.95 * l, +0.36 * l],
        [+0.92 * l, +0.32 * l],
        [+1.20 * l, +0.24 * l],
        [+1.34 * l, +0.04 * l],
        # 左半
        [+1.34 * l, -0.04 * l],
        [+1.20 * l, -0.24 * l],
        [+0.92 * l, -0.32 * l],
        [+0.95 * l, -0.36 * l],
        [+1.28 * l, -0.30 * l],
        [+1.36 * l, -0.18 * l],
    ]
    rotated_splitter = poly_to_screen(front_splitter)

    # ========== 9. 尾灯（横向细长的红色灯带）==========
    right_taillight = [
        [-0.12 * l, +0.28 * l],
        [-0.22 * l, +0.24 * l],
        [-0.30 * l, +0.14 * l],
        [-0.30 * l, +0.06 * l],
        [-0.22 * l, +0.14 * l],
        [-0.12 * l, +0.22 * l],
    ]
    rotated_rtl = poly_to_screen(right_taillight)

    left_taillight = [
        [-0.12 * l, -0.28 * l],
        [-0.22 * l, -0.24 * l],
        [-0.30 * l, -0.14 * l],
        [-0.30 * l, -0.06 * l],
        [-0.22 * l, -0.14 * l],
        [-0.12 * l, -0.22 * l],
    ]
    rotated_ltl = poly_to_screen(left_taillight)

    # ========== 10. 后扩散器/车尾下方黑色区域 ==========
    rear_diffuser = [
        [-0.20 * l, +0.26 * l],
        [-0.30 * l, +0.18 * l],
        [-0.32 * l,  0.00 * l],
        [-0.30 * l, -0.18 * l],
        [-0.20 * l, -0.26 * l],
        [-0.25 * l, -0.14 * l],
        [-0.28 * l,  0.00 * l],
        [-0.25 * l, +0.14 * l],
    ]
    rotated_diffuser = poly_to_screen(rear_diffuser)

    # ========== 11. 侧裙（车身底部黑色装饰条）==========
    right_side_skirt = [
        [+0.90 * l, +0.37 * l],
        [+0.10 * l, +0.39 * l],
        [+0.10 * l, +0.34 * l],
        [+0.90 * l, +0.32 * l],
    ]
    rotated_rskirt = poly_to_screen(right_side_skirt)

    left_side_skirt = [
        [+0.90 * l, -0.37 * l],
        [+0.10 * l, -0.39 * l],
        [+0.10 * l, -0.34 * l],
        [+0.90 * l, -0.32 * l],
    ]
    rotated_lskirt = poly_to_screen(left_side_skirt)

    # ========== 12. 侧进气口（前轮后方黑色散热口）==========
    right_side_intake = [
        [+0.85 * l, +0.33 * l],
        [+0.55 * l, +0.35 * l],
        [+0.55 * l, +0.28 * l],
        [+0.85 * l, +0.27 * l],
    ]
    rotated_rintake = poly_to_screen(right_side_intake)

    left_side_intake = [
        [+0.85 * l, -0.33 * l],
        [+0.55 * l, -0.35 * l],
        [+0.55 * l, -0.28 * l],
        [+0.85 * l, -0.27 * l],
    ]
    rotated_lintake = poly_to_screen(left_side_intake)

    # ========== 开始绘制（按 Z 序从下到上） ==========

    # --- 底层：前铲和侧裙 ---
    pygame.draw.polygon(screen, BLACK_DETAIL, rotated_splitter)
    pygame.draw.polygon(screen, (0, 0, 0), rotated_splitter, 1)
    pygame.draw.polygon(screen, BLACK_DETAIL, rotated_rskirt)
    pygame.draw.polygon(screen, (0, 0, 0), rotated_rskirt, 1)
    pygame.draw.polygon(screen, BLACK_DETAIL, rotated_lskirt)
    pygame.draw.polygon(screen, (0, 0, 0), rotated_lskirt, 1)

    # --- 第一层：车身主体 ---
    pygame.draw.polygon(screen, CAR_BODY, rotated_body)
    pygame.draw.polygon(screen, (60, 10, 15), rotated_body, 1)

    # --- 第二层：引擎盖中央隆起 ---
    pygame.draw.polygon(screen, (220, 60, 70), rotated_hood)
    pygame.draw.polygon(screen, (80, 15, 20), rotated_hood, 1)

    # --- 第三层：进气口细节 ---
    pygame.draw.polygon(screen, BLACK_DETAIL, rotated_rintake)
    pygame.draw.polygon(screen, SILVER, rotated_rintake, 1)
    pygame.draw.polygon(screen, BLACK_DETAIL, rotated_lintake)
    pygame.draw.polygon(screen, SILVER, rotated_lintake, 1)

    # --- 第四层：中央进气格栅 ---
    pygame.draw.polygon(screen, BLACK_DETAIL, rotated_grille)
    pygame.draw.polygon(screen, SILVER, rotated_grille, 1)

    # --- 第五层：车顶 ---
    pygame.draw.polygon(screen, CAR_ROOF, rotated_roof)
    pygame.draw.polygon(screen, (10, 10, 15), rotated_roof, 1)

    # --- 第六层：前后挡风玻璃 ---
    pygame.draw.polygon(screen, WINDOW, rotated_fw)
    pygame.draw.polygon(screen, (10, 30, 50), rotated_fw, 1)
    pygame.draw.polygon(screen, WINDOW_TINT, rotated_rw)
    pygame.draw.polygon(screen, (10, 30, 50), rotated_rw, 1)

    # --- 第七层：侧窗 ---
    pygame.draw.polygon(screen, WINDOW, rotated_rwin)
    pygame.draw.polygon(screen, (10, 30, 50), rotated_rwin, 1)
    pygame.draw.polygon(screen, WINDOW, rotated_lwin)
    pygame.draw.polygon(screen, (10, 30, 50), rotated_lwin, 1)

    # --- 第八层：后扩散器 ---
    pygame.draw.polygon(screen, BLACK_DETAIL, rotated_diffuser)
    pygame.draw.polygon(screen, (0, 0, 0), rotated_diffuser, 1)

    # --- 第九层：前大灯（水晶质感）---
    pygame.draw.polygon(screen, HEADLIGHT_CLEAR, rotated_rhl)
    pygame.draw.polygon(screen, (120, 140, 170), rotated_rhl, 1)
    pygame.draw.polygon(screen, HEADLIGHT_CLEAR, rotated_lhl)
    pygame.draw.polygon(screen, (120, 140, 170), rotated_lhl, 1)

    # --- 第十层：尾灯 ---
    pygame.draw.polygon(screen, TAILLIGHT, rotated_rtl)
    pygame.draw.polygon(screen, TAILLIGHT_DARK, rotated_rtl, 1)
    pygame.draw.polygon(screen, TAILLIGHT, rotated_ltl)
    pygame.draw.polygon(screen, TAILLIGHT_DARK, rotated_ltl, 1)

    # ========== 绘制车轮 ==========
    whll = car.whll
    whlw = car.whlw

    def draw_wheel(wheel_x, wheel_y, wheel_angle):
        """绘制单个车轮（黑色轮胎 + 银色轮毂）"""
        hw = whll / 2
        hh = whlw / 2

        corners = [
            [wheel_x - hw, wheel_y - hh],
            [wheel_x + hw, wheel_y - hh],
            [wheel_x + hw, wheel_y + hh],
            [wheel_x - hw, wheel_y + hh],
        ]

        cos_w = math.cos(wheel_angle)
        sin_w = math.sin(wheel_angle)

        rotated = []
        for px, py in corners:
            rx = wheel_x + (px - wheel_x) * cos_w - (py - wheel_y) * sin_w
            ry = wheel_y + (px - wheel_x) * sin_w + (py - wheel_y) * cos_w
            rotated.append((rx * SCALE, (MAP_HEIGHT - ry) * SCALE))

        # 黑色轮胎
        pygame.draw.polygon(screen, (10, 10, 15), rotated)
        # 银色轮毂边框
        pygame.draw.polygon(screen, SILVER, rotated, 1)

        # 轮毂中心
        hub_x = wheel_x * SCALE
        hub_y = (MAP_HEIGHT - wheel_y) * SCALE
        pygame.draw.circle(screen, (180, 180, 190), (int(hub_x), int(hub_y)), 2)

    # 后轮位置
    rw1_x = x - 0.1 * l * cos_t - 0.3 * l * sin_t
    rw1_y = y - 0.2 * l * sin_t + 0.3 * l * cos_t
    rw2_x = x - 0.1 * l * cos_t + 0.3 * l * sin_t
    rw2_y = y - 0.2 * l * sin_t - 0.3 * l * cos_t

    draw_wheel(fw1_x, fw1_y, theta + phi)
    draw_wheel(fw2_x, fw2_y, theta + phi)
    draw_wheel(rw1_x, rw1_y, theta)
    draw_wheel(rw2_x, rw2_y, theta)

def draw_text(screen, text, x, y, color=BLACK, size=20):
    """绘制文字 - 使用系统字体以支持中文"""
    try:
        font = pygame.font.SysFont(["microsoftyahei", "simhei", "simsun", "arial"], size)
    except:
        font = pygame.font.SysFont(None, size)
    text_surface = font.render(text, True, color)
    screen.blit(text_surface, (x, y))

def main():
    pygame.init()
    
    screen_width = int(MAP_WIDTH * SCALE)
    screen_height = int(MAP_HEIGHT * SCALE)
    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption("Pygame 小车控制 - 路径规划")
    
    # 初始地图选择
    current_map = 1
    obstacles, start_pos = MAPS[current_map][1]()
    
    car = SimpleCar(start_pos + [0])
    
    # 路径规划相关变量
    planner_a_star = AStarPlanner(obstacles, MAP_WIDTH, MAP_HEIGHT)
    planner_rrt = RRTPlanner(obstacles, MAP_WIDTH, MAP_HEIGHT)
    planner_ant = AntColonyPlanner(obstacles, MAP_WIDTH, MAP_HEIGHT)
    planner_dfs = DFSPlanner(obstacles, MAP_WIDTH, MAP_HEIGHT)
    planner = planner_a_star
    selecting_target = False
    selecting_method = False
    target_point = None
    path = None
    current_path_idx = 0
    auto_driving = False
    current_method = "A*"
    
    # 手动控制参数（较慢，便于精确操控）
    speed = 0
    steering_angle = 0
    max_speed = 0.4              # 手动最大速度（单位/秒）
    acceleration = 0.06         # 每帧加速度
    braking = 0.10              # 每帧刹车减速
    deceleration = 0.04         # 每帧自然减速
    steering_speed = 0.15       # 每帧转向角速度
    steering_return = 0.10      # 每帧自动回正速度
    auto_max_speed = 0.3        # 自动导航速度
    
    clock = pygame.time.Clock()
    running = True
    
    while running:
        screen.fill(WHITE)
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                # 按键切换地图
                if event.key in [pygame.K_1, pygame.K_KP1, pygame.K_2, pygame.K_KP2,
                                pygame.K_3, pygame.K_KP3, pygame.K_4, pygame.K_KP4,
                                pygame.K_5, pygame.K_KP5]:
                    map_num = None
                    if event.key in [pygame.K_1, pygame.K_KP1]:
                        map_num = 1
                    elif event.key in [pygame.K_2, pygame.K_KP2]:
                        map_num = 2
                    elif event.key in [pygame.K_3, pygame.K_KP3]:
                        map_num = 3
                    elif event.key in [pygame.K_4, pygame.K_KP4]:
                        map_num = 4
                    elif event.key in [pygame.K_5, pygame.K_KP5]:
                        map_num = 5
                    if map_num and map_num in MAPS:
                        current_map = map_num
                        obstacles, start_pos = MAPS[current_map][1]()
                        car = SimpleCar(start_pos + [0])
                        planner_a_star = AStarPlanner(obstacles, MAP_WIDTH, MAP_HEIGHT)
                        planner_rrt = RRTPlanner(obstacles, MAP_WIDTH, MAP_HEIGHT)
                        planner_ant = AntColonyPlanner(obstacles, MAP_WIDTH, MAP_HEIGHT)
                        planner_dfs = DFSPlanner(obstacles, MAP_WIDTH, MAP_HEIGHT)
                        planner = planner_a_star
                        selecting_target = False
                        selecting_method = False
                        target_point = None
                        path = None
                        auto_driving = False
                        speed = 0
                        steering_angle = 0
                        current_method = "A*"
                        print(f"切换到地图: {MAPS[current_map][0]}")
                # Q键选择终点
                elif event.key == pygame.K_q:
                    selecting_target = True
                    auto_driving = False
                    path = None
                    current_path_idx = 0
                    target_point = None
                    print("Q键已按下，点击地图选择终点")
                # P键开始路径规划
                elif event.key == pygame.K_p:
                    if selecting_method:
                        selecting_method = False
                        print("已取消路径规划选择")
                    elif target_point:
                        selecting_method = True
                        auto_driving = False
                        print("请选择路径规划方法：按 A 选 A*，R 选 RRT，B 选 蚁群算法，D 选 DFS")
                    else:
                        print("请先按Q键选择终点！")
                # 在方法选择弹窗中选择 A*
                elif selecting_method and event.key == pygame.K_a:
                    planner = planner_a_star
                    current_method = "A*"
                    selecting_method = False
                    car_x, car_y, theta = car.pos
                    current_path_idx = 0
                    auto_driving = False
                    speed = 0
                    steering_angle = 0
                    print(f"使用 A* 算法进行路径规划...")
                    new_path = planner.plan((car_x, car_y), target_point, start_angle=theta)
                    if new_path and len(new_path) > 1:
                        new_path[0] = (car_x, car_y)
                        path = new_path
                        current_path_idx = 0
                        auto_driving = True
                        print(f"A* 规划完成。路径长度: {len(path)} 点")
                    else:
                        print("A* 无法规划路径！请尝试其他终点位置或其他算法")
                        path = None
                # 在方法选择弹窗中选择 RRT
                elif selecting_method and event.key == pygame.K_r:
                    planner = planner_rrt
                    current_method = "RRT"
                    selecting_method = False
                    car_x, car_y, theta = car.pos
                    current_path_idx = 0
                    auto_driving = False
                    speed = 0
                    steering_angle = 0
                    print(f"使用 RRT 算法进行路径规划...")
                    new_path = planner.plan((car_x, car_y), target_point, start_angle=theta)
                    if new_path and len(new_path) > 1:
                        new_path[0] = (car_x, car_y)
                        path = new_path
                        current_path_idx = 0
                        auto_driving = True
                        print(f"RRT 规划完成。路径长度: {len(path)} 点")
                    else:
                        print("RRT 无法规划路径！请尝试其他终点位置或其他算法")
                        path = None
                # 在方法选择弹窗中选择 蚁群算法
                elif selecting_method and event.key == pygame.K_b:
                    planner = planner_ant
                    current_method = "蚁群算法"
                    selecting_method = False
                    car_x, car_y, theta = car.pos
                    current_path_idx = 0
                    auto_driving = False
                    speed = 0
                    steering_angle = 0
                    print(f"使用 蚁群算法 进行路径规划...")
                    new_path = planner.plan((car_x, car_y), target_point, start_angle=theta)
                    if new_path and len(new_path) > 1:
                        new_path[0] = (car_x, car_y)
                        path = new_path
                        current_path_idx = 0
                        auto_driving = True
                        print(f"蚁群算法 规划完成。路径长度: {len(path)} 点")
                    else:
                        print("蚁群算法 无法规划路径！请尝试其他终点位置或其他算法")
                        path = None
                # 在方法选择弹窗中选择 DFS
                elif selecting_method and event.key == pygame.K_d:
                    planner = planner_dfs
                    current_method = "DFS"
                    selecting_method = False
                    car_x, car_y, theta = car.pos
                    current_path_idx = 0
                    auto_driving = False
                    speed = 0
                    steering_angle = 0
                    print(f"使用 DFS 算法进行路径规划...")
                    new_path = planner.plan((car_x, car_y), target_point, start_angle=theta)
                    if new_path and len(new_path) > 1:
                        new_path[0] = (car_x, car_y)
                        path = new_path
                        current_path_idx = 0
                        auto_driving = True
                        print(f"DFS 规划完成。路径长度: {len(path)} 点")
                    else:
                        print("DFS 无法规划路径！请尝试其他终点位置或其他算法")
                        path = None
                # ESC 取消方法选择
                elif selecting_method and event.key == pygame.K_ESCAPE:
                    selecting_method = False
                    print("已取消路径规划")
                # R键重置
                elif event.key == pygame.K_r:
                    car.pos = start_pos + [0]
                    selecting_target = False
                    selecting_method = False
                    target_point = None
                    path = None
                    auto_driving = False
                    speed = 0
                    steering_angle = 0
                    print("R键已按下，重置位置")
                # 方向键中断自动导航
                elif event.key in [pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT]:
                    if auto_driving:
                        auto_driving = False
                        print("已切换为手动控制")
            
            # 鼠标点击选择终点
            if event.type == pygame.MOUSEBUTTONDOWN and selecting_target:
                mouse_x, mouse_y = pygame.mouse.get_pos()
                world_x = mouse_x / SCALE
                world_y = MAP_HEIGHT - mouse_y / SCALE
                
                if 1 <= world_x <= MAP_WIDTH - 1 and 1 <= world_y <= MAP_HEIGHT - 1:
                    if not check_point_with_margin(world_x, world_y, obstacles):
                        target_point = (world_x, world_y)
                        selecting_target = False
                        print(f"已选择终点: ({world_x:.2f}, {world_y:.2f})。按P键开始规划")
                    else:
                        print("该位置太靠近障碍物，请选择其他位置")
        
        # === 键盘手动控制 ===
        keys = pygame.key.get_pressed()
        manual_override = False

        # 油门/刹车
        if keys[pygame.K_UP]:
            # 前进加速
            if speed < 0:
                # 反向行驶时，按上键相当于刹车
                speed += braking
            else:
                speed += acceleration
            if speed > max_speed:
                speed = max_speed
            manual_override = True
        elif keys[pygame.K_DOWN]:
            # 后退加速
            if speed > 0:
                speed -= braking
            else:
                speed -= acceleration
            if speed < -max_speed * 0.7:
                speed = -max_speed * 0.7
            manual_override = True
        else:
            # 自然减速（不按油门时逐渐停下）
            if speed > 0:
                speed -= deceleration
                if speed < 0:
                    speed = 0
            elif speed < 0:
                speed += deceleration
                if speed > 0:
                    speed = 0

        # 方向盘
        if keys[pygame.K_LEFT]:
            steering_angle += steering_speed
            if steering_angle > car.max_phi:
                steering_angle = car.max_phi
            manual_override = True
        elif keys[pygame.K_RIGHT]:
            steering_angle -= steering_speed
            if steering_angle < -car.max_phi:
                steering_angle = -car.max_phi
            manual_override = True
        else:
            # 自动回正方向盘（更有力）
            if steering_angle > 0:
                steering_angle -= steering_return
                if steering_angle < 0:
                    steering_angle = 0
            elif steering_angle < 0:
                steering_angle += steering_return
                if steering_angle > 0:
                    steering_angle = 0
        
        if manual_override:
            auto_driving = False
        elif auto_driving and path and len(path) > 1:
            car_x, car_y, theta = car.pos
            cos_t = math.cos(theta)
            sin_t = math.sin(theta)

            # === 1. 找到路径上距离车最近的点（整个路径搜索）===
            nearest_idx = 0
            nearest_dist = float('inf')
            for i in range(len(path)):
                d = math.hypot(path[i][0] - car_x, path[i][1] - car_y)
                if d < nearest_dist:
                    nearest_dist = d
                    nearest_idx = i
            current_path_idx = nearest_idx  # 同步到最近点

            # === 检查是否到达终点 ===
            dist_to_end = math.hypot(path[-1][0] - car_x, path[-1][1] - car_y)
            if dist_to_end < 0.35:
                auto_driving = False
                print("到达终点！")
                speed = 0
                steering_angle = 0
            else:
                # === 2. Pure Pursuit 前瞻点算法：从最近点向前找 ===
                look_ahead = 0.8
                target_x, target_y = path[-1]
                found_target = False

                # 从最近点的下一个点开始，向前搜索：第一个距离车 >= look_ahead 的点
                for i in range(nearest_idx + 1, len(path)):
                    px, py = path[i]
                    d = math.hypot(px - car_x, py - car_y)
                    if d >= look_ahead:
                        # 确保这个点在车的前方（点积>0）而不是后面
                        forward = (px - car_x) * cos_t + (py - car_y) * sin_t
                        if forward > 0:
                            target_x, target_y = px, py
                            found_target = True
                            break

                # 如果没找到足够远的前方点，直接瞄准终点
                if not found_target:
                    target_x, target_y = path[-1]

                # === 3. 计算期望方向和转向角 ===
                desired_angle = math.atan2(target_y - car_y, target_x - car_x)
                angle_diff = desired_angle - theta
                # 规范化到 [-pi, pi]
                angle_diff = (angle_diff + math.pi) % (2 * math.pi) - math.pi

                # 平滑转向：不会立即打满方向，而是逐渐接近目标角度
                max_steer_change = car.max_phi * 0.3  # 每帧最大转向变化
                target_steering = angle_diff
                # 限幅到车辆最大转角
                if target_steering > car.max_phi:
                    target_steering = car.max_phi
                elif target_steering < -car.max_phi:
                    target_steering = -car.max_phi
                # 平滑过渡
                if target_steering > steering_angle + max_steer_change:
                    steering_angle = steering_angle + max_steer_change
                elif target_steering < steering_angle - max_steer_change:
                    steering_angle = steering_angle - max_steer_change
                else:
                    steering_angle = target_steering

                # === 4. 速度控制：角度越大速度越慢；永远有最小前进速度 ===
                normalized_angle = abs(angle_diff) / math.pi
                speed_factor = max(0.15, 1.0 - normalized_angle * 0.85)
                speed = auto_max_speed * speed_factor
        # 自动导航的速度/转向控制（已在上文按键逻辑中处理）
        car.phi = steering_angle
        car.step(m=speed, obstacles=obstacles)
        
        # 绘制障碍物
        for obs in obstacles:
            pygame.draw.rect(screen, GRAY, 
                (obs.x * SCALE, (MAP_HEIGHT - obs.y - obs.h) * SCALE, 
                 obs.w * SCALE, obs.h * SCALE), 0)
            pygame.draw.rect(screen, BLACK, 
                (obs.x * SCALE, (MAP_HEIGHT - obs.y - obs.h) * SCALE, 
                 obs.w * SCALE, obs.h * SCALE), 1)
        
        # 绘制算法的探索节点（RRT 和 蚁群算法 会记录这些）
        if path and hasattr(planner, 'explored_edges') and hasattr(planner, 'failed_nodes'):
            total_explored = len(planner.explored_edges) + len(planner.failed_edges)
            # 节点太多时采样显示，避免画成一团
            if total_explored > 400:
                edge_sample = max(1, total_explored // 400)
            else:
                edge_sample = 1
            if len(planner.explored_nodes) + len(planner.failed_nodes) > 300:
                node_sample = max(1, (len(planner.explored_nodes) + len(planner.failed_nodes)) // 300)
            else:
                node_sample = 1

            # 先绘制失败的扩展（红色，用短线）
            if planner.failed_edges:
                for i, ((fx1, fy1), (fx2, fy2)) in enumerate(planner.failed_edges):
                    if i % edge_sample != 0:
                        continue
                    p1 = (int(fx1 * SCALE), int((MAP_HEIGHT - fy1) * SCALE))
                    p2 = (int(fx2 * SCALE), int((MAP_HEIGHT - fy2) * SCALE))
                    pygame.draw.line(screen, (200, 40, 40), p1, p2, 1)
            # 失败的探索点（红叉）
            if planner.failed_nodes:
                for i, (fx, fy) in enumerate(planner.failed_nodes):
                    if i % node_sample != 0:
                        continue
                    cx = int(fx * SCALE)
                    cy = int((MAP_HEIGHT - fy) * SCALE)
                    pygame.draw.line(screen, (200, 40, 40),
                                     (cx - 2, cy - 2), (cx + 2, cy + 2), 1)
                    pygame.draw.line(screen, (200, 40, 40),
                                     (cx - 2, cy + 2), (cx + 2, cy - 2), 1)
            # 成功的扩展边（淡绿色/淡棕色细线）
            if planner.explored_edges:
                if planner.marker_style == "pheromone":
                    edge_color = (180, 120, 40)
                else:
                    edge_color = (80, 160, 80)
                for i, ((ex1, ey1), (ex2, ey2)) in enumerate(planner.explored_edges):
                    if i % edge_sample != 0:
                        continue
                    p1 = (int(ex1 * SCALE), int((MAP_HEIGHT - ey1) * SCALE))
                    p2 = (int(ex2 * SCALE), int((MAP_HEIGHT - ey2) * SCALE))
                    pygame.draw.line(screen, edge_color, p1, p2, 1)
            # 成功的扩展节点（小空心圆）
            if planner.explored_nodes:
                if planner.marker_style == "pheromone":
                    node_color = (200, 140, 40)
                else:
                    node_color = (60, 140, 60)
                for i, (ex, ey) in enumerate(planner.explored_nodes):
                    if i % node_sample != 0:
                        continue
                    cx = int(ex * SCALE)
                    cy = int((MAP_HEIGHT - ey) * SCALE)
                    pygame.draw.circle(screen, node_color, (cx, cy), 2, 1)

        # 绘制规划路径
        if path:
            car_x, car_y, theta = car.pos
            # 获取当前 planner 的颜色和标记风格
            main_color = planner.path_color
            band_color = planner.band_color
            marker_style = planner.marker_style

            # 构建剩余路径：从车当前位置开始，加上所有还没走到的路径点
            remaining_path = [(car_x, car_y)]
            # 找到距离车最近且在前方的路径点开始
            for i in range(current_path_idx, len(path)):
                px, py = path[i]
                # 只添加离车一定距离之外的点，避免密集点导致抖动
                last_x, last_y = remaining_path[-1]
                if math.hypot(px - last_x, py - last_y) > 0.15 or i == len(path) - 1:
                    remaining_path.append((px, py))

            # 如果剩余路径只有起点，添加终点
            if len(remaining_path) == 1:
                remaining_path.append(path[-1])

            path_points_screen = [(p[0] * SCALE, (MAP_HEIGHT - p[1]) * SCALE) for p in remaining_path]

            # 1. 绘制车辆宽度路径带（用圆圈沿线绘制，避免转弯处出现间隙）
            car_width_pixels = int(0.45 * SCALE)  # 约 22 像素（适配小尺寸小车）
            if len(path_points_screen) >= 2:
                # 沿路径每隔小段距离绘制一个圆圈，形成连续的"路径带"
                step_dist = car_width_pixels * 0.3  # 圆圈间距
                for i in range(len(remaining_path) - 1):
                    x1, y1 = remaining_path[i]
                    x2, y2 = remaining_path[i + 1]
                    seg_dist = math.hypot(x2 - x1, y2 - y1)
                    if seg_dist > 0.01:
                        num_steps = max(1, int(seg_dist * SCALE / step_dist))
                        for s in range(num_steps + 1):
                            t = s / num_steps
                            cx = (x1 + t * (x2 - x1)) * SCALE
                            cy = (MAP_HEIGHT - (y1 + t * (y2 - y1))) * SCALE
                            pygame.draw.circle(screen, band_color,
                                               (int(cx), int(cy)), car_width_pixels // 2)
                # 再用细线在上面补充（防止圆圈之间有缝隙）
                pygame.draw.lines(screen, band_color, False, path_points_screen, car_width_pixels)

            # 2. 绘制中间的路径中心线（使用 planner 定义的主颜色）
            if len(path_points_screen) >= 2:
                pygame.draw.lines(screen, main_color, False, path_points_screen, 3)

            # 3. 根据 marker_style 绘制不同风格的路径点标记
            if marker_style == "grid":
                # A*: 栅格风格小方格
                for px, py in path:
                    center = (int(px * SCALE), int((MAP_HEIGHT - py) * SCALE))
                    pygame.draw.rect(screen, main_color, (center[0] - 2, center[1] - 2, 4, 4), 0)
            elif marker_style == "tree":
                # RRT: 树形节点 + 空心圆
                for idx, (px, py) in enumerate(path):
                    center = (int(px * SCALE), int((MAP_HEIGHT - py) * SCALE))
                    if idx == 0 or idx == len(path) - 1:
                        pygame.draw.circle(screen, main_color, center, 4, 0)
                    else:
                        pygame.draw.circle(screen, main_color, center, 3, 1)
            elif marker_style == "pheromone":
                # 蚁群算法: 小实心圆节点（信息素轨迹）
                for idx, (px, py) in enumerate(path):
                    center = (int(px * SCALE), int((MAP_HEIGHT - py) * SCALE))
                    if idx == 0 or idx == len(path) - 1:
                        pygame.draw.circle(screen, main_color, center, 5, 0)
                    else:
                        pygame.draw.circle(screen, main_color, center, 3, 0)
            elif marker_style == "spiral":
                # DFS: 蜿蜒螺旋 - 用十字标记
                for idx, (px, py) in enumerate(path):
                    center = (int(px * SCALE), int((MAP_HEIGHT - py) * SCALE))
                    # 十字标记
                    pygame.draw.line(screen, main_color,
                                     (center[0] - 3, center[1] - 3),
                                     (center[0] + 3, center[1] + 3), 1)
                    pygame.draw.line(screen, main_color,
                                     (center[0] - 3, center[1] + 3),
                                     (center[0] + 3, center[1] - 3), 1)
                    if idx == 0 or idx == len(path) - 1:
                        pygame.draw.circle(screen, main_color, center, 4, 0)
        
        # 绘制终点
        if target_point:
            pygame.draw.circle(screen, RED, 
                (int(target_point[0] * SCALE), int((MAP_HEIGHT - target_point[1]) * SCALE)), 10)
            pygame.draw.circle(screen, WHITE, 
                (int(target_point[0] * SCALE), int((MAP_HEIGHT - target_point[1]) * SCALE)), 4)
        
        draw_car(screen, car, obstacles)
        
        # 左上角：仅显示地图名称
        hud_surface = pygame.Surface((150, 35), pygame.SRCALPHA)
        hud_surface.fill((255, 255, 255, 200))
        screen.blit(hud_surface, (5, 5))
        pygame.draw.rect(screen, (200, 200, 200), (5, 5, 150, 35), 1)
        draw_text(screen, f"地图: {MAPS[current_map][0]}", 15, 10, (30, 30, 30), 18)

        # 右上角：速度、转角、速度表
        status_surface = pygame.Surface((200, 90), pygame.SRCALPHA)
        status_surface.fill((255, 245, 220, 220))
        screen.blit(status_surface, (screen_width - 205, 5))
        pygame.draw.rect(screen, (180, 140, 60), (screen_width - 205, 5, 200, 90), 1)

        draw_text(screen, f"速度: {speed:+.2f} 单位/秒", screen_width - 195, 12, (60, 100, 160), 14)
        draw_text(screen, f"转角: {steering_angle:+.2f} rad", screen_width - 195, 32, (160, 80, 40), 14)
        # 速度表
        bar_x = screen_width - 195
        bar_y = 60
        bar_w = 180
        bar_h = 8
        pygame.draw.rect(screen, (220, 220, 220), (bar_x, bar_y, bar_w, bar_h), 0)
        speed_pct = max(-1.0, min(1.0, speed / max_speed))
        if speed_pct >= 0:
            fill_w = int(bar_w * 0.5 * speed_pct)
            pygame.draw.rect(screen, (60, 160, 60), (bar_x + bar_w // 2, bar_y, fill_w, bar_h), 0)
        else:
            fill_w = int(bar_w * 0.5 * (-speed_pct))
            pygame.draw.rect(screen, (200, 60, 60), (bar_x + bar_w // 2 - fill_w, bar_y, fill_w, bar_h), 0)
        pygame.draw.rect(screen, (150, 150, 150), (bar_x, bar_y, bar_w, bar_h), 1)
        pygame.draw.line(screen, (120, 120, 120), (bar_x + bar_w // 2, bar_y - 2), (bar_x + bar_w // 2, bar_y + bar_h + 2), 1)

        if selecting_target:
            hint1_surface = pygame.Surface((200, 30), pygame.SRCALPHA)
            hint1_surface.fill((220, 230, 255, 220))
            screen.blit(hint1_surface, (screen_width - 210, 100))
            pygame.draw.rect(screen, (100, 150, 200), (screen_width - 210, 100, 200, 30), 1)
            draw_text(screen, "点击地图选择终点...", screen_width - 200, 105, (20, 60, 160), 18)

        # 绘制方法选择弹窗
        if selecting_method:
            modal_w = 460
            modal_h = 340
            modal_x = (screen_width - modal_w) // 2
            modal_y = (screen_height - modal_h) // 2

            # 半透明背景
            overlay = pygame.Surface((screen_width, screen_height), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 128))
            screen.blit(overlay, (0, 0))

            # 弹窗背景
            pygame.draw.rect(screen, (245, 245, 245), (modal_x, modal_y, modal_w, modal_h), 0)
            pygame.draw.rect(screen, (80, 80, 80), (modal_x, modal_y, modal_w, modal_h), 3)

            # 标题
            draw_text(screen, "选择路径规划方法", modal_x + 30, modal_y + 20, BLACK, 24)

            # 选项 1: A* - 蓝色
            opt1_y = modal_y + 70
            pygame.draw.rect(screen, (220, 235, 255), (modal_x + 30, opt1_y, modal_w - 60, 50), 0)
            pygame.draw.rect(screen, (50, 100, 200), (modal_x + 30, opt1_y, modal_w - 60, 50), 2)
            draw_text(screen, "[A]  A* 栅格搜索", modal_x + 45, opt1_y + 10, (20, 50, 120), 18)
            draw_text(screen, "  快速、路径最优 - 适合大多数场景", modal_x + 45, opt1_y + 28, (60, 80, 120), 13)

            # 选项 2: RRT - 品红
            opt2_y = modal_y + 130
            pygame.draw.rect(screen, (255, 230, 255), (modal_x + 30, opt2_y, modal_w - 60, 50), 0)
            pygame.draw.rect(screen, (180, 50, 180), (modal_x + 30, opt2_y, modal_w - 60, 50), 2)
            draw_text(screen, "[R]  RRT 随机扩展树", modal_x + 45, opt2_y + 10, (100, 20, 100), 18)
            draw_text(screen, "  随机探索 - 适合复杂空间和多障碍区域", modal_x + 45, opt2_y + 28, (120, 60, 120), 13)

            # 选项 3: 蚁群算法 - 棕色
            opt3_y = modal_y + 190
            pygame.draw.rect(screen, (255, 240, 215), (modal_x + 30, opt3_y, modal_w - 60, 50), 0)
            pygame.draw.rect(screen, (160, 90, 40), (modal_x + 30, opt3_y, modal_w - 60, 50), 2)
            draw_text(screen, "[B]  蚁群算法 ACO 群体智能", modal_x + 45, opt3_y + 10, (80, 40, 10), 18)
            draw_text(screen, "  多蚂蚁通过信息素协同搜索 - 显示信息素轨迹", modal_x + 45, opt3_y + 28, (120, 70, 30), 13)

            # 选项 4: DFS - 翠绿色
            opt4_y = modal_y + 250
            pygame.draw.rect(screen, (215, 255, 220), (modal_x + 30, opt4_y, modal_w - 60, 50), 0)
            pygame.draw.rect(screen, (50, 150, 80), (modal_x + 30, opt4_y, modal_w - 60, 50), 2)
            draw_text(screen, "[D]  DFS 深度优先搜索", modal_x + 45, opt4_y + 10, (20, 80, 40), 18)
            draw_text(screen, "  深度探索 - 蜿蜒路径，适合对比其他算法", modal_x + 45, opt4_y + 28, (60, 100, 60), 13)

            # 底部提示
            draw_text(screen, "按 ESC 取消", modal_x + modal_w // 2 - 60, modal_y + 312, (120, 120, 120), 14)
        
        pygame.display.flip()
        clock.tick(60)
    
    pygame.quit()

if __name__ == "__main__":
    main()
