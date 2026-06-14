import pygame
import math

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

from maps.core import Obstacle


class SimpleCar:
    def __init__(self, start_pos, l=0.5, max_phi=math.pi/5):
        self.l = l
        self.max_phi = max_phi
        self.pos = start_pos.copy()
        self.phi = 0
        self.start_pos = start_pos.copy()

    def get_bounding_box(self):
        x, y, theta = self.pos
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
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
        return [min_x, min_y, max_x - min_x, max_y - min_y]

    def step(self, m, obstacles=None):
        x, y, theta = self.pos
        v = m * math.cos(self.phi)
        w = m * math.sin(self.phi) / self.l

        new_x = x + v * math.cos(theta) * 0.1
        new_y = y + v * math.sin(theta) * 0.1
        new_theta = theta + w * 0.1

        old_pos = self.pos.copy()
        self.pos = [new_x, new_y, new_theta]

        if obstacles:
            box = self.get_bounding_box()
            for obs in obstacles:
                if (box[0] < obs.x + obs.w and box[0] + box[2] > obs.x and
                    box[1] < obs.y + obs.h and box[1] + box[3] > obs.y):
                    self.pos = old_pos
                    return

    def rotate_point(self, px, py, cx, cy, angle):
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        rx = cx + (px - cx) * cos_a - (py - cy) * sin_a
        ry = cy + (px - cx) * sin_a + (py - cy) * cos_a
        return [rx, ry]


def check_point_collision(px, py, obstacles):
    for obs in obstacles:
        if obs.x < px < obs.x + obs.w and obs.y < py < obs.y + obs.h:
            return True
    return False


def draw_car(screen, car, obstacles=None):
    x, y, theta = car.pos
    phi = car.phi
    l = car.l

    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    fw1_x = x + l * cos_t - 0.3*l * sin_t
    fw1_y = y + l * sin_t + 0.3*l * cos_t
    fw2_x = x + l * cos_t + 0.3*l * sin_t
    fw2_y = y + l * sin_t - 0.3*l * cos_t
    rw1_x = x - 0.2*l * cos_t - 0.3*l * sin_t
    rw1_y = y - 0.2*l * sin_t + 0.3*l * cos_t
    rw2_x = x - 0.2*l * cos_t + 0.3*l * sin_t
    rw2_y = y - 0.2*l * sin_t - 0.3*l * cos_t

    path_color = (0, 0, 255)
    if abs(phi) > 0.01:
        r = l / abs(math.tan(phi))
        if phi > 0:
            center_x = x - r * sin_t
            center_y = y + r * cos_t
        else:
            center_x = x + r * sin_t
            center_y = y - r * cos_t

        r_left = math.sqrt((fw2_x - center_x)**2 + (fw2_y - center_y)**2)
        r_right = math.sqrt((fw1_x - center_x)**2 + (fw1_y - center_y)**2)
        angle_left = math.atan2(fw2_y - center_y, fw2_x - center_x)
        angle_right = math.atan2(fw1_y - center_y, fw1_x - center_x)

        steps = 40
        left_points = [(fw2_x * SCALE, (MAP_HEIGHT - fw2_y) * SCALE)]
        right_points = [(fw1_x * SCALE, (MAP_HEIGHT - fw1_y) * SCALE)]
        left_collision = False
        right_collision = False

        for i in range(1, steps + 1):
            if not left_collision:
                if phi > 0:
                    angle = angle_left + math.pi/2 * i / steps
                else:
                    angle = angle_left - math.pi/2 * i / steps
                px = center_x + r_left * math.cos(angle)
                py = center_y + r_left * math.sin(angle)
                if obstacles and check_point_collision(px, py, obstacles):
                    left_collision = True
                else:
                    left_points.append((px * SCALE, (MAP_HEIGHT - py) * SCALE))

            if not right_collision:
                if phi > 0:
                    angle = angle_right + math.pi/2 * i / steps
                else:
                    angle = angle_right - math.pi/2 * i / steps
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

    body_points = [
        [x + 1.3*l, y + 0.4*l],
        [x + 1.3*l, y - 0.4*l],
        [x - 0.3*l, y - 0.4*l],
        [x - 0.3*l, y + 0.4*l]
    ]

    rotated_body = []
    for px, py in body_points:
        rx = x + (px - x) * cos_t - (py - y) * sin_t
        ry = y + (px - x) * sin_t + (py - y) * cos_t
        rotated_body.append((rx * SCALE, (MAP_HEIGHT - ry) * SCALE))

    pygame.draw.polygon(screen, YELLOW, rotated_body)
    pygame.draw.polygon(screen, BLACK, rotated_body, 1)

    wheel_w = 0.15 * l
    wheel_l = 0.4 * l

    for wx, wy, w_angle in [(fw1_x, fw1_y, theta + phi), (fw2_x, fw2_y, theta + phi)]:
        cos_wa = math.cos(w_angle)
        sin_wa = math.sin(w_angle)
        wheel_corners = [
            [wx - wheel_l/2 * cos_wa - wheel_w/2 * sin_wa, wy - wheel_l/2 * sin_wa + wheel_w/2 * cos_wa],
            [wx + wheel_l/2 * cos_wa - wheel_w/2 * sin_wa, wy + wheel_l/2 * sin_wa + wheel_w/2 * cos_wa],
            [wx + wheel_l/2 * cos_wa + wheel_w/2 * sin_wa, wy + wheel_l/2 * sin_wa - wheel_w/2 * cos_wa],
            [wx - wheel_l/2 * cos_wa + wheel_w/2 * sin_wa, wy - wheel_l/2 * sin_wa - wheel_w/2 * cos_wa]
        ]
        screen_wheel = [(p[0] * SCALE, (MAP_HEIGHT - p[1]) * SCALE) for p in wheel_corners]
        pygame.draw.polygon(screen, BLACK, screen_wheel)

    for wx, wy, w_angle in [(rw1_x, rw1_y, theta), (rw2_x, rw2_y, theta)]:
        cos_wa = math.cos(w_angle)
        sin_wa = math.sin(w_angle)
        wheel_corners = [
            [wx - wheel_l/2 * cos_wa - wheel_w/2 * sin_wa, wy - wheel_l/2 * sin_wa + wheel_w/2 * cos_wa],
            [wx + wheel_l/2 * cos_wa - wheel_w/2 * sin_wa, wy + wheel_l/2 * sin_wa + wheel_w/2 * cos_wa],
            [wx + wheel_l/2 * cos_wa + wheel_w/2 * sin_wa, wy + wheel_l/2 * sin_wa - wheel_w/2 * cos_wa],
            [wx - wheel_l/2 * cos_wa + wheel_w/2 * sin_wa, wy - wheel_l/2 * sin_wa - wheel_w/2 * cos_wa]
        ]
        screen_wheel = [(p[0] * SCALE, (MAP_HEIGHT - p[1]) * SCALE) for p in wheel_corners]
        pygame.draw.polygon(screen, BLACK, screen_wheel)

    arrow_length = 0.4 * l
    arrow_x = x + 1.5*l * cos_t
    arrow_y = y + 1.5*l * sin_t
    arrow_back_x = x + 1.2*l * cos_t
    arrow_back_y = y + 1.2*l * sin_t

    perp_x = -sin_t
    perp_y = cos_t

    arrow_points = [
        (arrow_x * SCALE, (MAP_HEIGHT - arrow_y) * SCALE),
        ((arrow_back_x - 0.15*l * perp_x) * SCALE, (MAP_HEIGHT - (arrow_back_y - 0.15*l * perp_y)) * SCALE),
        ((arrow_back_x + 0.15*l * perp_x) * SCALE, (MAP_HEIGHT - (arrow_back_y + 0.15*l * perp_y)) * SCALE)
    ]

    pygame.draw.polygon(screen, RED, arrow_points)


def main():
    pygame.init()

    screen_width = int(MAP_WIDTH * SCALE)
    screen_height = int(MAP_HEIGHT * SCALE)
    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption("车道地图 - 小车控制")

    obstacles = [
        Obstacle(0, 0, 30, 1),
        Obstacle(0, 16, 30, 1),
        Obstacle(0, 0, 1, 17),
        Obstacle(29, 0, 1, 17),
        Obstacle(0, 8, 10, 1),
        Obstacle(20, 8, 10, 1),
        Obstacle(5, 3, 3, 1),
        Obstacle(20, 3, 3, 1),
        Obstacle(5, 12, 3, 1),
        Obstacle(20, 12, 3, 1),
        Obstacle(12, 2, 2, 1),
        Obstacle(16, 13, 2, 1),
    ]
    start_pos = [15, 5]

    car = SimpleCar(start_pos + [0])

    speed = 0
    steering_angle = 0
    max_speed = 0.5
    steering_speed = 0.1

    clock = pygame.time.Clock()
    running = True

    while running:
        screen.fill(WHITE)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        keys = pygame.key.get_pressed()

        if keys[pygame.K_UP]:
            speed += 0.05
            if speed > max_speed:
                speed = max_speed
        elif keys[pygame.K_DOWN]:
            speed -= 0.05
            if speed < -max_speed:
                speed = -max_speed
        else:
            if speed > 0:
                speed -= 0.02
                if speed < 0:
                    speed = 0
            elif speed < 0:
                speed += 0.02
                if speed > 0:
                    speed = 0

        if keys[pygame.K_LEFT]:
            steering_angle += steering_speed
            if steering_angle > car.max_phi:
                steering_angle = car.max_phi
        elif keys[pygame.K_RIGHT]:
            steering_angle -= steering_speed
            if steering_angle < -car.max_phi:
                steering_angle = -car.max_phi
        else:
            if steering_angle > 0:
                steering_angle -= steering_speed * 0.3
                if steering_angle < 0:
                    steering_angle = 0
            elif steering_angle < 0:
                steering_angle += steering_speed * 0.3
                if steering_angle > 0:
                    steering_angle = 0

        car.phi = steering_angle
        car.step(m=speed, obstacles=obstacles)

        for obs in obstacles:
            pygame.draw.rect(screen, GRAY,
                (obs.x * SCALE, (MAP_HEIGHT - obs.y - obs.h) * SCALE,
                 obs.w * SCALE, obs.h * SCALE), 0)
            pygame.draw.rect(screen, BLACK,
                (obs.x * SCALE, (MAP_HEIGHT - obs.y - obs.h) * SCALE,
                 obs.w * SCALE, obs.h * SCALE), 1)

        pygame.draw.circle(screen, RED,
            (int(car.start_pos[0] * SCALE), int((MAP_HEIGHT - car.start_pos[1]) * SCALE)), 5)

        draw_car(screen, car, obstacles)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
