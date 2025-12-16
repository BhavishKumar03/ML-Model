import random
from collections import deque


class SnakeGame:
    """Simple grid-based snake environment for training an agent.

    Grid coordinates: (x, y) where 0 <= x < width, 0 <= y < height.
    Snake is a deque of (x,y), head at rightmost.
    Actions: 0 = straight, 1 = turn right, 2 = turn left (relative to current dir)
    """

    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)
    DIRS = [RIGHT, DOWN, LEFT, UP]  # clockwise

    def __init__(self, width=20, height=20, init_length=3, max_steps=500):
        self.width = width
        self.height = height
        self.init_length = init_length
        self.max_steps = max_steps
        self.reset()

    def reset(self):
        cx = self.width // 2
        cy = self.height // 2
        self.snake = deque()
        for i in range(self.init_length):
            self.snake.append((cx - i, cy))
        self.direction_idx = 0  # RIGHT
        self._place_food()
        self.steps = 0
        self.score = 0
        self.done = False
        return self.get_state()

    def _place_food(self):
        empty = [(x, y) for x in range(self.width) for y in range(self.height) if (x, y) not in self.snake]
        self.food = random.choice(empty)

    def _move(self, action):
        # action: 0 straight, 1 right, 2 left
        if action == 1:
            self.direction_idx = (self.direction_idx + 1) % 4
        elif action == 2:
            self.direction_idx = (self.direction_idx - 1) % 4
        dx, dy = SnakeGame.DIRS[self.direction_idx]
        hx, hy = self.snake[0]
        nx, ny = hx + dx, hy + dy
        return nx, ny

    def step(self, action):
        if self.done:
            return self.get_state(), 0, True

        hx, hy = self.snake[0]
        fx, fy = self.food
        old_dist = abs(hx - fx) + abs(hy - fy)

        nx, ny = self._move(action)
        self.steps += 1

        reward = 0
        # out of bounds or collision
        if not (0 <= nx < self.width and 0 <= ny < self.height) or (nx, ny) in list(self.snake):
            self.done = True
            return self.get_state(), -1, True

        self.snake.appendleft((nx, ny))
        if (nx, ny) == self.food:
            self.score += 1
            reward = 1
            self._place_food()
        else:
            self.snake.pop()

        # small reward/shaping for moving closer to food
        new_dist = abs(nx - fx) + abs(ny - fy)
        if new_dist < old_dist:
            reward += 0.05
        elif new_dist > old_dist:
            reward -= 0.02

        if self.steps >= self.max_steps:
            self.done = True
            return self.get_state(), 0, True

        return self.get_state(), reward, False

    def get_state(self):
        """Return a feature vector for the current state suitable for an MLP input.

        Features used (total 10):
        - danger straight (1), danger right (1), danger left (1)
        - direction one-hot (4)
        - food relative position: normalized dx, normalized dy, normalized manhattan distance (3)
        """
        hx, hy = self.snake[0]
        dx, dy = SnakeGame.DIRS[self.direction_idx]

        # helper to check collision in a direction vector
        def danger_in_dir(dx_, dy_):
            nx, ny = hx + dx_, hy + dy_
            if not (0 <= nx < self.width and 0 <= ny < self.height):
                return 1
            if (nx, ny) in list(self.snake):
                return 1
            return 0

        # straight
        danger_straight = danger_in_dir(dx, dy)
        # right: rotate clockwise
        right_idx = (self.direction_idx + 1) % 4
        left_idx = (self.direction_idx - 1) % 4
        rd = SnakeGame.DIRS[right_idx]
        ld = SnakeGame.DIRS[left_idx]
        danger_right = danger_in_dir(*rd)
        danger_left = danger_in_dir(*ld)

        dir_one_hot = [0, 0, 0, 0]
        dir_one_hot[self.direction_idx] = 1

        fx, fy = self.food
        # continuous relative food position (normalized)
        food_dx = (fx - hx) / float(self.width)
        food_dy = (fy - hy) / float(self.height)
        food_dist = (abs(fx - hx) + abs(fy - hy)) / float(self.width + self.height)

        state = [danger_straight, danger_right, danger_left] + dir_one_hot + [food_dx, food_dy, food_dist]
        return state

    def get_score(self):
        return self.score


if __name__ == "__main__":
    # Quick smoke test for the env
    env = SnakeGame()
    s = env.reset()
    done = False
    while not done:
        action = random.choice([0, 1, 2])
        s, r, done = env.step(action)
    print("Game over. Score:", env.get_score())
