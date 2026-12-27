"""
Snake Game AI using Reinforcement Learning (Q-Learning)
========================================================
Mini Project - Reinforcement Learning

Covers:
- Unit I:   Agent-Environment Interface, States, Actions, Rewards
- Unit II:  Epsilon-Greedy Action Selection (Exploration vs Exploitation)
- Unit III: Bellman Optimality (Q-table update rule)
- Unit IV:  Q-Learning (Off-policy TD Control)
- Unit VI:  RL Application / Case Study

Requirements: pip install pygame numpy
"""

import numpy as np
import random
import pickle
import os
import sys
import time

# =====================================================
# CONFIGURATION
# =====================================================
GRID_SIZE = 10          # 10x10 grid
CELL_SIZE = 50          # pixels per cell for rendering
NUM_ACTIONS = 4         # UP, DOWN, LEFT, RIGHT

# Actions
UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3

ACTION_NAMES = {UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}
ACTION_DELTAS = {
    UP:    ( 0, -1),
    DOWN:  ( 0,  1),
    LEFT:  (-1,  0),
    RIGHT: ( 1,  0),
}

# Q-Learning Hyperparameters
ALPHA = 0.1             # Learning rate
GAMMA = 0.9             # Discount factor
EPSILON_START = 1.0     # Initial exploration rate
EPSILON_END = 0.01      # Minimum exploration rate
EPSILON_DECAY = 0.995   # Decay rate per episode
TRAINING_EPISODES = 5000

# Rewards (Unit I - Goals and Rewards)
REWARD_FOOD = 10
REWARD_DEATH = -10
REWARD_STEP = -0.1      # Small penalty to encourage efficiency

Q_TABLE_FILE = "q_table.pkl"


# =====================================================
# SNAKE ENVIRONMENT (Unit I - Agent-Environment Interface)
# =====================================================
class SnakeEnv:
    """
    The Snake Game Environment.
    
    Unit I Concepts:
    - Agent: The snake
    - Environment: The grid world
    - State: Encoded danger + food direction + current direction
    - Actions: UP, DOWN, LEFT, RIGHT
    - Rewards: +10 food, -10 death, -0.1 per step
    - Episodic Task: Each game is an episode that ends on death
    """

    def __init__(self, grid_size=GRID_SIZE):
        self.grid_size = grid_size
        self.reset()

    def reset(self):
        """Reset the environment for a new episode."""
        mid = self.grid_size // 2
        self.snake = [(mid, mid)]
        self.direction = RIGHT
        self.food = self._place_food()
        self.score = 0
        self.steps = 0
        self.max_steps = self.grid_size * self.grid_size * 2  # prevent infinite loops
        self.done = False
        return self._get_state()

    def _place_food(self):
        """Place food randomly on an empty cell."""
        while True:
            pos = (random.randint(0, self.grid_size - 1),
                   random.randint(0, self.grid_size - 1))
            if pos not in self.snake:
                return pos

    def _get_state(self):
        """
        Encode the state as a tuple for Q-table lookup.
        
        State representation (11 features):
        - Danger straight, danger right, danger left (3 booleans)
        - Current direction (4 booleans: up, down, left, right)
        - Food direction relative to head (4 booleans: up, down, left, right)
        
        This compact state space makes Q-learning feasible.
        """
        head = self.snake[0]
        
        # Direction vectors
        dir_u = self.direction == UP
        dir_d = self.direction == DOWN
        dir_l = self.direction == LEFT
        dir_r = self.direction == RIGHT

        # Danger detection (is there a wall or body in that direction?)
        # Straight
        straight = self._next_pos(head, self.direction)
        danger_straight = self._is_collision(straight)

        # Right turn
        right_dir = {UP: RIGHT, DOWN: LEFT, LEFT: UP, RIGHT: DOWN}[self.direction]
        right_pos = self._next_pos(head, right_dir)
        danger_right = self._is_collision(right_pos)

        # Left turn
        left_dir = {UP: LEFT, DOWN: RIGHT, LEFT: DOWN, RIGHT: UP}[self.direction]
        left_pos = self._next_pos(head, left_dir)
        danger_left = self._is_collision(left_pos)

        # Food direction
        food_up = self.food[1] < head[1]
        food_down = self.food[1] > head[1]
        food_left = self.food[0] < head[0]
        food_right = self.food[0] > head[0]

        state = (
            danger_straight, danger_right, danger_left,
            dir_u, dir_d, dir_l, dir_r,
            food_up, food_down, food_left, food_right
        )
        return state

    def _next_pos(self, pos, direction):
        dx, dy = ACTION_DELTAS[direction]
        return (pos[0] + dx, pos[1] + dy)

    def _is_collision(self, pos):
        """Check if position is a wall or snake body."""
        x, y = pos
        if x < 0 or x >= self.grid_size or y < 0 or y >= self.grid_size:
            return True
        if pos in self.snake:
            return True
        return False

    def step(self, action):
        """
        Execute one step in the environment.
        
        Returns: (next_state, reward, done)
        
        This is the core Agent-Environment interaction loop (Unit I).
        """
        self.steps += 1
        self.direction = action

        # Move snake
        head = self.snake[0]
        new_head = self._next_pos(head, action)

        # Check death
        if self._is_collision(new_head) or self.steps > self.max_steps:
            self.done = True
            return self._get_state(), REWARD_DEATH, True

        self.snake.insert(0, new_head)

        # Check food
        if new_head == self.food:
            self.score += 1
            reward = REWARD_FOOD
            if len(self.snake) < self.grid_size * self.grid_size:
                self.food = self._place_food()
        else:
            self.snake.pop()  # remove tail if no food eaten
            reward = REWARD_STEP

        return self._get_state(), reward, False


# =====================================================
# Q-LEARNING AGENT (Unit II, III, IV)
# =====================================================
class QLearningAgent:
    """
    Q-Learning Agent for the Snake Game.
    
    Unit II:  Epsilon-Greedy exploration strategy
    Unit III: Q-value updates based on Bellman equation
    Unit IV:  Q-Learning (Off-policy TD Control)
    
    Q-Learning Update Rule:
    Q(s,a) = Q(s,a) + α * [r + γ * max_a' Q(s',a') - Q(s,a)]
    
    This is derived from the Bellman Optimality Equation (Unit III):
    Q*(s,a) = E[r + γ * max_a' Q*(s',a')]
    """

    def __init__(self, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON_START):
        self.q_table = {}       # State-Action value table
        self.alpha = alpha      # Learning rate
        self.gamma = gamma      # Discount factor
        self.epsilon = epsilon  # Exploration rate

    def _get_q_values(self, state):
        """Get Q-values for all actions in a state. Initialize to 0 if unseen."""
        if state not in self.q_table:
            self.q_table[state] = np.zeros(NUM_ACTIONS)
        return self.q_table[state]

    def choose_action(self, state):
        """
        Epsilon-Greedy Action Selection (Unit II - Evaluative Feedback).
        
        With probability epsilon: explore (random action)
        With probability 1-epsilon: exploit (best known action)
        
        This balances exploration vs exploitation, a key concept
        from the k-armed bandit problem (Unit II).
        """
        if random.random() < self.epsilon:
            return random.randint(0, NUM_ACTIONS - 1)  # Explore
        else:
            q_values = self._get_q_values(state)
            return int(np.argmax(q_values))             # Exploit

    def learn(self, state, action, reward, next_state, done):
        """
        Q-Learning Update (Unit IV - Off-policy TD Control).
        
        Formula: Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') - Q(s,a)]
        
        This is a Temporal-Difference method because we update based on
        the difference between our current estimate and a better estimate
        (the TD target: r + γ max Q(s',a')).
        
        It's "off-policy" because we use max (greedy) for the update
        but epsilon-greedy for action selection.
        
        The update rule is rooted in the Bellman Optimality Equation (Unit III).
        """
        q_values = self._get_q_values(state)
        current_q = q_values[action]

        if done:
            td_target = reward
        else:
            next_q_values = self._get_q_values(next_state)
            td_target = reward + self.gamma * np.max(next_q_values)

        # TD Update
        td_error = td_target - current_q
        q_values[action] = current_q + self.alpha * td_error

    def decay_epsilon(self):
        """Decay exploration rate over time (shift from exploration to exploitation)."""
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

    def save(self, filepath=Q_TABLE_FILE):
        """Save trained Q-table to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.q_table, f)
        print(f"Q-table saved to {filepath} ({len(self.q_table)} states)")

    def load(self, filepath=Q_TABLE_FILE):
        """Load trained Q-table from file."""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                self.q_table = pickle.load(f)
            print(f"Q-table loaded from {filepath} ({len(self.q_table)} states)")
            self.epsilon = 0  # No exploration when using trained model
            return True
        return False


# =====================================================
# TRAINING (No GUI - fast)
# =====================================================
def train(episodes=TRAINING_EPISODES):
    """
    Train the agent over many episodes.
    
    The agent starts with random behavior (high epsilon) and gradually
    learns an optimal policy through Q-learning updates.
    """
    env = SnakeEnv()
    agent = QLearningAgent()

    scores = []
    best_score = 0

    print("=" * 60)
    print("   TRAINING SNAKE AI - Q-Learning")
    print("=" * 60)
    print(f"   Episodes:     {episodes}")
    print(f"   Grid Size:    {GRID_SIZE}x{GRID_SIZE}")
    print(f"   Alpha (LR):   {ALPHA}")
    print(f"   Gamma (DF):   {GAMMA}")
    print(f"   Epsilon:      {EPSILON_START} → {EPSILON_END}")
    print("=" * 60)

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0

        while not env.done:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

        scores.append(env.score)
        if env.score > best_score:
            best_score = env.score

        agent.decay_epsilon()

        # Progress updates
        if episode % 500 == 0:
            avg = np.mean(scores[-500:])
            print(f"   Episode {episode:>5}/{episodes}  |  "
                  f"Avg Score: {avg:.2f}  |  "
                  f"Best: {best_score}  |  "
                  f"Epsilon: {agent.epsilon:.4f}  |  "
                  f"Q-States: {len(agent.q_table)}")

    # Save the trained model
    agent.save()

    # Print summary
    print("=" * 60)
    print("   TRAINING COMPLETE")
    print(f"   Final Avg Score (last 500): {np.mean(scores[-500:]):.2f}")
    print(f"   Best Score: {best_score}")
    print(f"   Q-Table States: {len(agent.q_table)}")
    print("=" * 60)

    return agent, scores


# =====================================================
# PYGAME VISUALIZATION (Unit VI - Application)
# =====================================================
def play_visual(agent=None):
    """
    Run the Snake game with Pygame visualization.
    
    If agent is provided, AI plays. Otherwise, loads from file.
    
    Unit VI: This is the RL application / case study demonstration.
    """
    import pygame

    if agent is None:
        agent = QLearningAgent()
        if not agent.load():
            print("No trained model found! Run training first.")
            print("Usage: python snake_rl.py train")
            return
    agent.epsilon = 0  # Pure exploitation for demo

    pygame.init()
    width = GRID_SIZE * CELL_SIZE
    height = GRID_SIZE * CELL_SIZE + 60  # extra space for score
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Snake AI - Q-Learning (Reinforcement Learning)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont('arial', 24)
    font_small = pygame.font.SysFont('arial', 18)

    # Colors
    BG_COLOR = (20, 20, 30)
    GRID_COLOR = (40, 40, 55)
    SNAKE_COLOR = (0, 200, 80)
    SNAKE_HEAD_COLOR = (0, 255, 100)
    FOOD_COLOR = (255, 50, 50)
    TEXT_COLOR = (220, 220, 220)
    SCORE_BG = (30, 30, 45)

    env = SnakeEnv()
    state = env.reset()
    games_played = 0
    total_score = 0
    speed = 10  # FPS

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_UP:
                    speed = min(30, speed + 2)
                elif event.key == pygame.K_DOWN:
                    speed = max(2, speed - 2)
                elif event.key == pygame.K_r:
                    state = env.reset()

        # AI chooses action
        action = agent.choose_action(state)
        next_state, reward, done = env.step(action)
        state = next_state

        if done:
            games_played += 1
            total_score += env.score
            state = env.reset()

        # ---- DRAW ----
        screen.fill(BG_COLOR)

        # Draw grid
        for x in range(0, width, CELL_SIZE):
            pygame.draw.line(screen, GRID_COLOR, (x, 0), (x, GRID_SIZE * CELL_SIZE))
        for y in range(0, GRID_SIZE * CELL_SIZE, CELL_SIZE):
            pygame.draw.line(screen, GRID_COLOR, (0, y), (width, y))

        # Draw food
        fx, fy = env.food
        food_rect = pygame.Rect(fx * CELL_SIZE + 4, fy * CELL_SIZE + 4,
                                CELL_SIZE - 8, CELL_SIZE - 8)
        pygame.draw.rect(screen, FOOD_COLOR, food_rect, border_radius=8)

        # Draw snake
        for i, (sx, sy) in enumerate(env.snake):
            color = SNAKE_HEAD_COLOR if i == 0 else SNAKE_COLOR
            rect = pygame.Rect(sx * CELL_SIZE + 2, sy * CELL_SIZE + 2,
                               CELL_SIZE - 4, CELL_SIZE - 4)
            pygame.draw.rect(screen, color, rect, border_radius=6)

        # Draw score panel
        panel_rect = pygame.Rect(0, GRID_SIZE * CELL_SIZE, width, 60)
        pygame.draw.rect(screen, SCORE_BG, panel_rect)

        score_text = font.render(f"Score: {env.score}", True, TEXT_COLOR)
        screen.blit(score_text, (10, GRID_SIZE * CELL_SIZE + 5))

        avg = total_score / max(1, games_played)
        info_text = font_small.render(
            f"Games: {games_played}  |  Avg: {avg:.1f}  |  Speed: {speed} FPS (↑/↓)",
            True, TEXT_COLOR)
        screen.blit(info_text, (10, GRID_SIZE * CELL_SIZE + 35))

        pygame.display.flip()
        clock.tick(speed)

    pygame.quit()


# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode == "train":
        train()
    elif mode == "play":
        play_visual()
    elif mode == "all":
        print("\n🐍 Snake AI - Reinforcement Learning Mini Project\n")
        print("Step 1: Training the agent...")
        agent, scores = train()
        print("\nStep 2: Launching visual demo...")
        print("Controls: ↑/↓ = change speed | ESC = quit | R = restart\n")
        play_visual(agent)
    else:
        print("Usage:")
        print("  python snake_rl.py          # Train + Play")
        print("  python snake_rl.py train    # Train only")
        print("  python snake_rl.py play     # Play with saved model")
