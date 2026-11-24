use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellType {
    Empty,
    Wall,
    Hazard,
    Key,
    Door,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Up = 0,
    Down = 1,
    Left = 2,
    Right = 3,
}

impl Action {
    pub fn from_usize(val: usize) -> Self {
        match val % 4 {
            0 => Action::Up,
            1 => Action::Down,
            2 => Action::Left,
            _ => Action::Right,
        }
    }

    pub fn delta(&self) -> (i32, i32) {
        match self {
            Action::Up => (0, -1),
            Action::Down => (0, 1),
            Action::Left => (-1, 0),
            Action::Right => (1, 0),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepOutcome {
    pub reward: f32,
    pub error: f32,
    pub done: bool,
    pub reached_goal: bool,
    pub got_key: bool,
    pub hit_hazard: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridPuzzle {
    pub width: usize,
    pub height: usize,
    pub agent_pos: (usize, usize),
    pub start_pos: (usize, usize),
    pub key_pos: (usize, usize),
    pub door_pos: (usize, usize),
    pub hazards: Vec<(usize, usize)>,
    pub has_key: bool,
    pub steps_taken: usize,
    pub max_steps: usize,
}

impl GridPuzzle {
    pub fn new_stage1() -> Self {
        let width = 6;
        let height = 6;
        let start_pos = (0, 0);
        let key_pos = (1, 4);   // Sub-goal A
        let door_pos = (4, 1);  // Main goal B
        let hazards = vec![(2, 2), (2, 3), (3, 2)];

        Self {
            width,
            height,
            agent_pos: start_pos,
            start_pos,
            key_pos,
            door_pos,
            hazards,
            has_key: false,
            steps_taken: 0,
            max_steps: 40,
        }
    }

    pub fn new_stage2_inverted() -> Self {
        let width = 6;
        let height = 6;
        let start_pos = (0, 0);
        // Swapped Key and Door positions!
        let key_pos = (4, 1);
        let door_pos = (1, 4);
        let hazards = vec![(2, 2), (3, 3), (1, 2)];

        Self {
            width,
            height,
            agent_pos: start_pos,
            start_pos,
            key_pos,
            door_pos,
            hazards,
            has_key: false,
            steps_taken: 0,
            max_steps: 40,
        }
    }

    pub fn reset(&mut self) {
        self.agent_pos = self.start_pos;
        self.has_key = false;
        self.steps_taken = 0;
    }

    pub fn cell_at(&self, x: i32, y: i32) -> CellType {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return CellType::Wall;
        }
        let pos = (x as usize, y as usize);
        if pos == self.door_pos {
            CellType::Door
        } else if pos == self.key_pos && !self.has_key {
            CellType::Key
        } else if self.hazards.contains(&pos) {
            CellType::Hazard
        } else {
            CellType::Empty
        }
    }

    pub fn step(&mut self, action: Action) -> StepOutcome {
        self.steps_taken += 1;
        let (dx, dy) = action.delta();
        let next_x = self.agent_pos.0 as i32 + dx;
        let next_y = self.agent_pos.1 as i32 + dy;

        let target_cell = self.cell_at(next_x, next_y);

        let prev_target = if !self.has_key { self.key_pos } else { self.door_pos };
        let prev_dist = (self.agent_pos.0 as i32 - prev_target.0 as i32).abs()
            + (self.agent_pos.1 as i32 - prev_target.1 as i32).abs();

        let mut reward = -0.01;
        let mut error = 0.0;
        let mut done = false;
        let mut reached_goal = false;
        let mut got_key = false;
        let mut hit_hazard = false;

        match target_cell {
            CellType::Wall => {
                reward = -0.2;
                error = 0.5;
            }
            CellType::Hazard => {
                reward = -0.8;
                error = 0.9;
                hit_hazard = true;
            }
            CellType::Key => {
                self.agent_pos = (next_x as usize, next_y as usize);
                if !self.has_key {
                    self.has_key = true;
                    reward = 1.0; // Major sub-goal milestone!
                    error = 0.0;
                    got_key = true;
                }
            }
            CellType::Door => {
                if self.has_key {
                    self.agent_pos = (next_x as usize, next_y as usize);
                    reward = 2.5; // Main Goal Achieved!
                    error = 0.0;
                    done = true;
                    reached_goal = true;
                } else {
                    reward = -0.6; // Cannot unlock without key
                    error = 0.8;
                }
            }
            CellType::Empty => {
                self.agent_pos = (next_x as usize, next_y as usize);
                let new_target = if !self.has_key { self.key_pos } else { self.door_pos };
                let new_dist = (self.agent_pos.0 as i32 - new_target.0 as i32).abs()
                    + (self.agent_pos.1 as i32 - new_target.1 as i32).abs();

                if new_dist < prev_dist {
                    reward = 0.08; // Progressive reward for moving closer to target
                    error = 0.0;
                } else if new_dist > prev_dist {
                    reward = -0.04;
                    error = 0.15;
                }
            }
        }

        if self.steps_taken >= self.max_steps {
            done = true;
        }

        StepOutcome {
            reward,
            error,
            done,
            reached_goal,
            got_key,
            hit_hazard,
        }
    }

    /// Extract 12-dimensional biological sensory vector for the agent:
    /// [0]: norm_x
    /// [1]: norm_y
    /// [2]: has_key (0.0 or 1.0)
    /// [3..7]: directional attraction gradients to active target: [Up, Down, Left, Right]
    /// [7..11]: adjacent hazard cues: [Up, Down, Left, Right]
    /// [11]: bias unit (1.0)
    pub fn get_sensory_vector(&self) -> Vec<f32> {
        let (ax, ay) = self.agent_pos;
        let norm_x = ax as f32 / (self.width - 1).max(1) as f32;
        let norm_y = ay as f32 / (self.height - 1).max(1) as f32;
        let key_flag = if self.has_key { 1.0 } else { 0.0 };

        // Active target: Key if !has_key, else Door
        let target_pos = if !self.has_key { self.key_pos } else { self.door_pos };

        let target_up = if target_pos.1 < ay { (ay - target_pos.1) as f32 / self.height as f32 } else { 0.0 };
        let target_down = if target_pos.1 > ay { (target_pos.1 - ay) as f32 / self.height as f32 } else { 0.0 };
        let target_left = if target_pos.0 < ax { (ax - target_pos.0) as f32 / self.width as f32 } else { 0.0 };
        let target_right = if target_pos.0 > ax { (target_pos.0 - ax) as f32 / self.width as f32 } else { 0.0 };

        // 4 neighbors for hazard detection
        let neighbors = [
            (ax as i32, ay as i32 - 1),
            (ax as i32, ay as i32 + 1),
            (ax as i32 - 1, ay as i32),
            (ax as i32 + 1, ay as i32),
        ];

        let mut hazard_cues = Vec::with_capacity(4);
        for &(nx, ny) in &neighbors {
            if self.cell_at(nx, ny) == CellType::Hazard {
                hazard_cues.push(1.0);
            } else {
                hazard_cues.push(0.0);
            }
        }

        vec![
            norm_x,
            norm_y,
            key_flag,
            target_up,
            target_down,
            target_left,
            target_right,
            hazard_cues[0],
            hazard_cues[1],
            hazard_cues[2],
            hazard_cues[3],
            1.0, // bias
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_key_and_door_mechanics() {
        let mut env = GridPuzzle::new_stage1();
        assert!(!env.has_key);

        // Move towards key at (1, 4) from (0, 0)
        // Path: Right -> Down -> Down -> Down -> Down
        env.step(Action::Right); // to (1, 0)
        env.step(Action::Down);  // to (1, 1)
        env.step(Action::Down);  // to (1, 2)
        env.step(Action::Down);  // to (1, 3)
        let outcome = env.step(Action::Down); // to (1, 4) [Key]

        assert!(env.has_key, "Agent should acquire key");
        assert!(outcome.got_key, "Outcome should mark got_key");
        assert!(outcome.reward > 0.2, "Reward should be positive for acquiring key");

        // Now move towards Door at (4, 1)
        // From (1, 4) -> Up 3 times to (1, 1), Right 3 times to (4, 1)
        env.step(Action::Up); // (1, 3)
        env.step(Action::Up); // (1, 2)
        env.step(Action::Up); // (1, 1)
        env.step(Action::Right); // (2, 1)
        env.step(Action::Right); // (3, 1)
        let final_outcome = env.step(Action::Right); // (4, 1) [Door]

        assert!(final_outcome.reached_goal, "Agent should reach goal with key");
        assert!(final_outcome.done, "Episode should be done upon reaching goal");
        assert!(final_outcome.reward >= 1.0, "Reward should be maximum upon unlocking door");
    }

    #[test]
    fn test_door_without_key_and_hazard_penalties() {
        let mut env = GridPuzzle::new_stage1();

        // 1. Reaching door without key
        // From (0, 0) -> Right 4 times to (4, 0), Down to (4, 1) [Door]
        env.step(Action::Right);
        env.step(Action::Right);
        env.step(Action::Right);
        env.step(Action::Right);
        let door_outcome = env.step(Action::Down); // (4, 1) Door

        assert!(!env.has_key, "Agent does not have key");
        assert!(!door_outcome.reached_goal, "Door cannot be opened without key");
        assert!(door_outcome.reward < 0.0, "Reaching door without key yields penalty");

        // 2. Stepping on Hazard at (2, 2)
        let mut env2 = GridPuzzle::new_stage1();
        env2.step(Action::Right); // (1, 0)
        env2.step(Action::Right); // (2, 0)
        env2.step(Action::Down);  // (2, 1)
        let hazard_outcome = env2.step(Action::Down); // (2, 2) [Hazard]

        assert!(hazard_outcome.hit_hazard, "Outcome should detect hazard hit");
        assert!(hazard_outcome.reward <= -0.5, "Hazard gives severe negative reward");
    }
}
