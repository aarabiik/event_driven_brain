pub mod awake;
pub mod hippocampus;
pub mod sleep;

use crate::cortex::BrainSystem;

impl BrainSystem {
    pub fn sleep(&mut self) -> sleep::SleepPhaseReport {
        self.sleep_engine.execute_sleep_phase(
            &mut self.graph,
            &mut self.event_bus,
            &mut self.modules,
        )
    }
}
