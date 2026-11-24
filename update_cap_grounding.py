with open('src/main.rs', 'r', encoding='utf-8') as f:
    text = f.read()

text = text.replace("let query_tokens: Vec<&str> =", "let mut query_tokens: Vec<&str> =", 1)

target_cap = """        let is_capabilities = lower_prompt.contains("что ты умеешь")
            || lower_prompt.contains("что умеешь")
            || lower_prompt.contains("твои навыки")
            || lower_prompt.contains("какие навыки")
            || lower_prompt.contains("чем можешь помочь")
            || lower_prompt.contains("на что ты способен")
            || lower_prompt.contains("на что способен")
            || lower_prompt.contains("что можешь")
            || lower_prompt.contains("твои возможности");"""

replacement_cap = """        let is_capabilities = lower_prompt.contains("что ты умеешь")
            || lower_prompt.contains("что умеешь")
            || lower_prompt.contains("твои навыки")
            || lower_prompt.contains("какие навыки")
            || lower_prompt.contains("чем можешь помочь")
            || lower_prompt.contains("на что ты способен")
            || lower_prompt.contains("на что способен")
            || lower_prompt.contains("что можешь")
            || lower_prompt.contains("твои возможности");

        if is_capabilities && !query_tokens.contains(&"phr_start_ya_spaykovyy_ii") {
            query_tokens.push("phr_start_ya_spaykovyy_ii");
            query_tokens.push("phr_pred_umeyu_uchitsya");
        }"""

assert target_cap in text, "target_cap not found"
text = text.replace(target_cap, replacement_cap, 1)

target_grounding = """        // Capabilities grounding: if query is asking about capabilities/skills, stimulate ken_pali
        if is_capabilities {
            let cap_id = codec.concept_to_id("ken_pali");
            if !self.modules.sensory_nodes.is_empty() {
                let snode = self.modules.sensory_nodes[cap_id % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, snode, 2.8, None);
            }
        }"""

replacement_grounding = """        // Capabilities grounding: if query is asking about capabilities/skills, stimulate ken_pali and opener
        if is_capabilities {
            let cap_id = codec.concept_to_id("ken_pali");
            let open_id = codec.concept_to_id("phr_start_ya_spaykovyy_ii");
            if !self.modules.sensory_nodes.is_empty() {
                let snode = self.modules.sensory_nodes[cap_id % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, snode, 2.8, None);
                let onode = self.modules.sensory_nodes[open_id % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, onode, 2.8, None);
            }
        }"""

assert target_grounding in text, "target_grounding not found"
text = text.replace(target_grounding, replacement_grounding, 1)

with open('src/main.rs', 'w', encoding='utf-8') as f:
    f.write(text)

print("Updated is_capabilities query_tokens and grounding spikes!")
