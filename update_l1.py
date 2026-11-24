with open('src/main.rs', 'r', encoding='utf-8') as f:
    content = f.read()

old_block = """            // 1. Spikes from the neural wave reaching this motor node
            let spike_count = motor_win_1.iter().filter(|&&m| m == mnode).count();
            score += (spike_count as f32 * 3.0) * fatigue_factor;

            // 2. Direct synaptic excitation from input prompt concepts
            if !self.modules.sensory_nodes.is_empty() {
                for &q in &query_tokens {
                    let q_id = codec.concept_to_id(q);
                    let snode = self.modules.sensory_nodes[q_id % self.modules.sensory_nodes.len()];
                    if let Some(syn_id) = self.graph.find_synapse(snode, mnode) {
                        let syn = &self.graph.synapses[syn_id];
                        let w_eff = syn.weight * fatigue_factor;
                        let prompt_weight = if matches!(q, "seme" | "sina" | "mi" | "ona" | "e" | "li" | "tan_seme") {
                            0.75
                        } else {
                            3.2
                        };
                        score += w_eff * prompt_weight;
                    }
                }
            }

            // 3. Prompt direct overlap bonus (exclude interrogative question words, particles and 2nd/3rd person pronouns as openers)
            if query_tokens.contains(&sc) {
                if matches!(sc, "seme" | "tan_seme" | "sina" | "ona" | "ona_mute" | "li" | "e" | "pi" | "anu" | "o") {
                    score -= 5.0;
                } else {
                    score += 3.0 * fatigue_factor;
                }
            }

            // 4. Conversational opener affinity (if phrase start)
            if sc.starts_with("phr_start_") {
                score += 3.0;
            }"""

new_block = """            // 1. Spikes reaching this motor node from recurrent cascade (capped to prevent burst noise from overwhelming learned pathways)
            let spike_count = motor_win_1.iter().filter(|&&m| m == mnode).count();
            score += (spike_count.min(2) as f32 * 2.0) * fatigue_factor;

            // 2. Direct synaptic excitation from input prompt concepts
            if !self.modules.sensory_nodes.is_empty() {
                for &q in &query_tokens {
                    let q_id = codec.concept_to_id(q);
                    let snode = self.modules.sensory_nodes[q_id % self.modules.sensory_nodes.len()];
                    if let Some(syn_id) = self.graph.find_synapse(snode, mnode) {
                        let syn = &self.graph.synapses[syn_id];
                        let w_eff = syn.weight * fatigue_factor;
                        let prompt_weight = if matches!(q, "seme" | "sina" | "mi" | "ona" | "e" | "li" | "tan_seme") {
                            0.65
                        } else {
                            3.5
                        };
                        score += w_eff * prompt_weight;
                    }
                }
            }

            // 3. Prompt direct overlap bonus (exclude interrogative question words, particles and 2nd/3rd person pronouns as openers)
            if query_tokens.contains(&sc) {
                if matches!(sc, "seme" | "tan_seme" | "sina" | "ona" | "ona_mute" | "li" | "e" | "pi" | "anu" | "o") {
                    score -= 5.0;
                } else {
                    score += 4.0 * fatigue_factor;
                }
            }

            // 4. Conversational opener affinity (if phrase start)
            if sc.starts_with("phr_start_") {
                score += 3.5;
            }"""

old_block_norm = old_block.replace('\r\n', '\n')
content_norm = content.replace('\r\n', '\n')
assert old_block_norm in content_norm, "old_block not found!"
content_norm = content_norm.replace(old_block_norm, new_block.replace('\r\n', '\n'), 1)
with open('src/main.rs', 'w', encoding='utf-8') as f:
    f.write(content_norm)
print("Updated Layer 1 scoring successfully!")
