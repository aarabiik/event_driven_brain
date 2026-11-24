with open('src/main.rs', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Update language grounding in Layer 1 sensory injection to also stimulate phr_start_ya_spaykovyy_ii
target_lang_ground = """        // Language grounding: if target programming language was detected (python, rust, cpp),
        // strongly stimulate that specific language sensory node with high excitation (2.8)
        if let Some(target_l) = detected_lang_opt {
            let target_tok = match target_l {
                "python" => "lang_python",
                "rust" => "lang_rust",
                "cpp" => "lang_cpp",
                _ => "lang_python",
            };
            let l_id = codec.concept_to_id(target_tok);
            if !self.modules.sensory_nodes.is_empty() {
                let snode = self.modules.sensory_nodes[l_id % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, snode, 2.8, None);
            }
        }"""

replacement_lang_ground = """        // Language grounding: if target programming language was detected (python, rust, cpp),
        // strongly stimulate that specific language sensory node and opener with high excitation (2.8)
        if let Some(target_l) = detected_lang_opt {
            let target_tok = match target_l {
                "python" => "lang_python",
                "rust" => "lang_rust",
                "cpp" => "lang_cpp",
                _ => "lang_python",
            };
            let l_id = codec.concept_to_id(target_tok);
            let open_id = codec.concept_to_id("phr_start_ya_spaykovyy_ii");
            if !self.modules.sensory_nodes.is_empty() {
                let snode = self.modules.sensory_nodes[l_id % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, snode, 2.8, None);
                let onode = self.modules.sensory_nodes[open_id % self.modules.sensory_nodes.len()];
                self.event_bus.schedule_spike(0, onode, 2.8, None);
            }
        }"""

assert target_lang_ground in text, "target_lang_ground not found"
text = text.replace(target_lang_ground, replacement_lang_ground, 1)

# 2. Conversational opener bonus for phr_start_
target_opener_score = """            // 4. Conversational opener affinity (if phrase start)
            if sc.starts_with("phr_start_") {
                score += 3.5;
            }"""

replacement_opener_score = """            // 4. Conversational opener affinity (if phrase start)
            if sc.starts_with("phr_start_") {
                score += 5.0;
            }"""

assert target_opener_score in text, "target_opener_score not found"
text = text.replace(target_opener_score, replacement_opener_score, 1)

# 3. Strengthen synaptic pairs in wire_code_curriculum_knowledge
target_py_pairs = """            // Languages: Python
            ("lang_python", "phr_start_ya_spaykovyy_ii", 3.00),
            ("lang_python", "phr_start_davay_razberemsya", 2.80),
            ("lang_python", "phr_pred_lang_python_info", 2.50),
            ("phr_pred_lang_python_info", "phr_end_prover_na_dele", 2.00),
            ("phr_start_ya_spaykovyy_ii", "phr_pred_lang_python_info", 2.40),
            ("phr_start_davay_razberemsya", "phr_pred_lang_python_info", 2.20),"""

replacement_py_pairs = """            // Languages: Python
            ("lang_python", "phr_start_ya_spaykovyy_ii", 3.20),
            ("lang_python", "phr_start_davay_razberemsya", 2.80),
            ("lang_python", "phr_pred_lang_python_info", 2.80),
            ("phr_pred_lang_python_info", "phr_end_prover_na_dele", 2.40),
            ("phr_start_ya_spaykovyy_ii", "phr_pred_lang_python_info", 2.80),
            ("phr_start_davay_razberemsya", "phr_pred_lang_python_info", 2.40),"""

assert target_py_pairs in text, "target_py_pairs not found"
text = text.replace(target_py_pairs, replacement_py_pairs, 1)

with open('src/main.rs', 'w', encoding='utf-8') as f:
    f.write(text)

print("Updated language grounding spikes and weights!")
