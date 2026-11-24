use std::fs;
use std::io::{self, Read};
use std::path::Path;
use serde::{Deserialize, Serialize};

use crate::core::graph::BrainGraph;
use crate::io::text_stream::TextStreamCodec;
use crate::modules::regions::BrainModules;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainSnapshot {
    pub graph: BrainGraph,
    pub modules: BrainModules,
    pub codec: TextStreamCodec,
    #[serde(default)]
    pub concept_codec: Option<crate::io::concept_codec::ConceptCodec>,
    pub total_trained_chars: usize,
    pub total_sleep_cycles: usize,
}

#[derive(Deserialize)]
struct LegacyNode {
    id: usize,
    label: Option<String>,
    region: crate::core::graph::RegionType,
    threshold: f32,
    potential: f32,
    resting_potential: f32,
    refractory_ticks: u32,
    refractory_until: u64,
    last_spike_tick: Option<u64>,
    decay: f32,
    is_abstract: bool,
    abstraction_level: u8,
    spike_count: u64,
}

#[derive(Deserialize)]
struct LegacyBrainGraph {
    nodes: Vec<LegacyNode>,
    synapses: Vec<crate::core::graph::Synapse>,
    out_edges: Vec<Vec<usize>>,
    in_edges: Vec<Vec<usize>>,
}

#[derive(Deserialize)]
struct LegacyBrainSnapshot {
    graph: LegacyBrainGraph,
    modules: BrainModules,
    codec: TextStreamCodec,
    #[serde(default)]
    concept_codec: Option<crate::io::concept_codec::ConceptCodec>,
    total_trained_chars: usize,
    total_sleep_cycles: usize,
}

impl BrainSnapshot {
    pub fn save_to_file(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let bytes = bincode::serialize(self)?;
        fs::write(path, bytes)?;
        Ok(())
    }

    pub fn load_from_file(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = fs::read(path)?;
        if let Ok(snapshot) = bincode::deserialize::<BrainSnapshot>(&bytes) {
            return Ok(snapshot);
        }
        // Seamless migration fallback for snapshots saved prior to fatigue field
        if let Ok(legacy) = bincode::deserialize::<LegacyBrainSnapshot>(&bytes) {
            let migrated_nodes: Vec<crate::core::graph::Node> = legacy.graph.nodes.into_iter().map(|n| {
                crate::core::graph::Node {
                    id: n.id,
                    label: n.label,
                    region: n.region,
                    threshold: n.threshold,
                    potential: n.potential,
                    resting_potential: n.resting_potential,
                    refractory_ticks: n.refractory_ticks,
                    refractory_until: n.refractory_until,
                    last_spike_tick: n.last_spike_tick,
                    decay: n.decay,
                    is_abstract: n.is_abstract,
                    abstraction_level: n.abstraction_level,
                    spike_count: n.spike_count,
                    fatigue: 0.0,
                }
            }).collect();
            let migrated_graph = BrainGraph {
                nodes: migrated_nodes,
                synapses: legacy.graph.synapses,
                out_edges: legacy.graph.out_edges,
                in_edges: legacy.graph.in_edges,
            };
            return Ok(BrainSnapshot {
                graph: migrated_graph,
                modules: legacy.modules,
                codec: legacy.codec,
                concept_codec: legacy.concept_codec,
                total_trained_chars: legacy.total_trained_chars,
                total_sleep_cycles: legacy.total_sleep_cycles,
            });
        }
        Err("Failed to deserialize BrainSnapshot (unrecognized format)".into())
    }
}

pub fn load_training_corpus<P: AsRef<Path>>(root: P) -> io::Result<Vec<String>> {
    let mut chunks = Vec::new();
    let path = root.as_ref();

    if path.is_file() {
        process_text_file(path, &mut chunks)?;
    } else if path.is_dir() {
        traverse_directory(path, &mut chunks)?;
    } else {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("Path '{}' does not exist", path.display()),
        ));
    }

    Ok(chunks)
}

fn is_supported_text_file(path: &Path) -> bool {
    let ext = match path.extension().and_then(|s| s.to_str()) {
        Some(e) => e.to_lowercase(),
        None => return false,
    };

    matches!(
        ext.as_str(),
        "rs" | "txt" | "md" | "py" | "toml" | "json" | "csv" | "c" | "cpp" | "h" | "js" | "html"
    )
}

fn traverse_directory(dir: &Path, chunks: &mut Vec<String>) -> io::Result<()> {
    let entries = fs::read_dir(dir)?;

    for entry in entries {
        let entry = entry?;
        let p = entry.path();
        let file_name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");

        // Skip git, target and hidden directories/files
        if file_name.starts_with('.') || file_name == "target" || file_name == "node_modules" {
            continue;
        }

        if p.is_dir() {
            traverse_directory(&p, chunks)?;
        } else if p.is_file() && is_supported_text_file(&p) {
            let _ = process_text_file(&p, chunks);
        }
    }

    Ok(())
}

fn process_text_file(file_path: &Path, chunks: &mut Vec<String>) -> io::Result<()> {
    let mut file = fs::File::open(file_path)?;
    let mut content = String::new();
    if file.read_to_string(&mut content).is_err() {
        // Skip binary or non-UTF8 files
        return Ok(());
    }

    // Whitespace normalization
    let normalized = content.replace("\r\n", "\n");
    if normalized.trim().is_empty() {
        return Ok(());
    }

    // Split large text into ~1200 character chunks with logical paragraph/newline breaks
    let target_chunk_size = 1200;
    let mut current_chunk = String::with_capacity(target_chunk_size + 200);

    for line in normalized.lines() {
        let trimmed_line = line.trim_end();
        if current_chunk.len() + trimmed_line.len() > target_chunk_size && !current_chunk.is_empty() {
            chunks.push(current_chunk.trim().to_string());
            current_chunk = String::with_capacity(target_chunk_size + 200);
        }
        current_chunk.push_str(trimmed_line);
        current_chunk.push('\n');
    }

    if !current_chunk.trim().is_empty() {
        chunks.push(current_chunk.trim().to_string());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_file_loader_chunking() {
        let temp_dir = std::env::temp_dir().join("brain_loader_test");
        let _ = fs::create_dir_all(&temp_dir);
        let file_path = temp_dir.join("sample.rs");

        let sample_text = "fn main() {\n    println!(\"Hello World\");\n}\n".repeat(40);
        let mut file = fs::File::create(&file_path).unwrap();
        file.write_all(sample_text.as_bytes()).unwrap();

        let chunks = load_training_corpus(&temp_dir).unwrap();
        assert!(!chunks.is_empty());
        for c in chunks {
            assert!(c.len() <= 2000);
            assert!(c.contains("fn main()"));
        }

        let _ = fs::remove_file(file_path);
        let _ = fs::remove_dir(temp_dir);
    }
}
