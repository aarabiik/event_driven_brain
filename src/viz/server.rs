use std::net::{TcpListener, TcpStream};
use std::sync::{
    mpsc::{channel, Receiver},
    Arc, Mutex,
};
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Response as HttpResponse, Server as HttpServer};
use tracing::{error, info, warn};
use tungstenite::WebSocket;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub tick: u64,
    pub phase: String,
    pub dopamine: f32,
    pub exploration_noise: f32,
    pub l1_chunks: usize,
    pub l2_chunks: usize,
    pub total_synapses: usize,
    pub nodes: Vec<NodeDto>,
    pub synapses: Vec<SynapseDto>,
    pub spikes: Vec<SpikeDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub insight: Option<InsightDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsightDto {
    pub concept_a: String,
    pub concept_b: String,
    pub bridge: String,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeDto {
    pub id: usize,
    pub region: String,
    pub label: String,
    pub level: u8,
    pub potential: f32,
    pub threshold: f32,
    pub is_firing: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynapseDto {
    pub from: usize,
    pub to: usize,
    pub weight: f32,
    pub is_chunked: bool,
    pub usage: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpikeDto {
    pub from: Option<usize>,
    pub to: usize,
    pub weight: f32,
    pub is_chunked: bool,
}

fn default_max_tokens() -> usize {
    35
}

fn default_snapshot_filename() -> String {
    "brain_memory.bin".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum UiCommand {
    #[serde(rename = "trigger_sleep")]
    TriggerSleep,
    #[serde(rename = "set_noise")]
    SetNoise { value: f32 },
    #[serde(rename = "submit_prompt", alias = "prompt")]
    SubmitPrompt {
        text: String,
        #[serde(default)]
        online_learn: bool,
        #[serde(default = "default_max_tokens")]
        max_tokens: usize,
    },
    #[serde(rename = "save_snapshot")]
    SaveSnapshot {
        #[serde(default = "default_snapshot_filename")]
        filename: String,
    },
    #[serde(rename = "toggle_dreaming")]
    ToggleAutonomousDreaming { enabled: bool },
    #[serde(rename = "feedback")]
    Feedback { positive: bool },
}

pub struct TelemetryServer {
    clients: Arc<Mutex<Vec<WebSocket<TcpStream>>>>,
    command_rx: Receiver<UiCommand>,
    pub http_port: u16,
    pub ws_port: u16,
}

impl TelemetryServer {
    pub fn new(http_port: u16, ws_port: u16) -> Result<Self, Box<dyn std::error::Error>> {
        // 1. Dedicated HTTP Server on http_port (8080)
        let http_server = HttpServer::http(format!("127.0.0.1:{}", http_port))
            .map_err(|e| format!("Failed to bind HTTP server to port {}: {}", http_port, e))?;
        info!("HTTP Visualizer server listening on http://127.0.0.1:{}", http_port);

        std::thread::spawn(move || {
            let html = include_str!("../../assets/visualizer.html");
            let ct = Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..]).unwrap();
            let cc = Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]).unwrap();
            let cors = Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap();

            for req in http_server.incoming_requests() {
                let mut response = HttpResponse::from_string(html);
                response.add_header(ct.clone());
                response.add_header(cc.clone());
                response.add_header(cors.clone());
                if let Err(e) = req.respond(response) {
                    warn!("HTTP respond error: {}", e);
                }
            }
        });

        // 2. Dedicated WebSocket Server on ws_port (8081)
        let ws_listener = TcpListener::bind(format!("127.0.0.1:{}", ws_port))
            .map_err(|e| format!("Failed to bind WebSocket listener to port {}: {}", ws_port, e))?;
        info!("WebSocket Telemetry stream listening on ws://127.0.0.1:{}", ws_port);

        let clients = Arc::new(Mutex::new(Vec::<WebSocket<TcpStream>>::new()));
        let (_command_tx, command_rx) = channel::<UiCommand>();

        let clients_thread = Arc::clone(&clients);

        std::thread::spawn(move || {
            for stream in ws_listener.incoming() {
                match stream {
                    Ok(stream) => {
                        let _ = stream.set_nodelay(true);
                        match tungstenite::accept(stream) {
                            Ok(ws) => {
                                if let Ok(raw) = ws.get_ref().try_clone() {
                                    let _ = raw.set_nonblocking(true);
                                }
                                clients_thread.lock().unwrap().push(ws);
                                info!("WebSocket client successfully connected on port {}", ws_port);
                            }
                            Err(e) => {
                                error!("WebSocket handshake failed on port {}: {}", ws_port, e);
                            }
                        }
                    }
                    Err(e) => {
                        error!("TCP accept error on port {}: {}", ws_port, e);
                    }
                }
            }
        });

        Ok(Self {
            clients,
            command_rx,
            http_port,
            ws_port,
        })
    }

    pub fn client_count(&self) -> usize {
        self.clients.lock().unwrap().len()
    }

    pub fn broadcast(&self, snapshot: &TelemetrySnapshot) {
        let json = match serde_json::to_string(snapshot) {
            Ok(j) => j,
            Err(_) => return,
        };

        let mut clients = self.clients.lock().unwrap();
        clients.retain_mut(|ws| {
            ws.send(tungstenite::Message::Text(json.clone())).is_ok()
        });
    }

    pub fn poll_commands(&self) -> Vec<UiCommand> {
        let mut commands = Vec::new();

        while let Ok(cmd) = self.command_rx.try_recv() {
            commands.push(cmd);
        }

        let mut clients = self.clients.lock().unwrap();
        clients.retain_mut(|ws| {
            loop {
                match ws.read() {
                    Ok(tungstenite::Message::Text(text)) => {
                        match serde_json::from_str::<UiCommand>(&text) {
                            Ok(cmd) => {
                                commands.push(cmd);
                            }
                            Err(e) => {
                                warn!("Failed to parse incoming UI command JSON: {} (payload: '{}')", e, text);
                            }
                        }
                    }
                    Ok(tungstenite::Message::Ping(p)) => {
                        let _ = ws.send(tungstenite::Message::Pong(p));
                    }
                    Ok(tungstenite::Message::Close(_)) => return false,
                    Err(tungstenite::Error::Io(ref e)) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        break;
                    }
                    Err(_) => return false,
                    _ => break,
                }
            }
            true
        });

        commands
    }
}
